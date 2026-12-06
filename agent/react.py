"""ReAct 智能体：思考 → 行动 → 观察 循环。

对应第四章 4.2 节。核心是一个 while 循环：
格式化提示词 → 调用 LLM → 解析出 Action → 执行工具得到 Observation → 写回历史。

运行过程通过 sink 抛出事件，命令行和 Web 界面各自决定怎么展示。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agent.events import Event, EventSink, build_sink
from agent.llm import LLMClient
from agent.tools import ToolRegistry

# 与第四章 4.2.3 节一致的提示词模板
REACT_PROMPT_TEMPLATE = """请注意，你是一个有能力调用外部工具的智能助手。

可用工具如下：
{tools}

请严格按照以下格式进行回应：

Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
Action: 你决定采取的行动，必须是以下格式之一：
- `{{tool_name}}[{{tool_input}}]`：调用一个可用工具。
- `Finish[最终答案]`：当你认为已经获得最终答案时。

当你收集到足够的信息，能够回答用户的最终问题时，你必须在 Action: 字段后使用 Finish[最终答案] 来输出最终答案。
如果工具返回了错误，请在下一步修正参数或换一个工具，不要直接放弃。

现在，请开始解决以下问题：

Question: {question}
History: {history}"""

# 模型有时会多吐一对 Thought-Action，需要前瞻截断
_TRUNCATE_PATTERN = re.compile(
    r"(\*{0,2}Thought\*{0,2}\s*[:：].*?\*{0,2}Action\*{0,2}\s*[:：].*?)"
    r"(?=\n\s*\*{0,2}(?:Thought|Action|Observation)\*{0,2}\s*[:：]|\Z)",
    re.DOTALL,
)
_THOUGHT_PATTERN = re.compile(
    r"\*{0,2}Thought\*{0,2}\s*[:：]\s*(.*?)(?=\n\s*\*{0,2}Action\*{0,2}\s*[:：]|\Z)",
    re.DOTALL,
)
_ACTION_PATTERN = re.compile(r"\*{0,2}Action\*{0,2}\s*[:：]\s*(.*)\Z", re.DOTALL)
_TOOL_CALL_PATTERN = re.compile(r"^(\w+)\s*[\[(](.*)[\])]$", re.DOTALL)
_FINISH_PATTERN = re.compile(r"^Finish\s*\[(.*)\]$", re.DOTALL)


@dataclass
class ReActStep:
    """记录一轮思考-行动的完整信息，便于调试和展示。"""

    index: int
    thought: str
    action: str
    observation: str


@dataclass
class ReActAgent:
    """ReAct 智能体。"""

    llm_client: LLMClient
    tool_registry: ToolRegistry
    max_steps: int = 5
    verbose: bool = True
    sink: EventSink | None = None
    history: list[str] = field(default_factory=list)
    steps: list[ReActStep] = field(default_factory=list)
    stop_reason: str = ""

    def __post_init__(self) -> None:
        if self.sink is None:
            self.sink = build_sink(self.verbose)

    def run(self, question: str) -> str | None:
        """运行 ReAct 循环，返回最终答案（失败返回 None）。"""
        self.history = []
        self.steps = []
        self.stop_reason = ""
        parse_failures = 0

        for step_index in range(1, self.max_steps + 1):
            self._emit("status", text=f"\n--- 第 {step_index} 步 ---")

            # 1. 格式化提示词
            prompt = REACT_PROMPT_TEMPLATE.format(
                tools=self.tool_registry.describe(),
                question=question,
                history="\n".join(self.history) if self.history else "（暂无）",
            )

            # 2. 调用 LLM 思考
            response = self.llm_client.think([{"role": "user", "content": prompt}])
            if not response:
                self.stop_reason = "LLM 未返回有效响应"
                break

            response = self._truncate(response)

            # 3. 解析 Thought / Action
            thought, action = self._parse_output(response)
            if thought:
                self._emit("thought", text=thought, step=step_index)

            if not action:
                parse_failures += 1
                feedback = (
                    "错误：上一条回复里没有解析到 Action 字段。"
                    "请严格按 'Thought: ... \\nAction: ...' 的格式重新输出，且一次只输出一对 Thought-Action。"
                )
                self.history.append(feedback)
                if parse_failures >= 2:
                    self.stop_reason = "模型连续两次未按格式输出"
                    break
                continue

            # 4. 是否是结束指令
            finish_match = _FINISH_PATTERN.match(action)
            if finish_match:
                answer = finish_match.group(1).strip()
                self.stop_reason = "模型给出 Finish"
                self.steps.append(ReActStep(step_index, thought or "", action, answer))
                self._emit("answer", text=answer)
                return answer

            # 5. 解析工具名与参数并执行
            tool_name, tool_input = self._parse_action(action)
            if tool_name is None:
                observation = (
                    f"错误：Action '{action}' 的格式不合法。"
                    "正确写法是 Tool[参数] 或 Tool(参数名=\"值\")，结束任务请用 Finish[答案]。"
                )
            else:
                self._emit("action", tool=tool_name, input=tool_input, step=step_index)
                observation = self.tool_registry.execute(tool_name, tool_input)

            self._emit("observation", text=observation, step=step_index)

            # 6. 写回历史，供下一轮使用（只记 Action 与 Observation，与第四章一致）
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")
            self.steps.append(ReActStep(step_index, thought or "", action, observation))

        if not self.stop_reason:
            self.stop_reason = f"达到最大步数 {self.max_steps}"
        self._emit("status", text=f"\n⚠️ 流程终止：{self.stop_reason}")
        return None

    # ---------------- 内部工具 ----------------

    def _emit(self, event_type: str, **data: object) -> None:
        if self.sink is not None:
            self.sink(Event(event_type, dict(data)))

    # ---------------- 解析工具 ----------------

    @staticmethod
    def _truncate(text: str) -> str:
        """只保留第一对 Thought-Action，丢掉模型多输出的内容。"""
        match = _TRUNCATE_PATTERN.search(text)
        if match:
            truncated = match.group(1).strip()
            if truncated and truncated != text.strip():
                return truncated
        return text.strip()

    @classmethod
    def _parse_output(cls, text: str) -> tuple[str | None, str | None]:
        """从整段输出里分离出 Thought 与 Action。"""
        thought_match = _THOUGHT_PATTERN.search(text)
        action_match = _ACTION_PATTERN.search(text)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action

    @staticmethod
    def _parse_action(action_text: str) -> tuple[str | None, str]:
        """把 ``Search[华为手机]`` 拆成 ("Search", "华为手机")。

        这里只去掉首尾空白，不剥引号——多参数写法 ``Tool[a="1", b="2"]`` 的引号
        属于参数本身，交给工具注册表去逐个解析。
        """
        match = _TOOL_CALL_PATTERN.match(action_text.strip())
        if not match:
            return None, ""
        return match.group(1), match.group(2).strip()

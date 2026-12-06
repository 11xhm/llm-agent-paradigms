"""Plan-and-Solve 智能体：先规划，后执行。

对应第四章 4.3 节。整个流程被拆成两个阶段：
1. 规划阶段（Planner）：让模型把复杂问题分解成一个 Python 列表形式的分步计划；
2. 执行阶段（Executor）：按计划逐步求解，并把前面步骤的结果作为上下文传下去。
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

from agent.events import Event, EventSink, build_sink
from agent.llm import LLMClient

PLANNER_PROMPT_TEMPLATE = """你是一个顶级的 AI 规划专家。你的任务是将用户提出的复杂问题分解成一个由多个简单步骤组成的行动计划。

请确保计划中的每个步骤都是一个独立的、可执行的子任务，并且严格按照逻辑顺序排列。
步骤数量控制在 2 到 6 个之间，既不要过粗也不要过细。

问题：{question}

请严格按照以下格式输出你的计划，```python 与 ``` 作为前后缀是必要的：
```python
["步骤 1", "步骤 2", "步骤 3"]
```"""

EXECUTOR_PROMPT_TEMPLATE = """你是一位顶级的 AI 执行专家。你的任务是严格按照给定的计划，一步步地解决问题。

你将收到原始问题、完整的计划、以及到目前为止已经完成的步骤和结果。
请你专注于解决「当前步骤」，并仅输出该步骤的最终答案，不要输出任何额外的解释或对话。

# 原始问题：
{question}

# 完整计划：
{plan}

# 历史步骤与结果：
{history}

# 当前步骤：
{current_step}

请仅输出针对「当前步骤」的回答："""

_FENCED_PYTHON_PATTERN = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
_NUMBERED_LINE_PATTERN = re.compile(r"^\s*(?:\d+\s*[.、)]|[-*•])\s*(.+)$", re.MULTILINE)


@dataclass
class PlanAndSolveAgent:
    """Plan-and-Solve 智能体（组合优于继承：它只负责协调规划与执行）。"""

    llm_client: LLMClient
    max_iterations: int = 1
    verbose: bool = True
    sink: EventSink | None = None
    plan: list[str] = field(default_factory=list)
    step_results: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.sink is None:
            self.sink = build_sink(self.verbose)

    def run(self, question: str) -> str | None:
        """先规划，后执行，返回最后一步的结果。"""
        self.plan = []
        self.step_results = []

        self._emit("status", text=f"\n--- 开始处理问题 ---\n问题：{question}")

        # 阶段一：规划
        self.plan = self._plan(question)
        if not self.plan:
            self._emit("error", text="无法生成有效的行动计划，任务终止。")
            return None

        # 阶段二：执行
        answer = self._execute(question, self.plan)
        if answer:
            self._emit("status", text="\n--- 任务完成 ---")
            self._emit("answer", text=answer)
        return answer

    # ---------------- 规划阶段 ----------------

    def _plan(self, question: str) -> list[str]:
        prompt = PLANNER_PROMPT_TEMPLATE.format(question=question)
        response = self.llm_client.think([{"role": "user", "content": prompt}])
        if not response:
            return []

        plan = self._parse_plan(response)
        if plan:
            self._emit("plan", steps=plan)
        else:
            self._emit("error", text=f"计划解析失败，原始响应：\n{response}")
        return plan

    @staticmethod
    def _parse_plan(text: str) -> list[str]:
        """从模型输出里解析出步骤列表。

        优先解析 ```python 代码块里的 Python 列表（第四章的做法），
        解析不出来时再兜底尝试任意列表字面量、以及编号/项目符号行。
        """
        candidates: list[str] = []

        for match in _FENCED_PYTHON_PATTERN.finditer(text):
            candidates.append(match.group(1).strip())

        # 没有代码块时，直接截取第一个 [...] 片段
        start, end = text.find("["), text.rfind("]")
        if 0 <= start < end:
            candidates.append(text[start : end + 1])

        for candidate in candidates:
            try:
                value = ast.literal_eval(candidate)
            except (ValueError, SyntaxError):
                continue
            if isinstance(value, (list, tuple)):
                steps = [str(item).strip() for item in value if str(item).strip()]
                if steps:
                    return steps

        # 最后的兜底：按编号或项目符号切行
        lines = [match.group(1).strip() for match in _NUMBERED_LINE_PATTERN.finditer(text)]
        return [line for line in lines if line]

    # ---------------- 执行阶段 ----------------

    def _execute(self, question: str, plan: list[str]) -> str:
        history = ""
        response = ""

        for index, step in enumerate(plan, start=1):
            self._emit("status", text=f"\n-> 执行步骤 {index}/{len(plan)}：{step}")

            prompt = EXECUTOR_PROMPT_TEMPLATE.format(
                question=question,
                plan=plan,
                history=history or "（暂无，这是第一步）",
                current_step=step,
            )
            response = self.llm_client.think([{"role": "user", "content": prompt}])

            # 某一步返回空时重试一次，避免整条计划因为一次抖动而失效
            if not response:
                self._emit("status", text="   ⚠️ 本步返回为空，重试一次……")
                response = self.llm_client.think([{"role": "user", "content": prompt}])

            response = response or "（本步骤未返回结果）"
            self.step_results.append(response)
            history += f"步骤 {index}: {step}\n结果: {response}\n\n"

            self._emit("step_result", index=index, total=len(plan), step=step, result=response)

        return self.step_results[-1] if self.step_results else ""

    def _emit(self, event_type: str, **data: object) -> None:
        if self.sink is not None:
            self.sink(Event(event_type, dict(data)))

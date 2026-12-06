"""Reflection 智能体：执行 → 反思 → 优化。

对应第四章 4.4 节。在拿到"初稿"之后，让模型扮演评审员挑毛病，
再根据反馈产出"修订稿"，循环到评审员认为无需改进或达到迭代上限。

在第四章的纯提示词反思之外，这里多加了两道工程约束：
1. compile() 静态语法检查，语法错误不必再浪费一次反思调用；
2. 要求评审员输出显式结论行，避免"算法已最优但实现还能优化"被误判成收敛。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agent.events import Event, EventSink, build_sink
from agent.llm import LLMClient
from agent.memory import Memory

INITIAL_PROMPT_TEMPLATE = """你是一位资深的 Python 程序员。请根据以下要求，编写一个 Python 函数。

要求：{task}

注意：请先给出一个正确、直接、容易看懂的实现，不必刻意做性能优化。

你的代码必须包含完整的函数签名、文档字符串，并遵循 PEP 8 编码规范。

请直接输出代码，不要包含任何额外的解释。"""

REFLECT_PROMPT_TEMPLATE = """你是一位极其严格的代码评审专家和资深算法工程师，对代码的性能有极致的要求。

你的任务是审查以下 Python 代码，并专注于找出其在算法效率上的主要瓶颈。

# 原始任务：
{task}

# 待审查的代码：
```python
{code}
```

请分析该代码的时间复杂度，并思考是否存在一种算法上更优的解决方案来显著提升性能。
如果存在，请清晰地指出当前算法的不足，并提出具体的、可行的改进算法建议（例如，使用筛法替代试除法）。

最后必须单独输出一行结论，格式严格为下面两种之一：
- 「结论：需要改进」——当还有值得动手做的改进时（哪怕只是常数因子层面的）
- 「结论：无需改进」——只有当代码已经足够好、继续迭代没有收益时

请直接输出你的反馈，不要包含任何额外的解释。"""

REFINE_PROMPT_TEMPLATE = """你是一位资深的 Python 程序员。你正在根据一位代码评审专家的反馈来优化你的代码。

# 原始任务：
{task}

# 你上一轮尝试的代码：
```python
{last_code_attempt}
```

评审员的反馈：
{feedback}

请根据评审员的反馈，生成一个优化后的新版本代码。
你的代码必须包含完整的函数签名、文档字符串，并遵循 PEP 8 编码规范。

请直接输出优化后的代码，不要包含任何额外的解释。"""

_FENCED_CODE_PATTERN = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)

# 收敛判断：优先读评审员给出的显式结论行；模型没按格式输出时，
# 退回"结尾处是否出现无需改进/优化"这个兜底判据。
# 注意不能只匹配"已达最优"——评审员常说"算法已最优，但实现还有优化空间"，
# 那是在提改进建议，不是收工。
_VERDICT_PATTERN = re.compile(r"结论\s*[:：]\s*(无需改进|需要改进|无需优化|需要优化)")
_NO_MORE_PATTERN = re.compile(r"无需(?:任何|进一步)?(?:算法(?:层面|级)?的?)?(?:改进|优化)")


@dataclass
class ReflectionAgent:
    """带短期记忆的反思型智能体。"""

    llm_client: LLMClient
    max_iterations: int = 3
    verbose: bool = True
    sink: EventSink | None = None
    memory: Memory = field(default_factory=Memory)
    converged: bool = False

    def __post_init__(self) -> None:
        if self.sink is None:
            self.sink = build_sink(self.verbose)

    def run(self, task: str) -> str | None:
        """执行 - 反思 - 优化，返回最终版本。"""
        self.memory = Memory()
        self.converged = False

        self._emit("status", text=f"\n--- 开始处理任务 ---\n任务：{task}")

        # 1. 初始执行（初稿）
        self._emit("status", text="\n--- 正在生成初稿 ---")
        initial = self.llm_client.think(
            [{"role": "user", "content": INITIAL_PROMPT_TEMPLATE.format(task=task)}]
        )
        if not initial:
            self._emit("error", text="初稿生成失败，任务终止。")
            return None
        self.memory.add_record(Memory.EXECUTION, initial)
        self._emit("execution", index=1, code=initial)

        # 2. 迭代：反思 + 优化
        for round_index in range(1, self.max_iterations + 1):
            self._emit("status", text=f"\n--- 第 {round_index}/{self.max_iterations} 轮迭代 ---")

            last_code = self.memory.get_last_execution() or ""

            # a. 反思：先做零成本的语法检查，再让 LLM 评审
            feedback = self._static_check(last_code)
            if feedback:
                self._emit("status", text=f"🔧 静态检查发现问题：{feedback}")
            else:
                self._emit("status", text="-> 正在反思……")
                feedback = self.llm_client.think(
                    [
                        {
                            "role": "user",
                            "content": REFLECT_PROMPT_TEMPLATE.format(task=task, code=last_code),
                        }
                    ]
                )

            if not feedback:
                self._emit("status", text="⚠️ 反思未返回内容，迭代终止。")
                break

            self.memory.add_record(Memory.REFLECTION, feedback)
            self._emit("reflection", index=round_index, text=feedback)

            # b. 收敛判断
            if self._is_converged(feedback):
                self.converged = True
                self._emit("status", text="\n✅ 评审员认为已无需改进，任务收敛。")
                break

            # c. 优化（修订稿）
            self._emit("status", text="-> 正在优化……")
            refined = self.llm_client.think(
                [
                    {
                        "role": "user",
                        "content": REFINE_PROMPT_TEMPLATE.format(
                            task=task,
                            last_code_attempt=last_code,
                            feedback=feedback,
                        ),
                    }
                ]
            )
            if not refined:
                self._emit("status", text="⚠️ 优化未返回内容，迭代终止。")
                break

            # 优化后和上一版一模一样，说明已经改不动了，不必再花调用
            if refined.strip() == last_code.strip():
                self.converged = True
                self._emit("status", text="\n✅ 优化结果与上一版一致，视为收敛。")
                break

            self.memory.add_record(Memory.EXECUTION, refined)
            self._emit(
                "execution",
                index=self.memory.count(Memory.EXECUTION),
                code=refined,
            )

        final_code = self.memory.get_last_execution() or ""
        executions = self.memory.count(Memory.EXECUTION)
        reflections = self.memory.count(Memory.REFLECTION)
        self._emit("status", text="\n--- 任务完成 ---")
        self._emit(
            "status",
            text=f"共执行 {executions} 版、反思 {reflections} 次；是否收敛：{'是' if self.converged else '否（达到迭代上限）'}",
        )
        self._emit("answer", text=final_code, converged=self.converged, versions=executions)
        return final_code

    # ---------------- 收敛判断与静态检查 ----------------

    @staticmethod
    def _is_converged(feedback: str) -> bool:
        """判断评审员是否已经认可当前实现。"""
        verdicts = _VERDICT_PATTERN.findall(feedback or "")
        if verdicts:
            return verdicts[-1] in ("无需改进", "无需优化")
        # 没写结论行时只看结尾，避免把中间提到的"无需修改某某"当成整体收工
        return bool(_NO_MORE_PATTERN.search((feedback or "").strip()[-120:]))

    @staticmethod
    def _static_check(code: str) -> str:
        """用 compile() 校验代码语法。

        返回空字符串表示语法没问题；否则返回一条可直接当反馈用的错误信息。
        """
        candidate = _FENCED_CODE_PATTERN.search(code)
        source = candidate.group(1) if candidate else code
        source = source.strip()
        if not source:
            return "上一轮输出为空，请给出完整的 Python 函数实现。"

        try:
            compile(source, "<generated>", "exec")
        except SyntaxError as exc:
            return f"上一轮代码没有通过语法检查：第 {exc.lineno} 行 {exc.msg}。请修正语法错误。"
        except ValueError as exc:
            return f"上一轮代码无法编译：{exc}。"
        return ""

    def _emit(self, event_type: str, **data: object) -> None:
        if self.sink is not None:
            self.sink(Event(event_type, dict(data)))

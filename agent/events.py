"""事件层：让智能体的运行过程可以被不同"后端"消费。

同一个执行过程有三种看法：
    - 命令行：直接打印成人能读的日志（ConsoleSink）
    - Web 界面：通过 SSE 推给浏览器，渲染成时间线（server/app.py 里注册的 sink）
    - 单元测试：什么也不输出（NullSink）

对应关系：
    status       一条普通进度信息，例如"第 1 步"
    thought      模型的思考
    action       决定调用的工具与参数
    observation  工具返回的结果
    plan         Plan-and-Solve 生成的计划
    step_result  Plan-and-Solve 某一步的执行结果
    execution    Reflection 生成的一版代码
    reflection   Reflection 的评审意见
    answer       最终答案
    error        异常信息
    done         本轮结束
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class Event:
    """一次运行事件。"""

    type: str
    data: dict[str, Any] = field(default_factory=dict)


EventSink = Callable[[Event], None]


class NullSink:
    """什么都不做的 sink，用于安静运行。"""

    def __call__(self, event: Event) -> None:  # noqa: ARG002
        return None


class ConsoleSink:
    """把事件渲染成命令行日志。"""

    def __init__(self, verbose: bool = True) -> None:
        self.verbose = verbose
        self.text: list[str] = []

    def __call__(self, event: Event) -> None:
        if not self.verbose:
            return

        kind, data = event.type, event.data

        if kind == "status":
            print(data.get("text", ""))
        elif kind == "thought":
            print(f"🤔 思考：{data.get('text', '')}")
        elif kind == "action":
            print(f"🎬 行动：{data.get('tool')}[{data.get('input', '')}]")
        elif kind == "observation":
            print(f"👀 观察：{data.get('text', '')}")
        elif kind == "plan":
            print("\n✅ 计划已生成：")
            for index, step in enumerate(data.get("steps", []), start=1):
                print(f"   {index}. {step}")
        elif kind == "step_result":
            print(f"   ✅ 结果：{data.get('result', '')}")
        elif kind == "answer":
            print(f"🎉 最终答案：{data.get('text', '')}")
        elif kind == "error":
            print(f"❌ {data.get('text', '')}")
        # execution / reflection / done 在命令行里不额外打印：
        # 代码和评审意见在流式输出阶段已经显示过了


def build_sink(verbose: bool = True) -> EventSink:
    """按需构造 sink：verbose 时打印，否则静默。"""
    return ConsoleSink(verbose=verbose) if verbose else NullSink()

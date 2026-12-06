"""第四章三种经典智能体范式的实现。

模块划分与书中章节的对应关系：
    llm.py         4.1.3  封装基础 LLM 调用
    tools.py       4.2.2  工具定义与注册表（书中叫 ToolExecutor）
    react.py       4.2.3  ReAct 智能体
    plan_solve.py  4.3    Plan-and-Solve 智能体
    memory.py      4.4.2  短期记忆
    reflection.py  4.4.3  Reflection 智能体
"""

from agent.events import ConsoleSink, Event, EventSink, NullSink, build_sink
from agent.llm import HelloAgentsLLM, LLMClient
from agent.memory import Memory
from agent.plan_solve import PlanAndSolveAgent
from agent.react import ReActAgent, ReActStep
from agent.reflection import ReflectionAgent
from agent.tools import Tool, ToolRegistry, build_default_registry

import sys as _sys

# Windows 控制台默认是 GBK，打印 emoji 会直接抛 UnicodeEncodeError。
# 导入本包时顺手把标准输出切成 UTF-8，其他平台无副作用。
if hasattr(_sys.stdout, "reconfigure"):
    try:
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - 输出编码只是锦上添花，失败不影响功能
        pass


__version__ = "1.0.0"

__all__ = [
    "ConsoleSink",
    "Event",
    "EventSink",
    "HelloAgentsLLM",
    "LLMClient",
    "Memory",
    "NullSink",
    "PlanAndSolveAgent",
    "ReActAgent",
    "ReActStep",
    "ReflectionAgent",
    "Tool",
    "ToolRegistry",
    "build_default_registry",
    "build_sink",
]

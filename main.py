"""命令行入口。

用法：
    python main.py tools                       # 查看已注册的工具
    python main.py react   "问题"              # ReAct：边想边做，可调用工具
    python main.py plan    "问题"              # Plan-and-Solve：先规划后执行
    python main.py reflect "任务"              # Reflection：执行-反思-优化
    python main.py demo                        # 依次演示三种范式
    python main.py web                         # 启动 Web 对话界面（http://127.0.0.1:8000）
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

from agent.llm import HelloAgentsLLM
from agent.plan_solve import PlanAndSolveAgent
from agent.react import ReActAgent
from agent.reflection import ReflectionAgent
from agent.tools import build_default_registry

DEMO_QUESTIONS = {
    "react": "帮我查一下成都现在的天气，然后根据天气推荐两个适合去的景点。",
    "plan": (
        "一个水果店周一卖出了 15 个苹果。周二卖出的苹果数量是周一的两倍。"
        "周三卖出的数量比周二少了 5 个。请问这三天总共卖出了多少个苹果？"
    ),
    "reflect": "编写一个 Python 函数，找出 1 到 n 之间所有的素数（prime numbers）。",
}


class CallCounter:
    """统计模型调用次数，用来观察每种范式的开销。"""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls = 0

    def think(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        self.calls += 1
        return self._inner.think(messages, temperature=temperature)


def _make_client(quiet: bool, **kwargs: Any) -> CallCounter:
    return CallCounter(HelloAgentsLLM(verbose=not quiet, **kwargs))


def _report(name: str, counter: CallCounter, elapsed: float, answer: str | None) -> int:
    print("\n" + "=" * 60)
    print(f"{name} 结束：模型调用 {counter.calls} 次，耗时 {elapsed:.1f} 秒")
    if answer:
        print(f"答案：{answer}")
        return 0
    print("未得到最终答案（详见上方日志）")
    return 1


def run_react(question: str, quiet: bool, max_steps: int) -> int:
    client = _make_client(quiet)
    agent = ReActAgent(
        llm_client=client,
        tool_registry=build_default_registry(),
        max_steps=max_steps,
        verbose=not quiet,
    )
    started = time.perf_counter()
    answer = agent.run(question)
    elapsed = time.perf_counter() - started
    print(f"终止原因：{agent.stop_reason}")
    return _report("ReAct", client, elapsed, answer)

def run_plan(question: str, quiet: bool) -> int:
    client = _make_client(quiet)
    agent = PlanAndSolveAgent(llm_client=client, verbose=not quiet)
    started = time.perf_counter()
    answer = agent.run(question)
    elapsed = time.perf_counter() - started
    print(f"共 {len(agent.plan)} 个计划步骤")
    return _report("Plan-and-Solve", client, elapsed, answer)


def run_reflect(task: str, quiet: bool, max_iterations: int) -> int:
    client = _make_client(quiet)
    agent = ReflectionAgent(llm_client=client, max_iterations=max_iterations, verbose=not quiet)
    started = time.perf_counter()
    answer = agent.run(task)
    elapsed = time.perf_counter() - started
    return _report("Reflection", client, elapsed, answer)


def run_web(host: str, port: int, reload: bool) -> int:
    """启动 Web 对话界面。"""
    try:
        import uvicorn
    except ImportError:
        print("缺少依赖：pip install fastapi uvicorn")
        return 1

    from server.app import app as web_app

    print(f"🌐 对话界面已启动：http://{host}:{port}")
    if reload:
        uvicorn.run("server.app:app", host=host, port=port, reload=True)
    else:
        uvicorn.run(web_app, host=host, port=port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="三种经典 Agent 范式的命令行入口")
    sub = parser.add_subparsers(dest="mode", required=True)

    sub.add_parser("tools", help="列出已注册的工具")

    p_react = sub.add_parser("react", help="ReAct 范式")
    p_react.add_argument("question", nargs="?", default=DEMO_QUESTIONS["react"])
    p_react.add_argument("--max-steps", type=int, default=5)

    p_plan = sub.add_parser("plan", help="Plan-and-Solve 范式")
    p_plan.add_argument("question", nargs="?", default=DEMO_QUESTIONS["plan"])

    p_reflect = sub.add_parser("reflect", help="Reflection 范式")
    p_reflect.add_argument("task", nargs="?", default=DEMO_QUESTIONS["reflect"])
    p_reflect.add_argument("--max-iterations", type=int, default=3)

    sub.add_parser("demo", help="依次演示三种范式")

    p_web = sub.add_parser("web", help="启动 Web 对话界面")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8000)
    p_web.add_argument("--reload", action="store_true", help="改代码自动重启（开发用）")

    for item in (p_react, p_plan, p_reflect):
        item.add_argument("--quiet", action="store_true", help="不打印模型流式输出")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.mode == "tools":
        for line in build_default_registry().describe().splitlines():
            print(line)
        return 0

    if args.mode == "react":
        return run_react(args.question, args.quiet, args.max_steps)
    if args.mode == "plan":
        return run_plan(args.question, args.quiet)
    if args.mode == "reflect":
        return run_reflect(args.task, args.quiet, args.max_iterations)

    if args.mode == "web":
        return run_web(args.host, args.port, args.reload)

    # demo：依次跑三种范式
    codes = [
        run_react(DEMO_QUESTIONS["react"], False, 5),
        run_plan(DEMO_QUESTIONS["plan"], False),
        run_reflect(DEMO_QUESTIONS["reflect"], False, 3),
    ]
    return 0 if all(code == 0 for code in codes) else 1


if __name__ == "__main__":
    sys.exit(main())

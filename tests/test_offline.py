"""离线自测：用假的 LLM 验证三种范式的控制流与解析逻辑，无需网络和密钥。

运行：
    python tests/test_offline.py
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.memory import Memory  # noqa: E402
from agent.plan_solve import PlanAndSolveAgent  # noqa: E402
from agent.react import ReActAgent  # noqa: E402
from agent.reflection import ReflectionAgent  # noqa: E402
from agent.tools import ToolRegistry, calculator  # noqa: E402

CHECKS = 0


def check(condition: bool, message: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(f"断言失败：{message}")


class ScriptedLLM:
    """按脚本依次返回预设回复的假 LLM。"""

    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def think(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        self.prompts.append(messages[-1]["content"])
        return self.responses.pop(0) if self.responses else ""


# ============================ 工具系统 ============================


def test_calculator() -> None:
    check(calculator("(123+456)*789/12").endswith("= 38069.25"), "四则运算")
    check("1024" in calculator("2^10"), "乘方与全角替换")
    check(calculator("（3+4）×2").endswith("= 14"), "全角括号与乘号")
    check(calculator("10/4").endswith("= 2.5"), "小数除法")
    check(calculator("1+").startswith("错误"), "语法错误要降级为错误信息")
    check(calculator("__import__('os').system('echo hi')").startswith("错误"), "拒绝任意代码执行")


def test_registry() -> None:
    registry = ToolRegistry()
    registry.register("Echo", "回显输入", lambda text: f"echo:{text}")
    registry.register("Boom", "会抛异常的工具", lambda: (_ for _ in ()).throw(RuntimeError("炸了")))
    registry.register("Combine", "两参数工具", lambda city, weather: f"{city}/{weather}")

    check(registry.execute("Echo", "hello") == "echo:hello", "Tool[参数] 形式")
    check(registry.execute("Echo", '"hello"') == "echo:hello", "带引号的参数")
    check(registry.execute("Echo", 'text="hello"') == "echo:hello", "key=value 形式的单参数")
    check(registry.execute("Missing", "x").startswith("错误：未找到"), "未定义工具要返回错误")

    check(registry.execute("Combine", 'city="成都", weather="晴"') == "成都/晴", "多参数解析")
    check(registry.execute("Combine", "成都, 晴") == "成都/晴", "多参数逗号分隔的位置写法")
    check("缺少参数" in registry.execute("Combine", 'city="成都"'), "缺少参数要报错")
    check("未知参数" in registry.execute("Combine", 'town="成都", weather="晴"'), "未知参数要报错")

    check("执行时出现异常" in registry.execute("Boom", ""), "工具异常要降级为观察结果")
    check("Boom()" in registry.describe(), "工具清单要带签名")


# ============================ ReAct ============================


def test_react_basic() -> None:
    llm = ScriptedLLM(
        "Thought: 需要先计算。\nAction: Calculator[(123+456)*789/12]",
        "Thought: 已经算出结果。\nAction: Finish[结果是 38069.25]",
    )
    agent = ReActAgent(llm_client=llm, tool_registry=_registry(), verbose=False)
    answer = agent.run("(123+456)*789/12 等于多少？")

    check(answer == "结果是 38069.25", "应返回 Finish 中的答案")
    check(len(agent.steps) == 2, "应记录两步")
    check("Observation: (123+456)*789/12 = 38069.25" in "".join(agent.history), "观察结果要写回历史")
    check("Calculator" in llm.prompts[0], "提示词里要列出工具")


def test_react_self_corrects_on_unknown_tool() -> None:
    llm = ScriptedLLM(
        "Thought: 先搜索一下。\nAction: Google[成都天气]",
        "Thought: 该工具不存在，改用已知信息回答。\nAction: Finish[暂无实时数据]",
    )
    agent = ReActAgent(llm_client=llm, tool_registry=_registry(), verbose=False)
    answer = agent.run("成都天气如何？")

    check(answer == "暂无实时数据", "工具不存在时不应中断流程")
    check(agent.steps[0].observation.startswith("错误：未找到"), "错误要作为观察回灌")


def test_react_stops_at_max_steps() -> None:
    llm = ScriptedLLM(*["Thought: 再算一次。\nAction: Calculator[1+1]"] * 5)
    agent = ReActAgent(llm_client=llm, tool_registry=_registry(), max_steps=3, verbose=False)
    answer = agent.run("一直算")

    check(answer is None, "达到步数上限应返回 None")
    check("最大步数" in agent.stop_reason, "终止原因要说明")
    check(len(agent.steps) == 3, "最多只跑 3 步")


def test_react_stops_on_bad_format() -> None:
    llm = ScriptedLLM("我不打算按格式回答", "还是不按格式")
    agent = ReActAgent(llm_client=llm, tool_registry=_registry(), verbose=False)
    check(agent.run("随便") is None, "连续格式错误应终止")
    check("连续两次" in agent.stop_reason, "终止原因要说明")


def test_react_truncates_extra_pairs() -> None:
    llm = ScriptedLLM(
        "Thought: 先算。\nAction: Calculator[1+1]\nThought: 多余的一对\nAction: Finish[不该出现]",
        "Thought: 结束。\nAction: Finish[2]",
    )
    agent = ReActAgent(llm_client=llm, tool_registry=_registry(), verbose=False)
    answer = agent.run("1+1 等于几")

    check(answer == "2", "多输出的 Thought-Action 要被截断")
    check(len(agent.steps) == 2, "第一轮应只执行一次工具")


# ============================ Plan-and-Solve ============================


def test_plan_parsing() -> None:
    check(PlanAndSolveAgent._parse_plan('```python\n["甲", "乙"]\n```') == ["甲", "乙"], "解析代码块")
    check(PlanAndSolveAgent._parse_plan('计划如下：["甲", "乙"]') == ["甲", "乙"], "解析裸列表")
    check(PlanAndSolveAgent._parse_plan("1. 第一步\n2. 第二步") == ["第一步", "第二步"], "解析编号行")
    check(PlanAndSolveAgent._parse_plan("完全不是计划") == [], "无法解析时返回空")


def test_plan_and_solve_run() -> None:
    llm = ScriptedLLM('```python\n["算周二的销量", "算三天总销量"]\n```', "30", "70")
    agent = PlanAndSolveAgent(llm_client=llm, verbose=False)
    answer = agent.run("水果店三天卖了多少苹果？")

    check(answer == "70", "返回最后一步的结果")
    check(agent.plan == ["算周二的销量", "算三天总销量"], "计划被正确保存")
    check(agent.step_results == ["30", "70"], "每步结果被记录")
    check("30" in llm.prompts[2], "第二步的提示词要包含第一步结果")


def test_plan_failure() -> None:
    llm = ScriptedLLM("我想不出来")
    agent = PlanAndSolveAgent(llm_client=llm, verbose=False)
    check(agent.run("问题") is None, "无法生成计划时应终止")


# ============================ Reflection ============================


def test_reflection_converges() -> None:
    initial = "```python\ndef find_primes(n):\n    return [x for x in range(2, n + 1)]\n```"
    feedback = "当前实现没有做素数判断，且效率可以提升。"
    refined = "```python\ndef find_primes(n):\n    return []\n```"
    converged_feedback = "当前已是 O(n log log n)，无需改进。"

    llm = ScriptedLLM(initial, feedback, refined, converged_feedback)
    agent = ReflectionAgent(llm_client=llm, max_iterations=3, verbose=False)
    final = agent.run("找出 1 到 n 之间的素数")

    check(agent.converged is True, "应因「无需改进」收敛")
    check(agent.memory.count(Memory.EXECUTION) == 2, "应有 2 版代码")
    check(agent.memory.count(Memory.REFLECTION) == 2, "应有 2 次反思")
    check(final is not None and "find_primes" in final, "返回最终版本")


def test_reflection_static_check_skips_llm() -> None:
    broken = "```python\ndef find_primes(n):\n    return [\n```"
    fixed = "```python\ndef find_primes(n):\n    return []\n```"

    llm = ScriptedLLM(broken, fixed, "无需改进。")
    agent = ReflectionAgent(llm_client=llm, max_iterations=3, verbose=False)
    agent.run("找出 1 到 n 之间的素数")

    check(len(llm.prompts) == 3, "语法错误那一轮不应该额外调用反思模型")
    check("语法检查" in (agent.memory.records[1]["content"] or ""), "静态检查结果要记入反馈")


def test_reflection_convergence_keywords() -> None:
    agent = ReflectionAgent(llm_client=ScriptedLLM(), verbose=False)

    # 显式结论行优先
    check(agent._is_converged("分析完毕。\n结论：无需改进"), "结论行判定收敛")
    check(not agent._is_converged("分析完毕。\n结论：需要改进"), "结论行判定继续迭代")

    # 没写结论行时，看结尾
    check(agent._is_converged("无需改进。"), "结尾出现无需改进即收敛")
    check(agent._is_converged("综合来看，当前实现无需算法层面的改进。"), "结尾的变体表述")

    # 这些是在提改进建议，不能误判成收工
    for text in [
        "该实现思路层面已达最优。",
        "综上，算法类别已最优，但实现层面存在明确的、可执行的性能改进空间。",
        "无需替换为试除法，建议改用分段筛。",
        "当前仍有常数因子优化空间，建议使用切片赋值。",
    ]:
        check(not agent._is_converged(text), f"不应判定为收敛：{text}")


def test_reflection_stops_when_output_unchanged() -> None:
    code = "```python\ndef f(n):\n    return []\n```"
    llm = ScriptedLLM(code, "还能再优化一点。", code)  # 优化后与上一版完全相同
    agent = ReflectionAgent(llm_client=llm, max_iterations=3, verbose=False)
    agent.run("写个函数")

    check(agent.converged is True, "改不动时应判定收敛")
    check(agent.memory.count(Memory.EXECUTION) == 1, "不应重复记录相同版本")


def test_memory() -> None:
    memory = Memory()
    memory.add_record(Memory.EXECUTION, "v1")
    memory.add_record(Memory.REFLECTION, "改这里")
    memory.add_record(Memory.EXECUTION, "v2")

    check(memory.get_last_execution() == "v2", "取最近一次执行")
    check(memory.get_last_reflection() == "改这里", "取最近一次反思")
    check("--- 评审员反馈 ---" in memory.get_trajectory(), "轨迹序列化")
    check(len(memory) == 3, "记录条数")


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("Calculator", "计算数学表达式", calculator)
    return registry


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"✅ {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"❌ {test.__name__}: {exc}")

    print(f"\n共 {len(tests)} 组用例、{CHECKS} 条断言，失败 {failed} 组。")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

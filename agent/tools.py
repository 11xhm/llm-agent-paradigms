"""工具系统：工具注册表 + 内置工具。

对应第四章 4.2.2 节。一个工具需要三要素：名称（模型在 Action 里调用）、
描述（模型据此判断何时使用）、执行逻辑（真正干活的函数）。

第四章用 ToolExecutor 管理工具；这里在同样的设计上加了两点工程处理：
1. 用 inspect 校验参数，模型传错参数不会让整个流程崩掉，而是返回一条错误观察；
2. 同时支持 ``Search[查询词]`` 和 ``Search(query="查询词")`` 两种写法。
"""

from __future__ import annotations

import ast
import inspect
import operator
import re
from dataclasses import dataclass
from typing import Any, Callable

from agent.config import get_env


class ToolArgumentError(ValueError):
    """工具参数不合法（模型给错了名字、少了参数等）。"""


@dataclass
class Tool:
    """一个可被智能体调用的工具。"""

    name: str
    description: str
    func: Callable[..., Any]

    @property
    def params(self) -> list[inspect.Parameter]:
        """工具函数的显式参数列表（忽略 *args / **kwargs）。"""
        parameters = inspect.signature(self.func).parameters.values()
        return [
            p
            for p in parameters
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]

    @property
    def signature_text(self) -> str:
        return "({})".format(", ".join(p.name for p in self.params))


class ToolRegistry:
    """工具注册表：负责注册、描述与执行工具。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # ---------------- 注册 ----------------

    def register(self, name: str, description: str, func: Callable[..., Any]) -> Tool:
        """注册一个工具。"""
        if not name or not callable(func):
            raise ValueError("工具名称不能为空，且 func 必须可调用。")
        if name in self._tools:
            print(f"⚠️ 工具 '{name}' 已存在，将被覆盖。")
        tool = Tool(name=name, description=description.strip(), func=func)
        self._tools[name] = tool
        return tool

    def tool(self, name: str, description: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """装饰器写法注册工具。

        用法：
            @registry.tool("Calculator", "计算数学表达式")
            def calculator(expression: str) -> str: ...
        """

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self.register(name, description, func)
            return func

        return decorator

    # ---------------- 查询 ----------------

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> str:
        """生成工具清单文本，直接塞进提示词的 {tools} 占位符。"""
        if not self._tools:
            return "（无可用工具）"
        return "\n".join(
            f"- {tool.name}{tool.signature_text}: {tool.description}" for tool in self._tools.values()
        )

    # 保持与第四章 ToolExecutor 一致的调用名，方便对照书本代码
    registerTool = register
    getTool = get
    getAvailableTools = describe

    # ---------------- 执行 ----------------

    def execute(self, name: str, raw_input: str) -> str:
        """执行工具，永远返回字符串（出错时返回错误描述，不抛异常）。

        这一点很关键：工具错误会作为 Observation 回灌给模型，让模型自己纠正，
        而不是让整个智能体流程中断。
        """
        tool = self._tools.get(name)
        if tool is None:
            available = "、".join(self.names()) or "无"
            return f"错误：未找到名为 '{name}' 的工具。可用工具：{available}。请从可用工具中重新选择。"

        try:
            args, kwargs = self._bind_arguments(tool, raw_input)
        except ToolArgumentError as exc:
            return (
                f"错误：调用工具 '{name}' 的参数不合法（{exc}）。"
                f"该工具签名：{name}{tool.signature_text}。请修正参数后重试。"
            )

        try:
            return str(tool.func(*args, **kwargs))
        except Exception as exc:  # 工具内部异常同样降级为观察结果
            return f"错误：工具 '{name}' 执行时出现异常：{exc}"

    def _bind_arguments(self, tool: Tool, raw_input: str) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """把模型给出的原始字符串转换成工具函数的实参。"""
        params = tool.params
        raw = (raw_input or "").strip()

        # 无参工具：忽略模型给的内容
        if not params:
            return (), {}

        # 单参工具：整体作为唯一参数（兼容 Search["查询词"] 与 Search[查询词]）
        if len(params) == 1:
            value = _strip_quotes(raw)
            match = re.fullmatch(r"(\w+)\s*=\s*(.+)", raw, re.S)
            if match and match.group(1) == params[0].name:
                value = _strip_quotes(match.group(2).strip())
            if not value:
                raise ToolArgumentError(f"缺少参数 {params[0].name}")
            return (value,), {}

        # 多参工具：必须写成 key="value", key2="value2"
        kwargs = _parse_kwargs(raw)
        if not kwargs:
            # 模型偶尔会把参数写成 Tool[成都, 烟霾]，按位置对齐即可，不必白跑一步
            parts = [part.strip() for part in re.split(r"[,，]", raw) if part.strip()]
            if len(parts) == len(params):
                return tuple(_strip_quotes(part) for part in parts), {}
            raise ToolArgumentError(
                "需要按 " + ", ".join(f'{p.name}="值"' for p in params) + " 的形式提供参数"
            )

        allowed = {p.name for p in params}
        unknown = set(kwargs) - allowed
        if unknown:
            raise ToolArgumentError("未知参数 " + "、".join(sorted(unknown)))

        missing = [p.name for p in params if p.name not in kwargs and p.default is inspect.Parameter.empty]
        if missing:
            raise ToolArgumentError("缺少参数 " + "、".join(missing))

        try:
            inspect.signature(tool.func).bind(**kwargs)
        except TypeError as exc:
            raise ToolArgumentError(str(exc)) from exc

        return (), kwargs


def _strip_quotes(text: str) -> str:
    """去掉包裹在参数外的引号（含中文引号）。"""
    text = text.strip()
    pairs = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("`", "`")]
    for left, right in pairs:
        if len(text) >= 2 and text.startswith(left) and text.endswith(right):
            return text[1:-1].strip()
    return text


def _parse_kwargs(text: str) -> dict[str, str]:
    """解析 ``key="value", key2="value2"`` 形式的参数串。"""
    pattern = re.compile(
        r'(\w+)\s*=\s*"([^"]*)"'
        r"|(\w+)\s*=\s*'([^']*)'"
        r"|(\w+)\s*=\s*“([^”]*)”"
        r"|(\w+)\s*=\s*([^,，]+)"
    )
    kwargs: dict[str, str] = {}
    for match in pattern.finditer(text):
        groups = match.groups()
        name = groups[0] or groups[2] or groups[4] or groups[6]
        value = groups[1] if groups[0] else groups[3] if groups[2] else groups[5] if groups[4] else groups[7]
        if name and value is not None:
            kwargs[name.strip()] = _strip_quotes(value.strip())
    return kwargs


# ============================ 内置工具 ============================

# 只允许这些运算符和函数，避免执行任意代码
_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def calculator(expression: str) -> str:
    """安全地计算四则/乘方/开方等数学表达式。"""
    text = _normalize_expression(expression)
    if not text:
        return "错误：计算表达式为空。"

    try:
        node = ast.parse(text, mode="eval")
        value = _eval_node(node.body)
    except Exception as exc:
        return f"错误：无法计算表达式 '{expression}'（{exc}）。请给出纯数学表达式，例如 (123+456)*789/12。"

    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{text} = {value}"


def _normalize_expression(expression: str) -> str:
    """把中文/全角符号换成 Python 能算的写法。"""
    table = str.maketrans(
        {
            "×": "*",
            "÷": "/",
            "（": "(",
            "）": ")",
            "，": ",",
            "。": ".",
            "^": "**",
            " ": "",
        }
    )
    return expression.translate(table).strip()


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        import math

        funcs = {
            "abs": abs,
            "round": round,
            "pow": pow,
            "min": min,
            "max": max,
            "sqrt": math.sqrt,
            "log": math.log,
            "sin": math.sin,
            "cos": math.cos,
        }
        func = funcs.get(node.func.id)
        if func is not None and not node.keywords:
            return func(*[_eval_node(arg) for arg in node.args])
    raise ValueError("表达式里包含不支持的语法（只允许数字、四则运算、乘方与常见数学函数）")


def search(query: str) -> str:
    """通过 Tavily 搜索网页，优先返回综合答案，否则返回前三条摘要。"""
    api_key = get_env("TAVILY_API_KEY")
    if not api_key:
        return "错误：未配置 TAVILY_API_KEY，无法联网搜索。"

    try:
        from tavily import TavilyClient
    except ImportError:
        return "错误：未安装 tavily-python，无法联网搜索。"

    try:
        client = TavilyClient(api_key=api_key)
        result = client.search(query=query, search_depth="basic", include_answer=True)
    except Exception as exc:
        return f"错误：搜索 '{query}' 时出现问题：{exc}"

    if result.get("answer"):
        return result["answer"]

    items = result.get("results") or []
    if not items:
        return f"没有找到与 '{query}' 相关的信息。"

    lines = []
    for index, item in enumerate(items[:3], start=1):
        lines.append(f"[{index}] {item.get('title', '')}\n{item.get('content', '')[:300]}")
    return "\n\n".join(lines)


_WEATHER_ZH = {
    "sunny": "晴",
    "clear": "晴",
    "partly cloudy": "多云",
    "cloudy": "阴",
    "overcast": "阴",
    "mist": "薄雾",
    "fog": "雾",
    "smoky haze": "烟霾",
    "haze": "霾",
    "light rain": "小雨",
    "moderate rain": "中雨",
    "heavy rain": "大雨",
    "patchy rain nearby": "零星小雨",
    "light drizzle": "毛毛雨",
    "thunderstorm": "雷阵雨",
    "snow": "雪",
    "light snow": "小雪",
}


def query_weather(city: str) -> str:
    """通过 wttr.in 查询城市实时天气。"""
    import requests

    try:
        response = requests.get(f"https://wttr.in/{city}?format=j1", timeout=15)
        response.raise_for_status()
        data = response.json()
        current = data["current_condition"][0]
        description = current["weatherDesc"][0]["value"]
        description = _WEATHER_ZH.get(description.strip().lower(), description)
        temperature = current["temp_C"]
        return f"{city}当前天气：{description}，气温 {temperature} 摄氏度。"
    except requests.exceptions.RequestException as exc:
        return f"错误：查询天气时遇到网络问题 - {exc}"
    except (KeyError, IndexError, ValueError) as exc:
        return f"错误：解析天气数据失败，可能是城市名称无效 - {exc}"


def recommend_attraction(city: str, weather: str) -> str:
    """根据城市和天气推荐景点（多参数工具，用来演示参数解析）。"""
    query = f"'{city}' 在 '{weather}' 天气下最值得去的旅游景点推荐及理由"
    return search(query)


def build_default_registry() -> ToolRegistry:
    """注册本项目的全部内置工具。"""
    registry = ToolRegistry()

    registry.register(
        "Calculator",
        "一个数学计算器。当需要精确计算算术表达式时使用，例如 (123+456)*789/12。",
        calculator,
    )
    registry.register(
        "Search",
        "一个网页搜索引擎。当需要回答时事、事实，或模型知识库里没有的信息时使用。参数是搜索关键词。",
        search,
    )
    registry.register(
        "Weather",
        "查询指定城市的实时天气。参数是城市名，例如 city=\"成都\"。",
        query_weather,
    )
    registry.register(
        "Attraction",
        "根据城市和天气搜索推荐的旅游景点。参数为 city 和 weather，例如 city=\"成都\", weather=\"晴\"。",
        recommend_attraction,
    )
    return registry

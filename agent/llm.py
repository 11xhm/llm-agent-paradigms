"""统一的 LLM 客户端。

对应第四章 4.1.3 节：把所有和模型服务打交道的细节收在一个类里，
上层智能体只需要调用 think(messages) 拿到一段文本。
"""

from __future__ import annotations

import time
from typing import Any, Protocol, runtime_checkable

from openai import OpenAI

from agent.config import load_llm_config


@runtime_checkable
class LLMClient(Protocol):
    """智能体依赖的最小接口。

    只要一个对象实现了 think(messages, temperature=...)，它就能被当成 LLM 使用。
    这样写单元测试时可以塞一个假的 LLM 进去，不需要真实网络和密钥。
    """

    def think(self, messages: list[dict[str, str]], temperature: float = ...) -> str: ...


class HelloAgentsLLM:
    """兼容 OpenAI 接口的 LLM 客户端，默认使用流式响应。"""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int | None = None,
        *,
        verbose: bool = True,
        max_retries: int = 2,
    ) -> None:
        config = load_llm_config()
        self.model = model or config["model"]
        self.timeout = timeout or config["timeout"]
        self.verbose = verbose
        self.max_retries = max(1, max_retries)

        # OpenAI SDK 的兼容模式：只要服务实现了 /v1/chat/completions，就能用
        self._client = OpenAI(
            api_key=api_key or config["api_key"],
            base_url=base_url or config["base_url"],
            timeout=self.timeout,
        )

    def think(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        """调用大语言模型，返回完整文本（失败时返回空字符串）。"""
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                return self._request(messages, temperature)
            except Exception as exc:  # 网络抖动、限流、服务端 5xx 都归到这里
                last_error = exc
                if attempt < self.max_retries:
                    wait = attempt  # 简单退避：第 1 次失败等 1 秒
                    if self.verbose:
                        print(f"⚠️ 调用失败（{exc}），{wait} 秒后重试……")
                    time.sleep(wait)

        if self.verbose:
            print(f"❌ 调用 LLM API 失败：{last_error}")
        return ""

    def _request(self, messages: list[dict[str, str]], temperature: float) -> str:
        if self.verbose:
            print(f"🧠 正在调用 {self.model} 模型……")

        stream = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            stream=True,
        )

        chunks: list[str] = []
        for chunk in stream:
            if not chunk.choices:
                continue
            content = chunk.choices[0].delta.content or ""
            if not content:
                continue
            chunks.append(content)
            if self.verbose:
                print(content, end="", flush=True)

        if self.verbose:
            print(f"\n✅ 响应结束，共 {len(''.join(chunks))} 字符\n")

        return "".join(chunks)


def build_default_client(**overrides: Any) -> HelloAgentsLLM:
    """按 .env 的配置创建默认客户端。"""
    return HelloAgentsLLM(**overrides)

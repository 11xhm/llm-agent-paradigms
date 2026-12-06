"""配置加载。

对应第四章 4.1.2 节：把模型 ID、API 密钥、服务地址统一放到 .env 里，
代码不直接写死这些值，方便在不同模型服务之间切换。
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

# 读取项目根目录下的 .env（已存在的环境变量不会被覆盖）
load_dotenv()

DEFAULT_TIMEOUT = 60


def load_llm_config() -> dict[str, Any]:
    """从环境变量读取模型服务配置，缺项时直接报错。

    返回：
        {"model": str, "api_key": str, "base_url": str, "timeout": int}
    """
    model = os.getenv("LLM_MODEL_ID")
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")

    missing = [
        name
        for name, value in (
            ("LLM_MODEL_ID", model),
            ("LLM_API_KEY", api_key),
            ("LLM_BASE_URL", base_url),
        )
        if not value
    ]
    if missing:
        raise ValueError(
            "模型配置缺失：" + "、".join(missing) + "。请在项目根目录的 .env 文件中定义（可参考 .env.example）。"
        )

    timeout = int(os.getenv("LLM_TIMEOUT", str(DEFAULT_TIMEOUT)))
    return {"model": model, "api_key": api_key, "base_url": base_url, "timeout": timeout}


def get_env(name: str, default: str = "") -> str:
    """读取一个普通环境变量（例如 TAVILY_API_KEY）。"""
    return os.getenv(name, default) or default

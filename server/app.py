"""Web 对话界面后端：FastAPI + SSE。

前端每发一条消息，后端就在线程池里跑一次智能体，把运行过程中的每一个事件
（思考 / 行动 / 观察 / 计划 / 版本 / 评审 / 答案）通过 Server-Sent Events 实时推回去，
所以界面上能看到智能体"边想边做"，而不是等十几秒后突然蹦出一段答案。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent.events import Event
from agent.llm import HelloAgentsLLM
from agent.plan_solve import PlanAndSolveAgent
from agent.react import ReActAgent
from agent.reflection import ReflectionAgent
from agent.tools import build_default_registry

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
REFLECT_ROUNDS = 3

app = FastAPI(title="LLM 智能体对话界面", docs_url="/api/docs", openapi_url="/api/openapi.json")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    mode: Literal["react", "plan", "reflect"] = "react"
    max_steps: int = Field(default=5, ge=1, le=10)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "modes": ["react", "plan", "reflect"]}


@app.get("/api/tools")
async def tools() -> dict[str, Any]:
    """给前端侧栏列出已注册的工具。"""
    registry = build_default_registry()
    items = []
    for name in registry.names():
        tool = registry.get(name)
        if tool is None:
            continue
        items.append(
            {
                "name": name,
                "signature": tool.signature_text,
                "summary": tool.description.split("。")[0],
            }
        )
    return {"tools": items}


@app.post("/api/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    """跑一次智能体，边跑边把事件推给前端。"""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Event] = asyncio.Queue()

    def sink(event: Event) -> None:
        # sink 在工作线程里被调用，必须切回事件循环再入队
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def work() -> None:
        try:
            agent = build_agent(request.mode, sink, request.max_steps)
            agent.run(request.message)
        except ValueError as exc:  # 例如 .env 缺少模型配置
            sink(Event("error", {"text": str(exc)}))
        except Exception as exc:  # noqa: BLE001 - 任何异常都要让前端知道
            sink(Event("error", {"text": f"运行失败：{exc}"}))
        finally:
            sink(Event("done", {}))

    async def generate():
        loop.run_in_executor(None, work)
        while True:
            event = await queue.get()
            payload = {"type": event.type, **event.data}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            if event.type == "done":
                break

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def build_agent(mode: str, sink: Any, max_steps: int):
    """按模式创建智能体。每次请求都新建一个，保证会话之间互不污染。"""
    llm = HelloAgentsLLM(verbose=False)

    if mode == "react":
        return ReActAgent(
            llm_client=llm,
            tool_registry=build_default_registry(),
            max_steps=max_steps,
            verbose=False,
            sink=sink,
        )
    if mode == "plan":
        return PlanAndSolveAgent(llm_client=llm, verbose=False, sink=sink)
    return ReflectionAgent(
        llm_client=llm,
        max_iterations=REFLECT_ROUNDS,
        verbose=False,
        sink=sink,
    )

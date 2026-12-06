"""短期记忆模块。

对应第四章 4.4.2 节：Reflection 的迭代前提是"记得住"之前每一轮的执行结果
和收到的反馈，所以需要一个按顺序记录轨迹的 Memory。
"""

from __future__ import annotations

from typing import Any


class Memory:
    """存储智能体「执行 / 反思」轨迹的简单短期记忆。

    records 里每一项形如：
        {"type": "execution" | "reflection", "content": "..."}
    """

    EXECUTION = "execution"
    REFLECTION = "reflection"

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def add_record(self, record_type: str, content: str) -> None:
        """追加一条记录。"""
        self.records.append({"type": record_type, "content": content})

    def get_trajectory(self) -> str:
        """把整条记忆轨迹序列化成一段文本，直接拼进提示词。"""
        parts: list[str] = []
        for record in self.records:
            if record["type"] == self.EXECUTION:
                parts.append(f"--- 上一轮尝试（代码） ---\n{record['content']}")
            elif record["type"] == self.REFLECTION:
                parts.append(f"--- 评审员反馈 ---\n{record['content']}")
        return "\n\n".join(parts)

    def get_last_execution(self) -> str | None:
        """取最近一次执行结果（例如最新生成的代码）。"""
        for record in reversed(self.records):
            if record["type"] == self.EXECUTION:
                return record["content"]
        return None

    def get_last_reflection(self) -> str | None:
        """取最近一次反思反馈。"""
        for record in reversed(self.records):
            if record["type"] == self.REFLECTION:
                return record["content"]
        return None

    def count(self, record_type: str) -> int:
        """统计某一类记录的条数，便于判断迭代了几轮。"""
        return sum(1 for record in self.records if record["type"] == record_type)

    def clear(self) -> None:
        self.records.clear()

    def __len__(self) -> int:
        return len(self.records)

    def __repr__(self) -> str:
        return f"Memory(execution={self.count(self.EXECUTION)}, reflection={self.count(self.REFLECTION)})"

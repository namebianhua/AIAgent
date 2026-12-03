"""会话服务门面：HTTP/Web 只依赖这一层，不直接操作 SessionStore。

分层目的：
- session_store.py      纯 SQLite 存储
- session_runtime.py    上下文拼装 + 续跑语义
- session_service.py    面向 HTTP/UI 的稳定 API（脱敏视图、错误归一化）
- server.py             只负责把 Job 和 SessionService 接起来

这样以后换存储、换上下文策略、加多用户权限，只改 service/runtime，不动 HTTP 路由。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from session_runtime import SessionBusy, SessionRuntime


class SessionService:
    def __init__(
        self,
        workspace: str | Path,
        *,
        default_options: Any = None,
        executor: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self.runtime = SessionRuntime(
            workspace=workspace,
            default_options=default_options,
            executor=executor,
        )

    # ------------------------------------------------------------------
    # 会话
    # ------------------------------------------------------------------
    def create(self, title: str = "") -> str:
        return self.runtime.create(title or "")

    def list_sessions(self, limit: int = 30) -> List[Dict[str, Any]]:
        return self.runtime.list_sessions(limit=limit)

    def get(self, session_id: str) -> Optional[Dict[str, Any]]:
        return self.runtime.get(session_id)

    def delete(self, session_id: str) -> bool:
        return self.runtime.delete(session_id)

    def rename(self, session_id: str, title: str) -> bool:
        return self.runtime.rename(session_id, title)

    def recover_stale(self, session_id: Optional[str] = None) -> int:
        return self.runtime.recover_stale(session_id)

    # ------------------------------------------------------------------
    # 只读视图（给 Web 用，去掉 composed_goal / trace 等大字段）
    # ------------------------------------------------------------------
    @staticmethod
    def _public_turn(turn: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "turn_index": turn.get("turn_index"),
            "goal": turn.get("goal") or "",
            "task_id": turn.get("task_id") or "",
            "status": turn.get("status") or "",
            "stop_reason": turn.get("stop_reason") or "",
            "ok": turn.get("ok"),
            "answer": turn.get("answer") or "",
            "model": turn.get("model") or "",
            "steps": turn.get("steps") or 0,
            "artifacts": turn.get("artifacts") or [],
            "duration_ms": turn.get("duration_ms") or 0,
            "started_at": turn.get("started_at") or "",
            "finished_at": turn.get("finished_at") or "",
        }

    def show(self, session_id: str, message_limit: int = 20, turn_limit: int = 10) -> Dict[str, Any]:
        raw = self.runtime.show(session_id, message_limit=message_limit, turn_limit=turn_limit)
        return {
            "session": raw["session"],
            "messages": raw["messages"],
            "turns": [self._public_turn(t) for t in raw["turns"]],
        }

    def messages(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        if self.runtime.get(session_id) is None:
            raise KeyError(f"session 不存在：{session_id}")
        return self.runtime.store.messages(session_id, limit=limit)

    def last_turn(self, session_id: str) -> Optional[Dict[str, Any]]:
        turn = self.runtime.store.last_turn(session_id)
        return self._public_turn(turn) if turn else None

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------
    def run_turn(
        self,
        session_id: str,
        user_text: str,
        *,
        options: Any,
        mode: str = "auto",
        emit: Optional[Callable[[Dict[str, Any]], None]] = None,
        control: Any = None,
        gate: Any = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """执行一轮并归一化错误，保证 TaskManager 永远能拿到 dict。"""
        try:
            return self.runtime.send(
                session_id,
                user_text,
                options=options,
                mode=mode,
                emit=emit,
                control=control,
                gate=gate,
                should_stop=should_stop,
            )
        except SessionBusy as exc:
            return {
                "ok": False,
                "stop_reason": "session_busy",
                "answer": str(exc),
                "session_id": session_id,
                "session_turn": 0,
            }
        except KeyError as exc:
            return {
                "ok": False,
                "stop_reason": "session_missing",
                "answer": str(exc),
                "session_id": session_id,
                "session_turn": 0,
            }

    def fail_active_turn(self, session_id: str, error: str) -> bool:
        """工作线程兜底：异常退出时，把仍在 running/waiting 的轮次落为失败。

        返回是否真的改了一轮；调用方不需要依赖返回值。
        """
        turn = self.runtime.store.last_turn(session_id)
        if not turn:
            return False
        if str(turn.get("status")) not in ("running", "waiting_confirm", "waiting_action"):
            return False
        self.runtime.store.fail_turn(
            session_id,
            int(turn["turn_index"]),
            error,
            stop_reason="worker_error",
        )
        return True

    # ------------------------------------------------------------------
    # 导出/统计
    # ------------------------------------------------------------------
    def export(self, session_id: str) -> Dict[str, Any]:
        return self.runtime.export(session_id)

    def stats(self) -> Dict[str, Any]:
        return self.runtime.store.stats()

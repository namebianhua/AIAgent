"""会话持久化存储（独立模块，不修改现有 runner/agent/server）。

设计目标：
1. 一个工作区一个 SQLite 文件：`<workspace>/.agent/sessions.db`；
2. 会话 = 多轮 turn，每轮保存输入、拼装后的上下文、工具轨迹、结果；
3. 进程重启后能列出会话、读取历史、继续未完成任务；
4. 不依赖 chromadb / 模型 / Web 框架，纯标准库，便于先验证再接 UI。

表结构：
  sessions  会话级元信息（标题、工作区、最近一轮状态、摘要）
  turns     每轮任务（输入、composed_goal、task_id、状态、trace、结果）
  messages  面向上下文的消息（user / assistant），用于拼装下一轮
"""
from __future__ import annotations

import json
import secrets
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id              TEXT PRIMARY KEY,
    title           TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    workspace       TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'active',
    last_task_id    TEXT NOT NULL DEFAULT '',
    last_stop_reason TEXT NOT NULL DEFAULT '',
    last_ok         INTEGER,
    turn_count      INTEGER NOT NULL DEFAULT 0,
    summary         TEXT NOT NULL DEFAULT '',
    metadata        TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS turns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    turn_index      INTEGER NOT NULL,
    goal            TEXT NOT NULL,
    composed_goal   TEXT NOT NULL DEFAULT '',
    task_id         TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'running',
    stop_reason     TEXT NOT NULL DEFAULT '',
    ok              INTEGER,
    answer          TEXT NOT NULL DEFAULT '',
    model           TEXT NOT NULL DEFAULT '',
    steps           INTEGER NOT NULL DEFAULT 0,
    plan            TEXT NOT NULL DEFAULT '[]',
    artifacts       TEXT NOT NULL DEFAULT '[]',
    trace           TEXT NOT NULL DEFAULT '[]',
    duration_ms     INTEGER NOT NULL DEFAULT 0,
    pending         TEXT NOT NULL DEFAULT '{}',
    started_at      TEXT NOT NULL,
    finished_at     TEXT NOT NULL DEFAULT '',
    metadata        TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE,
    UNIQUE(session_id, turn_index)
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    turn_index      INTEGER NOT NULL,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    task_id         TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL,
    meta            TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE,
    UNIQUE(session_id, turn_index, role)
);

CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at);
CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""

# 工具参数里这些键只存“已省略”，避免会话库变成敏感数据仓库
_SENSITIVE_KEYS = {
    "content", "code", "text", "body", "cmd", "script", "query",
    "password", "token", "secret", "cookie", "authorization",
}
_MAX_TRACE_ITEMS = 60
_MAX_TRACE_ARGS = 120


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def new_session_id() -> str:
    return "s-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


def _truncate(value: Any, limit: int, marker: str = "…<已截断>") -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n{marker}（原长 {len(text)}）"


def _loads(value: Any, default: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value or "")
    except Exception:
        return default


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _safe_args(args: Any) -> Dict[str, Any]:
    if not isinstance(args, dict):
        return {}
    out: Dict[str, Any] = {}
    for key, value in args.items():
        if key.lower() in _SENSITIVE_KEYS:
            out[key] = f"<{len(value)} 字符已省略>" if isinstance(value, str) else "<已省略>"
        elif isinstance(value, str):
            out[key] = _truncate(value, _MAX_TRACE_ARGS, "…")
        elif isinstance(value, (int, float, bool)) or value is None:
            out[key] = value
        else:
            out[key] = _truncate(value, _MAX_TRACE_ARGS, "…")
    return out


def _safe_trace(trace: Any) -> List[Dict[str, Any]]:
    """只保留复盘点，不把完整文件内容/命令原文写进会话库。"""
    if not isinstance(trace, list):
        return []
    out: List[Dict[str, Any]] = []
    for item in trace[:_MAX_TRACE_ITEMS]:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "step": item.get("step"),
                "tool": item.get("tool"),
                "args": _safe_args(item.get("args")),
                "ok": bool(item.get("ok")),
                "elapsed_ms": item.get("elapsed_ms"),
                "error": _truncate(item.get("error"), 180, "…") if item.get("error") else None,
                "output": _truncate(item.get("output"), 300, "…") if item.get("output") else "",
                "attempt": item.get("attempt"),
                "skipped": item.get("skipped"),
            }
        )
    return out


class SessionStore:
    """SQLite 会话库；每次操作新开连接，适合 CLI/HTTP/定时任务多线程读。"""

    def __init__(self, db_path: str | Path | None = None, max_content_chars: int = 20000) -> None:
        if db_path is None:
            db_path = Path(".agent") / "sessions.db"
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_content_chars = max(1000, int(max_content_chars))
        self._lock = threading.RLock()
        self._init_db()

    # ------------------------------------------------------------------
    # 基础
    # ------------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._conn() as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(SCHEMA)

    @staticmethod
    def _session(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        data["metadata"] = _loads(data.get("metadata"), {})
        data["last_ok"] = None if data.get("last_ok") is None else bool(data["last_ok"])
        return data

    @staticmethod
    def _turn(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        for key, default in (("plan", []), ("artifacts", []), ("trace", []), ("pending", {}), ("metadata", {})):
            data[key] = _loads(data.get(key), default)
        data["ok"] = None if data.get("ok") is None else bool(data["ok"])
        return data

    # ------------------------------------------------------------------
    # 会话
    # ------------------------------------------------------------------
    def create(
        self,
        title: str = "",
        workspace: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> str:
        workspace_path = str(Path(workspace or ".").expanduser().resolve())
        ts = _now()
        with self._lock:
            with self._conn() as conn:
                sid = session_id or new_session_id()
                while True:
                    try:
                        conn.execute(
                            "INSERT INTO sessions (id, title, created_at, updated_at, workspace, metadata) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (sid, _truncate(title or "未命名会话", 80, "…"), ts, ts, workspace_path,
                             _dumps(metadata or {})),
                        )
                        break
                    except sqlite3.IntegrityError:
                        if session_id:
                            raise
                        sid = new_session_id()
                return sid

    def get(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._session(row) if row else None

    def list_sessions(self, limit: int = 50, include_archived: bool = False) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM sessions"
        if not include_archived:
            sql += " WHERE status = 'active'"
        sql += " ORDER BY updated_at DESC, id DESC LIMIT ?"
        with self._conn() as conn:
            rows = conn.execute(sql, (max(1, int(limit)),)).fetchall()
        return [self._session(r) for r in rows]

    def rename(self, session_id: str, title: str) -> bool:
        with self._lock, self._conn() as conn:
            cur = conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (_truncate(title or "未命名会话", 80, "…"), _now(), session_id),
            )
            return cur.rowcount > 0

    def archive(self, session_id: str) -> bool:
        with self._lock, self._conn() as conn:
            cur = conn.execute(
                "UPDATE sessions SET status = 'archived', updated_at = ? WHERE id = ?",
                (_now(), session_id),
            )
            return cur.rowcount > 0

    def delete(self, session_id: str) -> bool:
        with self._lock, self._conn() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # 轮次
    # ------------------------------------------------------------------
    def begin_turn(self, session_id: str, goal: str) -> int:
        """登记一轮开始，返回 turn_index（从 1 开始）。"""
        goal = _truncate(goal, self.max_content_chars, "…")
        ts = _now()
        with self._lock, self._conn() as conn:
            session = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if session is None:
                raise KeyError(f"session 不存在：{session_id}")
            row = conn.execute(
                "SELECT COALESCE(MAX(turn_index), 0) AS n FROM turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            turn = int(row["n"]) + 1
            conn.execute(
                "INSERT INTO turns (session_id, turn_index, goal, status, started_at) "
                "VALUES (?, ?, ?, 'running', ?)",
                (session_id, turn, goal, ts),
            )
            conn.execute(
                "INSERT OR IGNORE INTO messages (session_id, turn_index, role, content, created_at) "
                "VALUES (?, ?, 'user', ?, ?)",
                (session_id, turn, goal, ts),
            )
            title = session["title"] if session["title"] not in ("", "未命名会话") else goal[:80]
            conn.execute(
                "UPDATE sessions SET title = ?, turn_count = ?, updated_at = ? WHERE id = ?",
                (_truncate(title, 80, "…"), turn, ts, session_id),
            )
            return turn

    def attach_task(self, session_id: str, turn_index: int, task_id: str) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "UPDATE turns SET task_id = ? WHERE session_id = ? AND turn_index = ?",
                (str(task_id or ""), session_id, int(turn_index)),
            )

    def append_turn_trace(self, session_id: str, turn_index: int, item: Dict[str, Any]) -> None:
        """把一次 tool_end 追加到该轮 partial trace；崩溃后能看到做到哪一步。"""
        if not isinstance(item, dict):
            return
        safe = _safe_trace([item])
        if not safe:
            return
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT trace FROM turns WHERE session_id = ? AND turn_index = ?",
                (session_id, int(turn_index)),
            ).fetchone()
            if row is None:
                return
            trace = _loads(row["trace"], [])
            trace = (trace + safe)[-_MAX_TRACE_ITEMS:]
            conn.execute(
                "UPDATE turns SET trace = ? WHERE session_id = ? AND turn_index = ?",
                (_dumps(trace), session_id, int(turn_index)),
            )

    def set_turn_state(
        self,
        session_id: str,
        turn_index: int,
        status: str,
        pending: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "UPDATE turns SET status = ?, pending = ? WHERE session_id = ? AND turn_index = ?",
                (str(status), _dumps(pending or {}), session_id, int(turn_index)),
            )

    def finish_turn(
        self,
        session_id: str,
        turn_index: int,
        result: Dict[str, Any],
        *,
        answer: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """把执行结果写入 turns + messages + sessions；可重复调用（幂等）。"""
        result = result or {}
        stop_reason = str(result.get("stop_reason") or "")
        ok = bool(result.get("ok", stop_reason == "finished"))
        status = "cancelled" if stop_reason == "cancelled" else ("done" if ok else "failed")
        answer = _truncate(answer or result.get("answer") or result.get("error") or "",
                           self.max_content_chars, "…")
        task_id = str(result.get("task_id") or "")
        ts = _now()
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? AND turn_index = ?",
                (session_id, int(turn_index)),
            ).fetchone()
            if row is None:
                raise KeyError(f"turn 不存在：{session_id}#{turn_index}")
            if row["status"] in ("done", "failed", "cancelled") and row["answer"]:
                # 已经落过库，直接返回，避免重复 assistant 消息
                return self._turn(row)
            conn.execute(
                "UPDATE turns SET status = ?, stop_reason = ?, ok = ?, answer = ?, task_id = ?, "
                "model = ?, steps = ?, plan = ?, artifacts = ?, trace = ?, duration_ms = ?, "
                "finished_at = ?, metadata = ? WHERE session_id = ? AND turn_index = ?",
                (
                    status,
                    stop_reason,
                    1 if ok else 0,
                    answer,
                    task_id,
                    str(result.get("model") or ""),
                    int(result.get("steps") or 0),
                    _dumps(result.get("plan") or []),
                    _dumps(result.get("artifacts") or []),
                    _dumps(_safe_trace(result.get("trace") or [])),
                    int(result.get("duration_ms") or 0),
                    ts,
                    _dumps(metadata or {}),
                    session_id,
                    int(turn_index),
                ),
            )
            conn.execute(
                "INSERT OR IGNORE INTO messages (session_id, turn_index, role, content, task_id, created_at) "
                "VALUES (?, ?, 'assistant', ?, ?, ?)",
                (session_id, int(turn_index), answer, task_id, ts),
            )
            conn.execute(
                "UPDATE sessions SET last_task_id = ?, last_stop_reason = ?, last_ok = ?, "
                "turn_count = MAX(turn_count, ?), updated_at = ? WHERE id = ?",
                (task_id, stop_reason, 1 if ok else 0, int(turn_index), ts, session_id),
            )
            updated = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? AND turn_index = ?",
                (session_id, int(turn_index)),
            ).fetchone()
            return self._turn(updated)

    def fail_turn(
        self,
        session_id: str,
        turn_index: int,
        error: str,
        *,
        stop_reason: str = "session_error",
    ) -> Dict[str, Any]:
        return self.finish_turn(
            session_id,
            turn_index,
            {
                "ok": False,
                "stop_reason": stop_reason,
                "answer": error,
            },
            answer=error,
        )

    def recover_stale(self, session_id: Optional[str] = None) -> int:
        """把上次进程崩溃遗留的 running/waiting 轮次标记为 interrupted。"""
        ts = _now()
        sql = (
            "UPDATE turns SET status = 'interrupted', stop_reason = 'interrupted', ok = 0, "
            "finished_at = ? WHERE status IN ('running', 'waiting_confirm', 'waiting_action')"
        )
        args: List[Any] = [ts]
        if session_id:
            sql += " AND session_id = ?"
            args.append(session_id)
        with self._lock, self._conn() as conn:
            cur = conn.execute(sql, args)
            return int(cur.rowcount or 0)

    def messages(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC LIMIT ?",
                (session_id, max(1, int(limit))),
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["meta"] = _loads(item.get("meta"), {})
            out.append(item)
        return out

    def recent_messages(self, session_id: str, limit: int = 8) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, max(1, int(limit))),
            ).fetchall()
        out = []
        for row in reversed(rows):
            item = dict(row)
            item["meta"] = _loads(item.get("meta"), {})
            out.append(item)
        return out

    def turns(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY turn_index DESC LIMIT ?",
                (session_id, max(1, int(limit))),
            ).fetchall()
        return [self._turn(r) for r in rows]

    def last_turn(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY turn_index DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        return self._turn(row) if row else None

    def update_summary(self, session_id: str, summary: str) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "UPDATE sessions SET summary = ?, updated_at = ? WHERE id = ?",
                (_truncate(summary, 4000, "…"), _now(), session_id),
            )

    # ------------------------------------------------------------------
    # 导出/统计
    # ------------------------------------------------------------------
    def export(self, session_id: str) -> Dict[str, Any]:
        session = self.get(session_id)
        if session is None:
            raise KeyError(f"session 不存在：{session_id}")
        return {
            "session": session,
            "messages": self.messages(session_id, limit=10000),
            "turns": list(reversed(self.turns(session_id, limit=10000))),
        }

    def stats(self) -> Dict[str, Any]:
        with self._conn() as conn:
            sessions = conn.execute("SELECT COUNT(*) AS n FROM sessions").fetchone()["n"]
            turns = conn.execute("SELECT COUNT(*) AS n FROM turns").fetchone()["n"]
            messages = conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"]
            active = conn.execute(
                "SELECT COUNT(*) AS n FROM sessions WHERE status = 'active'"
            ).fetchone()["n"]
        return {
            "db_path": str(self.db_path),
            "sessions": int(sessions),
            "active_sessions": int(active),
            "turns": int(turns),
            "messages": int(messages),
        }

"""会话持久化自检：不调用真实模型，验证存储、上下文拼装、续跑语义。

运行：
  .venv/Scripts/python.exe session_selfcheck.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List

from session_runtime import SessionRuntime, SessionConfig
from session_store import SessionStore


class FakeExecutor:
    def __init__(self) -> None:
        self.calls: List[str] = []

    def __call__(self, goal: str, options: Any, emit=None, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(goal)
        n = len(self.calls)
        task_id = f"fake-task-{n:03d}"
        if emit:
            emit({"event": "task_start", "task_id": task_id})
            emit(
                {
                    "event": "tool_end",
                    "step": 1,
                    "tool": "rag_search",
                    "args": {"query": "E4201", "content": "不要落库的完整正文"},
                    "ok": True,
                    "elapsed_ms": 12,
                    "output": "检索到错误码表",
                }
            )
            emit({"event": "task_end", "task_id": task_id})
        return {
            "ok": True,
            "stop_reason": "finished",
            "answer": f"这是第 {n} 轮回答",
            "task_id": task_id,
            "model": "fake",
            "steps": 1,
            "trace": [
                {"step": 1, "tool": "rag_search", "ok": True, "args": {"query": "E4201"}}
            ],
            "artifacts": [],
            "duration_ms": 1,
        }


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="freeagent-session-"))
    db = root / ".agent" / "sessions.db"
    print(f"[tmp] {root}")

    # 1) 纯存储
    store = SessionStore(db)
    sid0 = store.create("存储测试", workspace=str(root))
    turn = store.begin_turn(sid0, "第一问")
    store.finish_turn(sid0, turn, {"ok": True, "stop_reason": "finished", "answer": "第一答"})
    assert store.get(sid0)["turn_count"] == 1
    assert len(store.messages(sid0)) == 2
    assert store.last_turn(sid0)["status"] == "done"
    print("[ok] store create/begin/finish/messages")

    # 2) 两轮上下文
    fake = FakeExecutor()
    rt = SessionRuntime(root, store=SessionStore(db), executor=fake, config=SessionConfig())
    sid = rt.create("多轮测试")
    r1 = rt.send(sid, "第一问：E4201 是什么？")
    assert r1["session_id"] == sid and r1["session_turn"] == 1
    assert r1["task_id"] == "fake-task-001"
    r2 = rt.send(sid, "第二问：那 E4301 呢？")
    assert r2["session_turn"] == 2
    assert "这是第 1 轮回答" in fake.calls[1], fake.calls[1]
    assert "第一问" in fake.calls[1]
    assert "【当前请求】" in fake.calls[1]
    assert "第二问" in fake.calls[1]
    msgs = rt.store.messages(sid)
    assert len(msgs) == 4, msgs
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    print("[ok] two-turn context composition + messages")

    # 3) 续跑：模拟停在等待确认，进程重启后 force 恢复
    sid2 = rt.create("续跑测试")
    t2 = rt.store.begin_turn(sid2, "执行一个需要确认的操作")
    rt.store.set_turn_state(sid2, t2, "waiting_confirm", {"tool": "write_file", "reason": "写文件"})
    resumed = rt.resume(sid2, force=True)
    assert resumed["resumed"] is True
    assert resumed["session_turn"] == 2
    assert "确认状态已经丢失" in fake.calls[-1] or "中断" in fake.calls[-1], fake.calls[-1]
    assert rt.store.last_turn(sid2)["status"] == "done"
    print("[ok] resume after interrupted/waiting turn")

    # 4) 已完成会话 resume 不重跑
    done = rt.resume(sid)
    assert done["resumed"] is False and done["stop_reason"] == "already_finished"
    print("[ok] resume on finished session does not rerun")

    # 5) 导出与脱敏
    data = rt.export(sid)
    assert data["session"]["id"] == sid
    assert len(data["turns"]) == 2
    dumped = str(data)
    assert "不要落库的完整正文" not in dumped, "敏感参数没有被脱敏"
    print("[ok] export + sensitive args redacted")

    # 6) 崩溃遗留恢复
    sid3 = rt.create("崩溃恢复")
    rt.store.begin_turn(sid3, "跑到一半崩溃")
    n = rt.recover_stale(sid3)
    assert n == 1
    assert rt.store.last_turn(sid3)["status"] == "interrupted"
    print("[ok] recover_stale")

    print(f"[stats] {rt.store.stats()}")
    print("[all ok] session persistence selfcheck passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

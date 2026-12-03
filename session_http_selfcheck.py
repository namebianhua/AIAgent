"""HTTP 会话接口自检：不调用真实模型，用假执行器验证 server 集成。

跑法：
  .venv/Scripts/python.exe session_http_selfcheck.py

覆盖：
  1. POST/GET /api/sessions
  2. POST /api/run 带 session_id
  3. GET /api/session、/api/session/messages
  4. 第二轮上下文包含第一轮回答
  5. /api/session/resume 对已完成任务不重跑
  6. 失败任务可续跑
"""
from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from runner import RunOptions
from server import TaskManager, make_handler

CALLS: List[str] = []
FAIL_ARMED = {"value": True}


def fake_execute(goal: str, opts: Any, emit=None, **kwargs: Any) -> Dict[str, Any]:
    CALLS.append(goal)
    n = len(CALLS)
    if emit:
        emit({"event": "tool_end", "step": 1, "tool": "fake", "args": {"query": "x"}, "ok": True, "output": "ok"})
    failed = False
    if FAIL_ARMED["value"] and "FAIL 任务" in goal:
        FAIL_ARMED["value"] = False
        failed = True
    return {
        "ok": not failed,
        "stop_reason": "max_steps" if failed else "finished",
        "answer": f"answer-{n}" if not failed else "fake failure",
        "task_id": f"fake-{n}",
        "model": "fake",
        "steps": 1,
        "trace": [],
        "artifacts": [],
        "duration_ms": 1,
    }


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Client:
    def __init__(self, base: str) -> None:
        self.base = base

    def req(self, path: str, method: str = "GET", body=None, timeout: float = 30):
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else None

    def get(self, path: str):
        return self.req(path)

    def post(self, path: str, body=None):
        return self.req(path, "POST", body or {})


def wait_job(client: Client, task_id: str, timeout: float = 5.0) -> Dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        view = client.get(f"/api/task?id={task_id}")
        if view.get("status") in ("done", "failed", "cancelled"):
            return view
        time.sleep(0.05)
    raise AssertionError(f"job timeout: {task_id}")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="freeagent-session-http-"))
    opts = RunOptions(workspace=str(root), use_rag=False, use_memory=False, use_critic=False, use_tools=False)
    manager = TaskManager(opts, executor=fake_execute)
    port = free_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(manager))
    thread = threading.Thread(target=httpd.serve_forever, name="session-http-test", daemon=True)
    thread.start()
    client = Client(f"http://127.0.0.1:{port}")
    print(f"[http] {client.base}")

    try:
        # 1. 创建 + 列表
        created = client.post("/api/sessions", {"title": "HTTP 会话测试"})
        sid = created["session_id"]
        assert client.get("/api/sessions")["sessions"][0]["id"] == sid
        print("[ok] create/list sessions")

        # 2. 第一轮
        run1 = client.post("/api/run", {"goal": "第一问", "session_id": sid})
        view1 = wait_job(client, run1["task_id"])
        assert view1["session_id"] == sid, view1
        assert view1["session_turn"] == 1, view1
        assert view1["ok"], view1
        detail = client.get(f"/api/session?id={sid}&messages=20&turns=10")
        assert len(detail["messages"]) == 2, detail["messages"]
        print("[ok] session run #1")

        # 3. 第二轮上下文
        run2 = client.post("/api/run", {"goal": "第二问", "session_id": sid})
        wait_job(client, run2["task_id"])
        assert "answer-1" in CALLS[1], CALLS[1]
        assert "第二问" in CALLS[1]
        detail = client.get(f"/api/session?id={sid}&messages=20&turns=10")
        assert len(detail["messages"]) == 4, detail["messages"]
        assert len(detail["turns"]) == 2
        print("[ok] session run #2 + context")

        # 4. 已完成 resume 不重跑
        res = client.post("/api/session/resume", {"session_id": sid})
        assert res["resumed"] is False and res["stop_reason"] == "already_finished", res
        print("[ok] resume finished -> no rerun")

        # 5. 失败任务可续跑
        sid2 = client.post("/api/sessions", {"title": "失败续跑"})["session_id"]
        run3 = client.post("/api/run", {"goal": "FAIL 任务", "session_id": sid2})
        view3 = wait_job(client, run3["task_id"])
        assert not view3["ok"] and view3["stop_reason"] == "max_steps", view3
        res2 = client.post("/api/session/resume", {"session_id": sid2})
        assert res2["resumed"] is True, res2
        wait_job(client, res2["task_id"])
        detail2 = client.get(f"/api/session?id={sid2}&messages=20&turns=10")
        assert len(detail2["turns"]) == 2, detail2
        assert detail2["turns"][0]["status"] == "done", detail2["turns"][0]
        print("[ok] failed turn resume")

        # 6. messages 接口
        msgs = client.get(f"/api/session/messages?id={sid}")
        assert len(msgs["messages"]) == 4
        print("[ok] session messages endpoint")

        print("[all ok] session HTTP integration selfcheck passed")
        return 0
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    raise SystemExit(main())

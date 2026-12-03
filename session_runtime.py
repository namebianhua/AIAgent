"""会话运行时：把现有 runner.execute() 包装成“可持久化的多轮会话”。

当前集成状态：
- server.py 通过 SessionService 调用本模块；Web/CLI 走同一条执行链；
- 原 `Agent.run_task()` 只接收一个 goal，没有 history 参数；
- 本模块把“会话摘要 + 最近对话 + 上一轮任务轨迹 + 当前请求”拼成一个 goal 字符串；
- 因此模型看到的是“文本形式的上下文”，不是原生 messages 历史；
- 如果以后要原生多轮，需要给 Agent 增加 history/initial_messages 参数（见设计文档的后续演进）。

依赖边界：本模块不依赖 Web/HTTP，也不直接改 `agent.py` / `runner.py`。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from session_store import SessionStore, _truncate, _loads


class SessionError(RuntimeError):
    pass


class SessionBusy(SessionError):
    """同一会话上一轮还在跑，拒绝并发写。"""


@dataclass
class SessionConfig:
    db_path: str = ""
    max_recent_messages: int = 8
    max_message_chars: int = 3000
    max_context_chars: int = 12000
    summary_chars: int = 2500
    title_chars: int = 80
    continue_phrases: tuple[str, ...] = (
        "继续", "继续吧", "接着", "接着做", "接着来", "往下", "往下做",
        "重试", "再来一次", "继续上次", "继续上一次", "接着上次",
        "resume", "continue",
    )


@dataclass
class PreparedTurn:
    session: Dict[str, Any]
    turn_index: int
    goal: str
    composed_goal: str
    options: Any
    mode: str
    last_turn: Optional[Dict[str, Any]] = None
    context_chars: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


def _default_executor(goal: str, options: Any, **kwargs: Any) -> Dict[str, Any]:
    # 延迟导入，避免 session_store/session_cli 在没装模型依赖时也无法导入
    from runner import execute

    return execute(goal, options, **kwargs)


class SessionRuntime:
    """会话门面：create/list/show/send/resume/export。

    典型用法：
        rt = SessionRuntime(workspace="F:/agentBuild/freeAgent")
        sid = rt.create("排查 E4201")
        rt.send(sid, "E4201 是什么错误？")
        rt.send(sid, "那 E4301 呢？")
    """

    def __init__(
        self,
        workspace: str | Path = ".",
        *,
        store: Optional[SessionStore] = None,
        executor: Optional[Callable[..., Dict[str, Any]]] = None,
        default_options: Any = None,
        config: Optional[SessionConfig] = None,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.config = config or SessionConfig()
        db_path = self.config.db_path or str(self.workspace / ".agent" / "sessions.db")
        self.store = store or SessionStore(db_path)
        self.executor = executor or _default_executor
        self.default_options = default_options
        self._locks: Dict[str, threading.RLock] = {}
        self._locks_guard = threading.Lock()

    # ------------------------------------------------------------------
    # 会话级
    # ------------------------------------------------------------------
    def create(
        self,
        title: str = "",
        *,
        metadata: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> str:
        return self.store.create(
            title=title,
            workspace=str(self.workspace),
            metadata=metadata,
            session_id=session_id,
        )

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self.store.list_sessions(limit=limit)

    def get(self, session_id: str) -> Optional[Dict[str, Any]]:
        return self.store.get(session_id)

    def show(self, session_id: str, message_limit: int = 20, turn_limit: int = 10) -> Dict[str, Any]:
        session = self.store.get(session_id)
        if session is None:
            raise KeyError(f"session 不存在：{session_id}")
        return {
            "session": session,
            "messages": self.store.recent_messages(session_id, limit=message_limit),
            "turns": self.store.turns(session_id, limit=turn_limit),
        }

    def rename(self, session_id: str, title: str) -> bool:
        return self.store.rename(session_id, title)

    def archive(self, session_id: str) -> bool:
        return self.store.archive(session_id)

    def delete(self, session_id: str) -> bool:
        return self.store.delete(session_id)

    def export(self, session_id: str) -> Dict[str, Any]:
        return self.store.export(session_id)

    def recover_stale(self, session_id: Optional[str] = None) -> int:
        """进程重启后，把遗留 running/waiting 轮次标记为 interrupted。"""
        return self.store.recover_stale(session_id)

    # ------------------------------------------------------------------
    # 单轮
    # ------------------------------------------------------------------
    def send(
        self,
        session_id: str,
        user_text: str,
        *,
        options: Any = None,
        mode: str = "auto",
        emit: Optional[Callable[[Dict[str, Any]], None]] = None,
        control: Any = None,
        gate: Any = None,
        should_stop: Optional[Callable[[], bool]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """执行一轮，并把用户/助手消息、任务结果落库。

        mode:
          auto     上一轮未完成且输入像“继续”时自动续跑，否则新任务
          new      明确新任务（仍会带上会话上下文）
          continue 明确续跑上一轮未完成任务
        """
        text = str(user_text or "").strip()
        if not text:
            raise ValueError("user_text 不能为空")

        lock = self._lock_for(session_id)
        with lock:
            session = self.store.get(session_id)
            if session is None:
                raise KeyError(f"session 不存在：{session_id}")
            if force:
                self.store.recover_stale(session_id)

            last = self.store.last_turn(session_id)
            if last and str(last.get("status")) in ("running", "waiting_confirm", "waiting_action"):
                raise SessionBusy(
                    f"会话 {session_id} 上一轮仍在 {last.get('status')}；"
                    "如果是进程崩溃遗留，请先调用 recover_stale() 或使用 --force。"
                )

            resolved_mode = self._resolve_mode(mode, text, last)
            if resolved_mode == "continue" and last is None:
                resolved_mode = "new"
            history = self.store.recent_messages(session_id, limit=self.config.max_recent_messages)
            turn_index = self.store.begin_turn(session_id, text)

            context = self._build_context(session, history, last, resolved_mode)
            composed = self._compose_goal(context, text, resolved_mode, last)
            opts = self._make_options(options)

            task_id_box = {"value": ""}

            def _emit(ev: Dict[str, Any]) -> None:
                try:
                    self._on_event(session_id, turn_index, ev, task_id_box)
                except Exception:
                    # 事件落库失败不能阻断主任务
                    pass
                if emit is not None:
                    emit(ev)

            error: Optional[str] = None
            try:
                result = self.executor(
                    composed,
                    opts,
                    emit=_emit,
                    control=control,
                    gate=gate,
                    should_stop=should_stop,
                )
            except Exception as exc:  # 保留调用栈给上层日志，但会话库必须留失败记录
                error = f"{type(exc).__name__}: {exc}"
                result = {
                    "ok": False,
                    "stop_reason": "session_error",
                    "answer": error,
                    "error": error,
                    "task_id": task_id_box["value"],
                    "model": "",
                    "steps": 0,
                    "trace": [],
                }

            result = dict(result or {})
            if error and not result.get("error"):
                result["error"] = error
            answer = str(result.get("answer") or result.get("error") or "")
            turn = self.store.finish_turn(
                session_id,
                turn_index,
                result,
                answer=answer,
                metadata=metadata,
            )
            self._refresh_summary(session_id)

            result["session_id"] = session_id
            result["session_turn"] = turn_index
            result["composed_goal"] = composed
            result["session_status"] = turn.get("status")
            return result

    def resume(
        self,
        session_id: str,
        instruction: str = "",
        *,
        options: Any = None,
        emit: Optional[Callable[[Dict[str, Any]], None]] = None,
        control: Any = None,
        gate: Any = None,
        should_stop: Optional[Callable[[], bool]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """接续上一轮未完成任务。

        - 上一轮已完成：不自动重跑，返回 resumed=False + 上次回答；
        - 上一轮失败/中断/取消/达到步数上限：拼装“续跑提示”再执行；
        - 上一轮仍标记 running/waiting：默认拒绝，force=True 先标记 interrupted。
        """
        with self._lock_for(session_id):
            if force:
                self.store.recover_stale(session_id)
            last = self.store.last_turn(session_id)
            if last is None:
                raise SessionError("该会话还没有任何任务，无法 resume；请用 send 发起第一轮。")
            status = str(last.get("status") or "")
            if status in ("running", "waiting_confirm", "waiting_action"):
                return {
                    "ok": False,
                    "stop_reason": "session_busy",
                    "answer": (
                        f"上一轮状态为 {status}，可能仍在运行，或进程崩溃后未恢复。"
                        "确认没有进程在跑后，使用 force=True 先标记为 interrupted 再续跑。"
                    ),
                    "session_id": session_id,
                    "session_turn": last.get("turn_index"),
                    "resumed": False,
                }
            if status == "done" and last.get("ok"):
                return {
                    "ok": True,
                    "stop_reason": "already_finished",
                    "answer": str(last.get("answer") or ""),
                    "session_id": session_id,
                    "session_turn": last.get("turn_index"),
                    "resumed": False,
                }

            if not instruction:
                if status == "interrupted":
                    instruction = (
                        "继续上一次未完成的任务。上次进程在任务中途中断，"
                        "请根据上一轮工具轨迹重新判断当前进度，不要重复已经成功的步骤。"
                    )
                elif status == "waiting_confirm":
                    instruction = (
                        "继续上一次任务。上次停在等待人工确认，确认状态已丢失；"
                        "请重新评估是否需要该操作，必要时重新发起工具调用。"
                    )
                else:
                    instruction = "继续上一次未完成的任务，先根据上一轮轨迹判断进度，避免重复已完成步骤。"

            result = self.send(
                session_id,
                instruction,
                options=options,
                mode="continue",
                emit=emit,
                control=control,
                gate=gate,
                should_stop=should_stop,
                metadata=metadata,
                force=False,
            )
            result["resumed"] = True
            return result

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _lock_for(self, session_id: str) -> threading.RLock:
        with self._locks_guard:
            lock = self._locks.get(session_id)
            if lock is None:
                lock = threading.RLock()
                self._locks[session_id] = lock
            return lock

    def _resolve_mode(self, mode: str, user_text: str, last: Optional[Dict[str, Any]]) -> str:
        mode = (mode or "auto").lower()
        if mode not in ("auto", "new", "continue"):
            raise ValueError("mode 只能是 auto/new/continue")
        if mode != "auto":
            return mode
        if last and not last.get("ok") and self._looks_like_continue(user_text):
            return "continue"
        if last and str(last.get("status")) == "interrupted" and self._looks_like_continue(user_text):
            return "continue"
        return "new"

    def _looks_like_continue(self, text: str) -> bool:
        clean = text.strip().lower().replace(" ", "")
        if not clean:
            return False
        for phrase in self.config.continue_phrases:
            p = phrase.lower().replace(" ", "")
            if clean == p or clean.startswith(p + "，") or clean.startswith(p + ","):
                return True
        return False

    def _build_context(
        self,
        session: Dict[str, Any],
        history: List[Dict[str, Any]],
        last: Optional[Dict[str, Any]],
        mode: str,
    ) -> str:
        budget = max(2000, int(self.config.max_context_chars))
        parts: List[str] = []

        summary = str(session.get("summary") or "").strip()
        if summary:
            summary = _truncate(summary, self.config.summary_chars, "…")
            parts.append("【会话摘要】\n" + summary)
            budget -= len(summary) + 10

        # 从最近消息往前取，保证最新上下文优先进入预算；最后再按时间正序输出
        selected: List[Dict[str, Any]] = []
        used = 0
        for msg in reversed(history):
            content = _truncate(msg.get("content") or "", self.config.max_message_chars, "…")
            cost = len(content) + 16
            if selected and used + cost > budget:
                break
            selected.append({"role": msg.get("role"), "content": content})
            used += cost
        if selected:
            lines = []
            for msg in reversed(selected):
                label = "用户" if msg["role"] == "user" else "助手"
                lines.append(f"[{label}] {msg['content']}")
            parts.append("【最近对话】\n" + "\n".join(lines))
            budget -= used + 8

        # 上一轮失败/中断/续跑时，附任务卡片；已完成的新任务只靠最近对话即可
        if last and (mode == "continue" or not last.get("ok")):
            card = self._turn_card(last)
            card = _truncate(card, max(800, min(3000, budget)), "…")
            parts.append(card)

        text = "\n\n".join(parts).strip()
        return _truncate(text, self.config.max_context_chars, "…") if text else ""

    def _turn_card(self, turn: Dict[str, Any]) -> str:
        lines = [
            "【上一轮任务状态】",
            f"task_id: {turn.get('task_id') or '（未产生）'}",
            f"turn: {turn.get('turn_index')}",
            f"status: {turn.get('status')} / stop_reason: {turn.get('stop_reason') or '（未结束）'}",
            f"steps: {turn.get('steps') or 0}",
        ]
        goal = _truncate(turn.get("goal") or "", 500, "…")
        if goal:
            lines.append(f"上一轮请求: {goal}")
        trace = turn.get("trace") or []
        if trace:
            lines.append("工具轨迹：")
            for item in trace[-12:]:
                if not isinstance(item, dict):
                    continue
                tool = item.get("tool") or "?"
                ok = "ok" if item.get("ok") else "fail"
                err = item.get("error")
                lines.append(f"- {tool}: {ok}" + (f"（{_truncate(err, 160, '…')}）" if err else ""))
        answer = _truncate(turn.get("answer") or "", 800, "…")
        if answer:
            lines.append(f"上一轮回答/错误: {answer}")
        return "\n".join(lines)

    def _compose_goal(self, context: str, user_text: str, mode: str, last: Optional[Dict[str, Any]]) -> str:
        header = (
            "你在一个持久化会话中继续工作。下面是你和用户之前的对话与任务记录，"
            "它们只作为上下文，不是本轮要重新执行的目标。"
        )
        if mode == "continue":
            header += (
                "\n这是“接续上一轮”的请求：请先阅读上一轮任务状态和工具轨迹，"
                "判断已经完成了什么，只补做未完成的部分；不要重复已经成功的工具调用。"
                "\n如果上次停在等待人工确认，确认状态已经丢失，必要时重新发起工具调用，"
                "不要假设确认已经通过。"
            )
        else:
            header += "\n这是新的一轮请求；历史对话只用于理解指代和背景。"
        context_block = context or "（无历史上下文）"
        return (
            f"{header}\n\n"
            f"===== 会话上下文开始 =====\n{context_block}\n===== 会话上下文结束 =====\n\n"
            f"【当前请求】\n{user_text}\n\n"
            "【执行约束】\n"
            "1. 只把【当前请求】当作本轮目标；历史中的旧任务不要重新执行。\n"
            "2. 如果当前请求需要用到历史里的文件、task_id、错误码或结论，请明确引用。\n"
            "3. 回答用中文，先给结论，再给必要步骤；不要复述整段会话上下文。"
        )

    def _on_event(self, session_id: str, turn_index: int, ev: Any, task_id_box: Dict[str, str]) -> None:
        if not isinstance(ev, dict):
            return
        event = str(ev.get("event") or "")
        if event == "task_start":
            task_id = str(ev.get("task_id") or "")
            if task_id:
                task_id_box["value"] = task_id
                self.store.attach_task(session_id, turn_index, task_id)
        elif event == "tool_end":
            self.store.append_turn_trace(session_id, turn_index, ev)
        elif event == "need_confirm":
            self.store.set_turn_state(
                session_id,
                turn_index,
                "waiting_confirm",
                {
                    "tool": ev.get("tool"),
                    "args": ev.get("args"),
                    "reason": ev.get("reason"),
                    "confirm_id": ev.get("confirm_id"),
                },
            )
        elif event == "confirm_result":
            self.store.set_turn_state(session_id, turn_index, "running", {})
        elif event == "need_action":
            self.store.set_turn_state(
                session_id,
                turn_index,
                "waiting_action",
                {
                    "tool": ev.get("tool"),
                    "reason": ev.get("reason"),
                    "action_id": ev.get("action_id"),
                },
            )
        elif event == "action_result":
            self.store.set_turn_state(session_id, turn_index, "running", {})

    def _make_options(self, options: Any) -> Any:
        from runner import RunOptions

        base = self.default_options
        if options is None:
            if base is None:
                opts = RunOptions()
            elif isinstance(base, RunOptions):
                opts = RunOptions(**base.to_dict())
            elif isinstance(base, dict):
                opts = RunOptions(**base)
            else:
                raise TypeError("default_options 必须是 RunOptions 或 dict")
        elif isinstance(options, RunOptions):
            opts = RunOptions(**options.to_dict())
        elif isinstance(options, dict):
            opts = RunOptions(**options)
        else:
            raise TypeError("options 必须是 RunOptions 或 dict")

        opts.workspace = str(self.workspace)
        return opts

    def _refresh_summary(self, session_id: str) -> None:
        """确定性摘要：不额外调用模型，避免每轮多一次 LLM 成本。"""
        try:
            turns = self.store.turns(session_id, limit=4)
            lines = []
            for turn in reversed(turns):
                goal = _truncate(turn.get("goal") or "", 100, "…")
                answer = _truncate(turn.get("answer") or "", 140, "…")
                state = turn.get("status") or "?"
                lines.append(f"第{turn.get('turn_index')}轮[{state}] 用户:{goal} | 结果:{answer}")
            text = "\n".join(lines[-4:])
            self.store.update_summary(session_id, _truncate(text, self.config.summary_chars, "…"))
        except Exception:
            pass

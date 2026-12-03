"""会话 CLI：不依赖 Web 控制台，先验证“持久化 + 接续”。

常用：
  python session_cli.py new --title "排查 E4201"
  python session_cli.py list
  python session_cli.py chat --session s-20261120-... --message "E4201 是什么错误？"
  python session_cli.py chat --session s-20261120-...          # 进入多轮 REPL
  python session_cli.py resume --session s-20261120-... --force
  python session_cli.py show --session s-20261120-...
  python session_cli.py export --session s-20261120-... --out session.json

说明：默认工作区是当前目录；会话库在 <workspace>/.agent/sessions.db。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from session_runtime import SessionRuntime


def _workspace(value: str | None) -> Path:
    return Path(value or ".").expanduser().resolve()


def _print_result(result: Dict[str, Any]) -> None:
    print(f"\n[session] {result.get('session_id')}  第 {result.get('session_turn')} 轮")
    print(f"[task]    {result.get('task_id') or '-'}")
    print(f"[status]  ok={result.get('ok')}  stop_reason={result.get('stop_reason') or '-'}")
    print(f"[model]   {result.get('model') or '-'}  steps={result.get('steps') or 0}")
    answer = str(result.get("answer") or result.get("error") or "").strip()
    print("\n" + (answer or "（无回答）"))
    artifacts = result.get("artifacts") or []
    if artifacts:
        print("\n[artifacts]")
        for item in artifacts:
            print(f"- {item}")


def _build_options(args: argparse.Namespace) -> Any:
    from runner import RunOptions

    data: Dict[str, Any] = {
        "mode": args.mode,
        "workspace": str(_workspace(args.workspace)),
        "max_steps": int(args.max_steps),
        "use_local": bool(args.use_local),
        "ollama_model": args.ollama_model or "",
        "auto_yes": bool(args.auto_yes),
        "autonomous": bool(args.autonomous),
        "use_rag": not bool(args.no_rag),
    }
    if getattr(args, "options_json", ""):
        with open(args.options_json, "r", encoding="utf-8") as fh:
            extra = json.load(fh)
        if not isinstance(extra, dict):
            raise SystemExit("--options-json 必须是 JSON 对象")
        data.update(extra)
    return RunOptions(**data)


def _runtime(args: argparse.Namespace, *, for_chat: bool = False) -> SessionRuntime:
    options = _build_options(args)
    return SessionRuntime(_workspace(args.workspace), default_options=options)


def cmd_new(args: argparse.Namespace) -> int:
    rt = _runtime(args)
    sid = rt.create(args.title or "")
    print(f"[created] {sid}")
    print(f"[db]      {rt.store.db_path}")
    print(f"[workspace] {rt.workspace}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    rt = _runtime(args)
    sessions = rt.list_sessions(limit=args.limit)
    if not sessions:
        print("（暂无会话）")
        return 0
    print(f"{'session_id':<28} {'turns':>5} {'last':<10} {'updated_at':<19} title")
    for s in sessions:
        last = "ok" if s.get("last_ok") else ("-" if s.get("last_ok") is None else "fail")
        print(
            f"{s['id']:<28} {int(s.get('turn_count') or 0):>5} {last:<10} "
            f"{str(s.get('updated_at') or '')[:19]:<19} {s.get('title') or ''}"
        )
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    rt = _runtime(args)
    data = rt.show(args.session, message_limit=args.messages, turn_limit=args.turns)
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    rt = _runtime(args)
    data = rt.export(args.session)
    out = Path(args.out).expanduser().resolve() if args.out else None
    text = json.dumps(data, ensure_ascii=False, indent=2, default=str)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"[exported] {out}")
    else:
        print(text)
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    rt = _runtime(args)
    if args.session == "-":
        raise SystemExit("请用 --session 指定会话 id")
    if not rt.delete(args.session):
        print(f"[not found] {args.session}")
        return 1
    print(f"[deleted] {args.session}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    rt = _runtime(args)
    sid = args.session or ""
    if not sid:
        sid = rt.create(args.title or "")
        print(f"[created] {sid}")

    if args.message:
        result = rt.send(
            sid,
            args.message,
            mode=args.turn_mode,
            force=bool(args.force),
        )
        _print_result(result)
        return 0 if result.get("ok") else 2

    print(f"[session] {sid}")
    print("[hint] 输入 /exit 退出；/show 查看会话；/resume 续跑上一轮未完成任务；/help 帮助")
    while True:
        try:
            text = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[exit]")
            return 0
        if not text:
            continue
        if text in ("/exit", "/quit"):
            return 0
        if text == "/help":
            print("直接输入内容发起新轮次；/show 查看状态；/resume 续跑；/exit 退出")
            continue
        if text == "/show":
            data = rt.show(sid, message_limit=6, turn_limit=3)
            print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
            continue
        if text == "/resume":
            result = rt.resume(sid, force=bool(args.force))
            _print_result(result)
            continue
        try:
            result = rt.send(sid, text, mode=args.turn_mode)
        except Exception as exc:
            print(f"\n[error] {type(exc).__name__}: {exc}")
            continue
        _print_result(result)


def cmd_resume(args: argparse.Namespace) -> int:
    rt = _runtime(args)
    if not args.session:
        raise SystemExit("resume 需要 --session")
    result = rt.resume(
        args.session,
        instruction=args.message or "",
        force=bool(args.force),
    )
    _print_result(result)
    return 0 if result.get("ok") else 2


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workspace", default=".", help="工作区目录，默认当前目录")
    common.add_argument("--mode", default="web", choices=["web", "cli", "api"], help="RunOptions 运行模式")
    common.add_argument("--turn-mode", default="auto", choices=["auto", "new", "continue"], help="会话轮次模式")
    common.add_argument("--max-steps", type=int, default=15, help="单轮最大步数")
    common.add_argument("--use-local", action="store_true", help="本地 Ollama 优先")
    common.add_argument("--ollama-model", default="", help="本地模型名，如 qwen2.5:7b-instruct")
    common.add_argument("--auto-yes", action="store_true", help="自动同意确认（慎用）")
    common.add_argument("--autonomous", action="store_true", help="使用 AutonomousAgent 规划执行")
    common.add_argument("--no-rag", action="store_true", help="关闭 RAG")
    common.add_argument("--options-json", default="", help="额外 RunOptions JSON 文件")

    p = argparse.ArgumentParser(description="freeAgent 会话持久化 CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_new = sub.add_parser("new", parents=[common], help="新建会话")
    p_new.add_argument("--title", default="", help="会话标题")
    p_new.set_defaults(func=cmd_new)

    p_list = sub.add_parser("list", parents=[common], help="列出会话")
    p_list.add_argument("--limit", type=int, default=30)
    p_list.set_defaults(func=cmd_list)

    p_show = sub.add_parser("show", parents=[common], help="查看会话详情")
    p_show.add_argument("--session", required=True)
    p_show.add_argument("--messages", type=int, default=20)
    p_show.add_argument("--turns", type=int, default=10)
    p_show.set_defaults(func=cmd_show)

    p_chat = sub.add_parser("chat", parents=[common], help="发起一轮或进入多轮 REPL")
    p_chat.add_argument("--session", default="", help="已有会话 id；不给则新建")
    p_chat.add_argument("--title", default="", help="新建会话标题")
    p_chat.add_argument("--message", default="", help="只发一条；不给则进入 REPL")
    p_chat.add_argument("--force", action="store_true", help="先把遗留 running 标记为 interrupted")
    p_chat.set_defaults(func=cmd_chat)

    p_resume = sub.add_parser("resume", parents=[common], help="续跑上一轮未完成任务")
    p_resume.add_argument("--session", required=True)
    p_resume.add_argument("--message", default="", help="自定义续跑指令")
    p_resume.add_argument("--force", action="store_true", help="先恢复遗留 running/waiting 状态")
    p_resume.set_defaults(func=cmd_resume)

    p_export = sub.add_parser("export", parents=[common], help="导出会话 JSON")
    p_export.add_argument("--session", required=True)
    p_export.add_argument("--out", default="", help="输出文件；不给则打印")
    p_export.set_defaults(func=cmd_export)

    p_delete = sub.add_parser("delete", parents=[common], help="删除会话")
    p_delete.add_argument("--session", required=True)
    p_delete.set_defaults(func=cmd_delete)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\n[interrupted]")
        return 130
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

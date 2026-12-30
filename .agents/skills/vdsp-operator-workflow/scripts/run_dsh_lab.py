#!/usr/bin/env python3
"""Run an interactive OpenScale DeepSeek experimental lab session over `dsh acp`.

Designed for Stage T2a of `vdsp-operator-workflow` when Orca's UI new-tab mode
is Terminal (where native `--agent dsh` is unavailable). By default, write and
shell tool permissions are granted ONLY when `--cwd` is an isolated Git
worktree or a scratch directory under `build/` or `experiments/`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time


def resolve_dsh() -> str:
    found = shutil.which("dsh")
    if found:
        return found
    fallback = pathlib.Path.home() / ".local" / "bin" / "dsh"
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    raise FileNotFoundError("Cannot find `dsh` executable on PATH or ~/.local/bin/dsh")


def is_isolated_worktree_or_scratch(cwd: pathlib.Path) -> bool:
    cwd = cwd.resolve()
    parts = cwd.parts
    if "build" in parts or "experiments" in parts or "tmp" in parts:
        return True
    git_marker = cwd / ".git"
    # In a linked Git worktree (such as Orca `--worktree new-child`), `.git` is
    # a file pointing to `<common-dir>/worktrees/<name>`. Check whether it is a
    # child worktree created for experimentation (`dsh-exp` / `exp-` / `child`).
    if git_marker.is_file():
        name = cwd.name.lower()
        if any(tag in name for tag in ("dsh", "exp", "lab", "cand", "trial")):
            return True
    return False


def pick_option(options: list[dict], allow: bool) -> str | None:
    keywords = ("allow", "approve", "once", "accept") if allow else ("reject", "deny", "cancel")
    for opt in options:
        text = f"{opt.get('kind', '')} {opt.get('optionId', '')} {opt.get('name', '')}".lower()
        if any(k in text for k in keywords):
            return opt.get("optionId")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cwd", required=True, type=pathlib.Path, help="Isolated child worktree or scratch directory")
    parser.add_argument("--prompt-file", required=True, type=pathlib.Path, help="Markdown prompt/spec file")
    parser.add_argument("--out-dir", required=True, type=pathlib.Path, help="Directory to write report.md, thought.md, and patch.diff")
    parser.add_argument("--model", default='["openscale","deepseek/deepseek-v4.1-flash"]', help="ACP model config value")
    parser.add_argument("--effort", default="high", choices=["off", "low", "high", "max"], help="ACP reasoning_effort")
    parser.add_argument("--read-only", action="store_true", help="Allow only read/search tools; reject edits and shell commands")
    parser.add_argument("--allow-in-place", action="store_true", help="Permit edits even if --cwd does not match an isolated lab naming pattern")
    args = parser.parse_args()

    cwd = args.cwd.resolve()
    if not cwd.is_dir():
        print(f"error: --cwd does not exist: {cwd}", file=sys.stderr)
        return 2

    can_mutate = not args.read_only and (args.allow_in_place or is_isolated_worktree_or_scratch(cwd))
    if not args.read_only and not can_mutate:
        print(
            f"error: refusing mutable lab session in non-isolated directory {cwd}; "
            "run in an Orca `--worktree new-child --name dsh-exp-...` worktree, "
            "pass `--read-only`, or pass `--allow-in-place` explicitly.",
            file=sys.stderr,
        )
        return 2

    prompt_text = args.prompt_file.read_text(encoding="utf-8")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dsh_bin = resolve_dsh()
    proc = subprocess.Popen(
        [dsh_bin, "acp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    def send(payload: dict) -> None:
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()

    def wait_response(req_id: int) -> tuple[dict, str, str]:
        thoughts: list[str] = []
        messages: list[str] = []
        last_log = time.monotonic()
        while True:
            line = proc.stdout.readline()
            if not line:
                stderr_out = proc.stderr.read()
                raise RuntimeError(f"Unexpected EOF from dsh acp (id={req_id}): {stderr_out}")
            msg = json.loads(line)

            if "id" in msg and "method" in msg:
                method = msg["method"]
                params = msg.get("params", {})
                if method == "session/request_permission":
                    tc = params.get("toolCall", {})
                    kind = str(tc.get("kind", "")).lower()
                    title = str(tc.get("title", ""))
                    is_read = kind in ("read", "search") or any(
                        w in title.lower() for w in ("read", "grep", "glob", "list")
                    )
                    allow = is_read or can_mutate
                    opt_id = pick_option(params.get("options", []), allow=allow)
                    print(f"[dsh-lab] permission ({'ALLOW' if allow else 'DENY'}): kind={kind} title={title}", flush=True)
                    if opt_id is not None:
                        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"outcome": {"outcome": "selected", "optionId": opt_id}}})
                    else:
                        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"outcome": {"outcome": "cancelled"}}})
                else:
                    send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": f"Unsupported method: {method}"}})
                continue

            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"ACP error on id={req_id}: {json.dumps(msg['error'], ensure_ascii=False)}")
                return msg, "".join(thoughts), "".join(messages)

            upd = msg.get("params", {}).get("update", {})
            su = upd.get("sessionUpdate")
            if su == "agent_thought_chunk":
                thoughts.append(upd.get("content", {}).get("text", ""))
            elif su == "agent_message_chunk":
                messages.append(upd.get("content", {}).get("text", ""))
            elif su == "tool_call":
                print(f"[dsh-lab] tool_call: {upd.get('title', upd.get('toolCallId', ''))}", flush=True)

            now = time.monotonic()
            if now - last_log >= 20.0:
                print(
                    f"[dsh-lab] streaming... thought_chars={sum(len(t) for t in thoughts)} "
                    f"reply_chars={sum(len(m) for m in messages)}",
                    flush=True,
                )
                last_log = now

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1, "clientCapabilities": {}}})
        r1, _, _ = wait_response(1)
        print(f"[dsh-lab] initialized: {r1.get('result', {}).get('agentInfo')}", flush=True)

        send({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(cwd), "mcpServers": []}})
        r2, _, _ = wait_response(2)
        sid = r2["result"]["sessionId"]
        print(f"[dsh-lab] session={sid} cwd={cwd} mutable={can_mutate}", flush=True)

        send({"jsonrpc": "2.0", "id": 3, "method": "session/set_config_option", "params": {"sessionId": sid, "configId": "model", "value": args.model}})
        r3, _, _ = wait_response(3)
        config_opts = r3.get("result", {}).get("configOptions", [])
        effort_opt = next((o for o in config_opts if o.get("id") == "reasoning_effort"), None)
        if args.effort and effort_opt is not None:
            send({"jsonrpc": "2.0", "id": 4, "method": "session/set_config_option", "params": {"sessionId": sid, "configId": "reasoning_effort", "value": args.effort}})
            wait_response(4)
        else:
            print(f"[dsh-lab] model {args.model} does not advertise reasoning_effort; proceeding with default reasoning", flush=True)

        send({"jsonrpc": "2.0", "id": 5, "method": "session/prompt", "params": {"sessionId": sid, "prompt": [{"type": "text", "text": prompt_text}]}})
        r5, thought_text, reply_text = wait_response(5)
        stop_reason = r5.get("result", {}).get("stopReason")
        print(f"[dsh-lab] completed: stopReason={stop_reason} thought_chars={len(thought_text)} reply_chars={len(reply_text)}", flush=True)

        (out_dir / "thought.md").write_text(thought_text, encoding="utf-8")
        report_path = out_dir / "report.md"
        if not report_path.exists() or reply_text.strip():
            report_path.write_text(reply_text, encoding="utf-8")

        if (cwd / ".git").exists():
            diff = subprocess.run(["git", "-C", str(cwd), "diff"], capture_output=True, text=True)
            if diff.returncode == 0 and diff.stdout:
                (out_dir / "patch.diff").write_text(diff.stdout, encoding="utf-8")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

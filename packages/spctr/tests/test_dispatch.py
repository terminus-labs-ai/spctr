"""Tests for the 'dispatch' subcommand (headless run + JSON envelope).

Unit tests cover the response-contract parsing (final block, VERDICT, WROTE,
status -> exit code) with no LLM. The e2e tests run the real CLI entry point
in a subprocess — isolated temp SR2_HOME, no ambient config — pointed at a
scripted OpenAI-compatible fake this file serves on an ephemeral loopback
port (spc-1030: the journey owns its model boundary and never talks to the
ambient relay), following the J1 journey pattern
(test_cli_startup_exit_e2e.py).

Run: PYTHONPATH=src .venv/bin/python -m pytest tests/test_dispatch.py -v
"""
from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import pytest

from tests.conftest import _new_cleanup_token, _surviving_pids

REPO_ROOT = Path(__file__).resolve().parent.parent

from spctr.dispatch import (
    DispatchEnvelope,
    STATUS_EXIT_CODES,
    classify,
    extract_wrote,
    final_message,
    parse_verdict,
)

# Scripted in-test model (the fake below), not the ambient relay (spc-1030).
LLM_MODEL = "fake-dispatch-model"
E2E_TIMEOUT_SECONDS = 120.0


# ---------------------------------------------------------------------------
# Unit: final block extraction
# ---------------------------------------------------------------------------


def test_final_message_takes_last_blank_separated_block():
    output = "chatter\n\nmore chatter\n\nVERDICT: DONE\nWROTE /tmp/a.md"
    assert final_message(output) == "VERDICT: DONE\nWROTE /tmp/a.md"


def test_final_message_single_block_and_blank_lines():
    assert final_message("only block") == "only block"
    assert final_message("block\n\n\n\n") == "block"
    assert final_message("") == ""
    assert final_message("\n\n  \n") == ""


def test_final_message_blank_lines_inside_blocks_are_preserved():
    # Single newlines are intra-block; only blank lines split.
    assert final_message("a\nb\n\nfinal\nline") == "final\nline"


# ---------------------------------------------------------------------------
# Unit: verdict parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("VERDICT: DONE", "done"),
        ("VERDICT: FAILED", "failed"),
        ("VERDICT: NEEDS-INPUT", "needs-input"),
        ("VERDICT: ESCALATION", "escalation"),
        ("VERDICT: done\nanswer text", "done"),  # case-insensitive
        ("Some preamble\n\nVERDICT: FAILED\nbecause X", "failed"),
        ("no verdict here", None),
        ("VERDICT: SOMETHING-NEW", None),  # unknown keyword is not a verdict
        # A verdict in an EARLIER block is not the final answer.
        ("VERDICT: DONE\n\nlater answer without verdict", None),
        # spc-947: a trailing reason on the same line classifies by keyword.
        ("VERDICT: ESCALATION: tests need a DB", "escalation"),
        ("VERDICT: FAILED — all 12 tests pass", "failed"),
        ("VERDICT: NEEDS-INPUT: which branch should I use?", "needs-input"),
        ("VERDICT: DONE — all 12 tests pass", "done"),
        ("Some preamble\n\nVERDICT: ESCALATION: tests need a DB", "escalation"),
        # Lowercase keyword prefix (skill contract: case-insensitive).
        ("verdict: needs-input", "needs-input"),
        ("verdict: escalation: build broke", "escalation"),
        # Unknown keyword with trailing text is still not a verdict.
        ("VERDICT: SOMETHING-NEW: whatever", None),
    ],
)
def test_parse_verdict(message, expected):
    assert parse_verdict(message) == expected


def test_classify_trailing_reason_and_case():
    """spc-947: classify() must see through trailing reason text and case."""
    assert classify("VERDICT: ESCALATION: tests need a DB") == "escalation"
    assert classify("VERDICT: FAILED — tests broke") == "failed"
    assert classify("verdict: needs-input") == "needs-input"
    # Unknown keyword (with or without a reason) keeps the lenient done.
    assert classify("VERDICT: SOMETHING-NEW: whatever") == "done"
    assert classify("no verdict line") == "done"


def test_extract_wrote():
    assert extract_wrote("WROTE /tmp/a.md\nWROTE /tmp/b.txt") == [
        "/tmp/a.md",
        "/tmp/b.txt",
    ]
    assert extract_wrote("no artifacts") == []
    assert extract_wrote("first\n\nVERDICT: DONE\nWROTE /tmp/x.md") == ["/tmp/x.md"]


def test_classify_precedence():
    assert classify("whatever", timed_out=True) == "timeout"
    assert classify("VERDICT: DONE", error=True) == "error"
    assert classify("VERDICT: DONE") == "done"
    assert classify("VERDICT: NEEDS-INPUT\nwhat do you want?") == "needs-input"
    # Lenient: a clean run without a VERDICT line is done.
    assert classify("plain answer, no contract") == "done"


def test_status_exit_codes_are_distinct():
    assert len(set(STATUS_EXIT_CODES.values())) == len(STATUS_EXIT_CODES)
    assert STATUS_EXIT_CODES["done"] == 0
    assert STATUS_EXIT_CODES["cancelled"] == 6


def test_envelope_json_round_trips():
    env = DispatchEnvelope(
        agent="liara",
        session_id="dispatch-liara-123",
        status="done",
        exit_code=0,
        duration_s=1.5,
        message="VERDICT: DONE\nWROTE /tmp/a.md",
        frame_id="handoff-liara-123",
        wrote=["/tmp/a.md"],
        wrote_missing=[],
        raw_stdout="",
    )
    payload = json.loads(env.to_json())
    assert payload == asdict(env)


# ---------------------------------------------------------------------------
# E2E: real CLI subprocess against this file's scripted loopback LLM fake
# ---------------------------------------------------------------------------

_CONFIG_TEMPLATE = """
agent:
  name: e2e-dispatch
  default_skills: false
  tools: []
  skills: []
  skills_dirs: []
  mcp_servers: []

models:
  default:
    model: {model}
    base_url: {base_url}
    api_key: dummy

active_model: default
provenance_store_path: ""

pipeline:
  token_budget: 8192
  max_tool_iterations: 2
  layers:
    - name: system
      target: system
      resolvers:
        - type: static
          config:
            text: "You are a test agent. Follow the response contract exactly."
    - name: tools
      target: tools
      resolvers: []
      tool_providers: []
    - name: conversation
      target: messages
      resolvers:
        - type: session
        - type: input
"""

_E2E_PROMPT = "Reply with exactly this one line and nothing else: VERDICT: DONE"


# Variant of the e2e config with the terminal tool enabled — needed to
# reproduce a timeout that arrives while a tool subprocess is running.
_TIMEOUT_CONFIG_TEMPLATE = (
    _CONFIG_TEMPLATE.replace(
        "  tools: []\n",
        "  tools:\n"
        "    - name: terminal\n"
        "      class_path: spctr.tools.builtins.terminal.TerminalTool\n"
        "      config:\n"
        "        timeout: 300\n",
    )
    # The tools layer must advertise the registry or the model sees no tools.
    .replace("      tool_providers: []\n", "      tool_providers:\n        - type: spctr_tools\n")
)


def _sse(*chunks: dict) -> bytes:
    """OpenAI SSE body: one data line per chunk, then the terminal marker."""
    return b"".join(
        f"data: {json.dumps(c)}\n\n".encode() for c in chunks
    ) + b"data: [DONE]\n\n"


def _chunk(delta: dict, finish: str | None = None) -> dict:
    return {
        "id": "fake",
        "object": "chat.completion.chunk",
        "model": LLM_MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _usage_chunk() -> dict:
    """spc-1008: streaming completions end with a usage-only chunk (no choices)."""
    return {
        "id": "fake",
        "object": "chat.completion.chunk",
        "model": LLM_MODEL,
        "choices": [],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _start_fake_llm(*, tool_call_command: str | None = None):
    """Scripted OpenAI-compatible endpoint on an ephemeral loopback port.

    First completion: either one ``terminal`` tool call running
    ``tool_call_command`` (finish_reason="tool_calls"), or — when no command
    is scripted — a plain answer ending "\\n\\nVERDICT: DONE". Later
    completions: the same final answer. Counts requests so a fake that never
    answered cannot pass.
    """
    state = {"calls": 0}

    def _final_answer() -> bytes:
        return _sse(
            _chunk({"role": "assistant", "content": ""}),
            _chunk({"content": "\\n\\nVERDICT: DONE"}),
            _chunk({}, finish="stop"),
            _usage_chunk(),
        )

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_args: object) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self.send_error(404)
                return
            state["calls"] += 1
            if tool_call_command is not None and state["calls"] == 1:
                body = _sse(
                    _chunk({"role": "assistant", "content": ""}),
                    _chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_terminal_1",
                                    "type": "function",
                                    "function": {
                                        "name": "terminal",
                                        "arguments": json.dumps(
                                            {"command": tool_call_command}
                                        ),
                                    },
                                }
                            ]
                        }
                    ),
                    _chunk({}, finish="tool_calls"),
                    _usage_chunk(),
                )
            else:
                # The timeout scenario scripts no second completion: the
                # turn's --timeout fires while the tool subprocess runs.
                body = _final_answer()
            self._respond_sse(body)

        def _respond_sse(self, body: bytes) -> None:
            payload = body.encode() if isinstance(body, str) else body
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    return server, base_url, state


def _write_isolated_home(
    workdir: Path, template: str = _CONFIG_TEMPLATE, *, base_url: str
) -> tuple[Path, Path]:
    """Temp SR2_HOME with an agents dir + agent yaml; returns (home, agent yaml)."""
    home = workdir / "sr2-home"
    agents = home / "agents"
    agents.mkdir(parents=True)
    (agents / "e2e-dispatch.yaml").write_text(
        template.format(model=LLM_MODEL, base_url=base_url),
        encoding="utf-8",
    )
    return home, agents


def _child_env(sr2_home: Path) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("SR2_HOME", "SR2_ACTIVE_MODEL_FILE", "SPCTR_MEMORY_DSN")
    }
    env["SR2_HOME"] = str(sr2_home)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return env


def _run_dispatch_cli(
    argv: list[str], *, env: dict[str, str], cwd: Path
) -> subprocess.CompletedProcess:
    started = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "spctr.cli", "dispatch", *argv],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(cwd),
        timeout=E2E_TIMEOUT_SECONDS,
    )
    proc.elapsed_seconds = time.monotonic() - started  # type: ignore[attr-defined]
    return proc


def test_dispatch_module_never_names_the_ambient_relay():
    """AC2 (spc-1030): the e2e boundary is pinned loopback.

    The journey used to point ``base_url`` at the ambient relay, so relay
    downtime failed the dispatch tests for a reason unrelated to dispatch.
    This file must not name the relay port at all (split-literal so the pin
    itself cannot trip the scan), and the fake it serves instead must
    answer a chat completion from an ephemeral 127.0.0.1 port.
    """
    source = Path(__file__).read_text(encoding="utf-8")
    ambient_relay_port = "11" + "434"
    assert ambient_relay_port not in source, (
        "test_dispatch.py must not name the ambient relay port: the dispatch "
        "journey serves its own LLM fake on an ephemeral loopback port (spc-1030)."
    )

    server, base_url, _state = _start_fake_llm()
    try:
        assert base_url.startswith("http://127.0.0.1:")
        body = json.dumps(
            {
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": "ping"}],
                "stream": True,
            }
        ).encode()
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            text = resp.read().decode()
        assert "data: [DONE]" in text
        assert "VERDICT: DONE" in text
    finally:
        server.shutdown()


def test_dispatch_e2e_done_envelope_to_stdout(tmp_path):
    server, base_url, llm_state = _start_fake_llm()
    try:
        home, agents = _write_isolated_home(tmp_path, base_url=base_url)
        env = _child_env(home)

        proc = _run_dispatch_cli(
            [
                "--agent", "e2e-dispatch",
                "--agents-dir", str(agents),
                "--prompt", _E2E_PROMPT,
                "--timeout", "90",
            ],
            env=env,
            cwd=tmp_path,
        )

        assert proc.returncode == 0, proc.stderr[-2000:]
        envelope = json.loads(proc.stdout)
        assert envelope["agent"] == "e2e-dispatch"
        assert envelope["status"] == "done"
        assert envelope["exit_code"] == 0
        assert envelope["session_id"].startswith("dispatch-e2e-dispatch-")
        assert "VERDICT: DONE" in envelope["message"]
        assert envelope["wrote"] == []
        assert envelope["duration_s"] >= 0
        # The fake really answered: a fake that never served the turn cannot pass.
        assert llm_state["calls"] >= 1
    finally:
        server.shutdown()


def test_dispatch_e2e_out_file(tmp_path):
    server, base_url, llm_state = _start_fake_llm()
    try:
        home, agents = _write_isolated_home(tmp_path, base_url=base_url)
        env = _child_env(home)
        out = tmp_path / "nested" / "result.json"

        proc = _run_dispatch_cli(
            [
                "--agent", "e2e-dispatch",
                "--agents-dir", str(agents),
                "--prompt", _E2E_PROMPT,
                "--out", str(out),
                "--timeout", "90",
            ],
            env=env,
            cwd=tmp_path,
        )

        assert proc.returncode == 0, proc.stderr[-2000:]
        envelope = json.loads(out.read_text(encoding="utf-8"))
        assert envelope["status"] == "done"
        # With --out, stdout stays clean (no JSON mixed in for callers to parse).
        assert proc.stdout.strip() == ""
        # The fake really answered: a fake that never served the turn cannot pass.
        assert llm_state["calls"] >= 1
    finally:
        server.shutdown()


def test_dispatch_unknown_agent_exits_error(tmp_path):
    server, base_url, _state = _start_fake_llm()
    try:
        home, _ = _write_isolated_home(tmp_path, base_url=base_url)
        env = _child_env(home)

        proc = _run_dispatch_cli(
            ["--agent", "no-such-agent", "--prompt", "hi"],
            env=env,
            cwd=tmp_path,
        )
        assert proc.returncode == STATUS_EXIT_CODES["error"]
        assert "config error" in proc.stderr
    finally:
        server.shutdown()


def test_dispatch_e2e_timeout_leaves_no_surviving_children(tmp_path):
    """spc-947 defect 3: a turn timeout while a terminal command is running
    must leave no surviving child process after dispatch exits.

    The agent is told to write a marker file (its own cwd) before starting
    a long sleep; the marker proves the command really was running when the
    timeout fired, and the /proc scan proves nothing from it survived.

    spc-1081: the survival check keys on a per-run unguessable token —
    the sleep DURATION itself, numeric so it survives the exec'd
    sleeper's argv — not on a shared literal an unrelated host process
    (a sibling suite running this same test) could carry. Sync test,
    so this polls the marker scan itself rather than the async helper.

    spc-1030: the model turn is scripted by this file's fake — the first
    completion asks the terminal tool to run the marker+sleep command
    (finish_reason="tool_calls"); no second completion is ever reached
    within the 20 s bound, so the timeout lands mid-tool like the field
    failure.
    """
    marker = tmp_path / "started.txt"
    token = _new_cleanup_token()
    tool_command = f"echo started > {marker} && sleep {token}"
    prompt = (
        "Use the terminal tool to run EXACTLY this one command "
        "(a single terminal tool call):\n"
        f"{tool_command}\n"
        "Wait for it to finish; do not stop early."
    )

    server, base_url, _llm_state = _start_fake_llm(tool_call_command=tool_command)
    try:
        home, agents = _write_isolated_home(
            tmp_path, template=_TIMEOUT_CONFIG_TEMPLATE, base_url=base_url
        )
        env = _child_env(home)

        proc = _run_dispatch_cli(
            [
                "--agent", "e2e-dispatch",
                "--agents-dir", str(agents),
                "--prompt", prompt,
                "--timeout", "20",
            ],
            env=env,
            cwd=tmp_path,
        )

        assert proc.returncode == 4, proc.stderr[-2000:]
        envelope = json.loads(proc.stdout)
        assert envelope["status"] == "timeout"
        assert marker.exists(), "terminal command never started; test is a no-op"
        # Bounded poll (same window the async helper uses): a killed group the
        # kernel has not finished reaping must not fail the run.
        deadline = time.monotonic() + 5.0
        survivors = _surviving_pids(token)
        while survivors and time.monotonic() < deadline:
            time.sleep(0.05)
            survivors = _surviving_pids(token)
        assert survivors == []
    finally:
        server.shutdown()


def test_dispatch_prompt_and_prompt_file_are_mutually_exclusive(tmp_path):
    proc = subprocess.run(
        [
            sys.executable, "-m", "spctr.cli", "dispatch",
            "--agent", "x",
            "--prompt", "a",
            "--prompt-file", "/tmp/does-not-matter",
        ],
        capture_output=True,
        text=True,
        env=_child_env(tmp_path),
        cwd=str(tmp_path),
    )
    assert proc.returncode != 0
    assert "mutually exclusive" in proc.stderr


def test_dispatch_log_file_env_override(tmp_path, monkeypatch):
    from spctr.dispatch import _dispatch_log_file

    monkeypatch.setenv("SPCTR_DISPATCH_LOG", str(tmp_path / "custom" / "dispatch.log"))
    assert _dispatch_log_file() == tmp_path / "custom" / "dispatch.log"


def test_dispatch_log_file_read_only_home_falls_back_to_temp(
    tmp_path, monkeypatch
):
    """spc-1153: a read-only home must not crash the dispatch at startup."""
    from spctr.dispatch import _dispatch_log_file

    ro_home = tmp_path / "ro-home"
    ro_home.mkdir()
    (ro_home / ".spctr").write_text("")  # mkdir(parents) will fail: file exists
    monkeypatch.setenv("HOME", str(ro_home))
    monkeypatch.delenv("SPCTR_DISPATCH_LOG", raising=False)

    log = _dispatch_log_file()
    assert log.parent.exists()

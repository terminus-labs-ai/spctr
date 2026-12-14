"""Tests for spctr lifecycle hooks (spc-1180, config schema + runner).

Covers the AC 1–3 subset: config validation of the ``hooks`` mapping
(FR 1), the interface filter (FR 2), and the execution shape — payload on
stdin, config order, failure isolation, per-session chain independence
(FR 3/FR 4).
"""
from __future__ import annotations

import datetime
import json
import pathlib
import re
import shlex
import time

import pytest
from pydantic import ValidationError
from spctr.config import HookConfig, SpctrConfig
from spctr.hooks import EVENTS, HOOK_TIMEOUT_S, run_hooks

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pipeline_dict() -> dict:
    return {
        "layers": [
            {
                "name": "system",
                "target": "system",
                "resolvers": [{"type": "static", "config": {"text": "Hello"}}],
            }
        ]
    }


def _config(**overrides) -> SpctrConfig:
    base = {
        "agent": {},
        "models": {"default": {"model": "openai/gpt-4o"}},
        "pipeline": _pipeline_dict(),
    }
    base.update(overrides)
    return SpctrConfig(**base)


# ---------------------------------------------------------------------------
# AC 1 — config schema: known-event validation (FR 1)
# ---------------------------------------------------------------------------


class TestHookConfigSchema:
    def test_ac1_r1_unknown_event_key_fails_load_naming_key(self):
        """AC1-r1: hooks={"Bogus": [...]} fails config load; the error
        names the offending key."""
        with pytest.raises(ValidationError) as excinfo:
            _config(hooks={"Bogus": [{"command": "true"}]})
        message = str(excinfo.value)
        assert "Bogus" in message
        # And it must be a hooks-key error, not some other validation.
        assert "hooks" in message

    def test_ac1_r2_askuserquestion_reserved_accepted_and_not_emitted(self):
        """AC1-r2: hooks={"AskUserQuestion": [...]} loads successfully;
        AskUserQuestion is in hooks.EVENTS; and nothing in src calls
        run_hooks in this increment (no emission point exists)."""
        cfg = _config(hooks={"AskUserQuestion": [{"command": "true"}]})
        assert cfg.hooks == {"AskUserQuestion": [HookConfig(command="true")]}
        assert "AskUserQuestion" in EVENTS

        # Emission points exist since spc-1181 (SessionStart,
        # UserPromptSubmit, Stop), but AskUserQuestion stays reserved: no
        # emitter references it outside config/hooks (src scan).
        import pathlib

        import spctr

        src_root = pathlib.Path(spctr.__file__).parent
        pattern = re.compile(r"\bAskUserQuestion\b")
        offenders = []
        for path in src_root.rglob("*.py"):
            if path.name in {"hooks.py", "config.py"}:
                continue  # the EVENTS set and the schema validator
            if pattern.search(path.read_text()):
                offenders.append(str(path))
        assert offenders == [], (
            f"AskUserQuestion is emitted in src, but must stay reserved "
            f"this increment: {offenders}"
        )

    def test_known_events_accepted(self):
        """All four known event names (including the reserved one) load."""
        hooks = {
            "SessionStart": [{"command": "true"}],
            "UserPromptSubmit": [{"command": "true"}],
            "Stop": [{"command": "true"}],
            "AskUserQuestion": [{"command": "true"}],
        }
        cfg = _config(hooks=hooks)
        assert set(cfg.hooks) == set(hooks)

    def test_hooks_default_empty(self):
        """FR 1 / AC 6: hooks defaults to an empty mapping."""
        cfg = _config()
        assert cfg.hooks == {}

    def test_hook_config_fields(self):
        """HookConfig: command required, interfaces optional (None default)."""
        entry = HookConfig(command="gmap hook Stop")
        assert entry.command == "gmap hook Stop"
        assert entry.interfaces is None
        entry2 = HookConfig(command="true", interfaces=["zulip", "repl"])
        assert entry2.interfaces == ["zulip", "repl"]

    def test_hook_command_required(self):
        with pytest.raises(ValidationError):
            HookConfig()  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# AC 2 — interface filter (FR 2)
# ---------------------------------------------------------------------------


class TestInterfaceFilter:
    async def test_ac2_r1_filter_excludes_mismatched_interface(self, tmp_path):
        """AC2-r1: entry with interfaces=["zulip"] is NOT spawned when
        run_hooks is called with interface="repl"."""
        marker = tmp_path / "ran"
        hooks = [
            HookConfig(command=f"touch {shlex.quote(str(marker))}",
                       interfaces=["zulip"])
        ]
        await run_hooks(hooks, "Stop", {"session_id": "f1"}, interface="repl")
        # Not spawned: the command never ran.
        assert not marker.exists()

    async def test_ac2_r2_filter_matches_interface(self, tmp_path):
        """AC2-r2: entry with interfaces=["zulip"] IS spawned when
        run_hooks is called with interface="zulip"."""
        marker = tmp_path / "ran"
        hooks = [HookConfig(command=f"touch {shlex.quote(str(marker))}",
                             interfaces=["zulip"])]
        await run_hooks(hooks, "Stop", {"session_id": "f1"}, interface="zulip")
        assert marker.exists()

    async def test_ac2_r3_no_interfaces_runs_on_every_interface(self, tmp_path):
        """AC2-r3: entry without interfaces is spawned even with
        interface=None (and any other interface)."""
        marker = tmp_path / "ran"
        hooks = [HookConfig(command=f"touch {shlex.quote(str(marker))}")]
        await run_hooks(hooks, "Stop", {"session_id": "f1"}, interface=None)
        assert marker.exists()
        marker2 = tmp_path / "ran2"
        hooks2 = [HookConfig(command=f"touch {shlex.quote(str(marker2))}")]
        await run_hooks(hooks2, "Stop", {"session_id": "f1"}, interface="repl")
        assert marker2.exists()


# ---------------------------------------------------------------------------
# AC 3 — execution shape (FR 3, FR 4)
# ---------------------------------------------------------------------------


class TestExecution:
    async def test_ac3_r1_payload_as_json_on_stdin(self, tmp_path):
        """AC3-r1: the hook command's stdin parses to exactly the payload
        dict."""
        out_file = tmp_path / "stdin.json"
        payload = {"session_id": "f1"}
        hooks = [HookConfig(command=f"cat > {shlex.quote(str(out_file))}")]
        await run_hooks(hooks, "Stop", payload, interface=None)
        captured = json.loads(out_file.read_text())
        assert captured == payload

    async def test_ac3_r1b_full_fr4_payload_roundtrips(self, tmp_path):
        """AC3-r1 / FR 4: the full payload shape (session_id,
        hook_event_name, interface, plus Stop's background_tasks and
        last_assistant_message) is serialized to stdin unchanged —
        run_hooks passes through whatever the caller assembles."""
        out_file = tmp_path / "stdin.json"
        payload = {
            "session_id": "f1",
            "hook_event_name": "Stop",
            "interface": None,
            "background_tasks": [],
            "last_assistant_message": "done",
        }
        hooks = [HookConfig(command=f"cat > {shlex.quote(str(out_file))}")]
        await run_hooks(hooks, "Stop", payload, interface=None)
        assert json.loads(out_file.read_text()) == payload

    async def test_ac3_r2_config_order(self, tmp_path):
        """AC3-r2: two entries run in configured order; both complete;
        the order is observable via file mtimes."""
        fa, fb = tmp_path / "a", tmp_path / "b"
        hooks = [
            HookConfig(command=f"touch {shlex.quote(str(fa))}"),
            HookConfig(command=f"touch {shlex.quote(str(fb))}"),
        ]
        await run_hooks(hooks, "Stop", {"session_id": "f1"}, interface=None)
        assert fa.exists()
        assert fb.exists()
        assert fa.stat().st_mtime <= fb.stat().st_mtime

    async def test_ac3_r2b_order_via_append_sequence(self, tmp_path):
        """AC3-r2 (order observable in the chain's actual execution):
        a single append file records the entries' run order."""
        seq = tmp_path / "seq"
        hooks = [
            HookConfig(command=f"echo 1 >> {shlex.quote(str(seq))}"),
            HookConfig(command=f"echo 2 >> {shlex.quote(str(seq))}"),
        ]
        await run_hooks(hooks, "Stop", {"session_id": "f1"}, interface=None)
        lines = [line for line in seq.read_text().splitlines() if line.strip()]
        assert lines == ["1", "2"]

    async def test_ac3_r3_failures_logged_never_raise_later_runs(
        self, caplog, tmp_path, monkeypatch
    ):
        """AC3-r3: non-zero exit, missing command, and timeout are each
        logged, never raised, and a later entry still runs."""
        # Shorten the timeout so the `sleep 30` entry times out quickly.
        import spctr.hooks as hooks_mod

        caplog.set_level("INFO", logger="spctr.hooks")
        marker = tmp_path / "later"
        monkeypatch.setattr(hooks_mod, "HOOK_TIMEOUT_S", 1.0)
        # The table's three failure shapes: non-zero exit, a command the
        # shell cannot exec, and a timeout.
        bad = "nonexistent-cmd-xyz"
        start = time.monotonic()
        hooks = [
            HookConfig(command="false"),
            HookConfig(command=bad),
            HookConfig(command="sleep 30"),
            HookConfig(command=f"touch {shlex.quote(str(marker))}"),
        ]
        await run_hooks(hooks, "Stop", {"session_id": "f1"}, interface=None)
        # No entry hangs the chain past its own timeout budget.
        assert time.monotonic() - start < 15.0

        assert marker.exists(), "later entry must still run"
        text = caplog.text
        # Non-zero exit: logged with the failing exit code, not raised.
        assert "false" in text
        assert re.search(r"exited with code 1(?!\d)", text), text
        # Cannot spawn: the shell reports 127 ("command not found") —
        # logged, never raised.
        assert bad in text
        assert "127" in text
        # Timeout: logged, process killed, never raised.
        assert "sleep 30" in text
        assert "timed out" in text.lower()

    async def test_ac3_r4_concurrent_chains_no_crosstalk(self, tmp_path):
        """AC3-r4: two chains run concurrently; each sees only its own
        payload."""
        outs = {"s1": tmp_path / "s1.json", "s2": tmp_path / "s2.json"}
        hooks_s1 = [HookConfig(command=f"cat > {shlex.quote(str(outs['s1']))}")]
        hooks_s2 = [HookConfig(command=f"cat > {shlex.quote(str(outs['s2']))}")]
        import asyncio

        await asyncio.gather(
            run_hooks(hooks_s1, "Stop", {"session_id": "s1"}, interface=None),
            run_hooks(hooks_s2, "Stop", {"session_id": "s2"}, interface=None),
        )
        assert json.loads(outs["s1"].read_text()) == {"session_id": "s1"}
        assert json.loads(outs["s2"].read_text()) == {"session_id": "s2"}

    async def test_empty_chain_is_noop(self):
        """No entries: nothing spawned, no error."""
        await run_hooks([], "Stop", {"session_id": "f1"}, interface=None)

    def test_timeout_constant(self):
        """NFR: fixed 10 s per-entry timeout, a plain constant."""
        assert HOOK_TIMEOUT_S == 10.0

    def test_events_frozenset(self):
        """EVENTS is exactly the four known event names."""
        assert EVENTS == frozenset(
            {"SessionStart", "UserPromptSubmit", "Stop", "AskUserQuestion"}
        )

    async def test_d1_r1_unserialisable_payload_logged_never_raises(
        self, caplog, tmp_path
    ):
        """D1-r1: a payload containing a value json.dumps cannot serialise
        (TypeError-shaped, e.g. object()) is logged to spctr.hooks and
        run_hooks returns without raising; no entry is spawned."""
        caplog.set_level("INFO", logger="spctr.hooks")
        marker = tmp_path / "f"
        hooks = [HookConfig(command=f"touch {shlex.quote(str(marker))}")]
        payload = {"session_id": "f1", "meta": object()}
        await run_hooks(hooks, "Stop", payload, interface=None)
        # FR 3 / NFR: the failure is logged, never raised.
        assert not marker.exists(), "no hook command may be spawned"
        records = [r for r in caplog.records if r.name == "spctr.hooks"]
        assert len(records) == 1
        assert records[0].levelno == 20  # INFO
        assert "Stop" in records[0].getMessage()

    async def test_d1_r2_other_unserialisable_shapes_logged_never_raises(
        self, caplog, tmp_path
    ):
        """D1-r2: the other non-serialisable shapes in the table —
        datetime (second TypeError shape) and a ValueError-shaped payload
        (a default serializer that raises ValueError for the value) —
        are each logged to spctr.hooks, never raised, nothing spawned."""
        caplog.set_level("INFO", logger="spctr.hooks")
        marker_a = tmp_path / "a"
        marker_b = tmp_path / "b"

        # TypeError-shaped (datetime) payload.
        hooks = [HookConfig(command=f"touch {shlex.quote(str(marker_a))}")]
        await run_hooks(
            hooks, "Stop",
            {"session_id": "f1", "meta": datetime.datetime.now()},
            interface=None,
        )
        assert not marker_a.exists()
        assert "Stop" in caplog.text

        # ValueError-shaped payload: the serializer itself raises
        # ValueError for an unserialisable value — exercised via a
        # wrapper around json.dumps that forwards the real one.
        def _value_error_dumps(p, *a, **kw):
            kw.setdefault("default", _refuses)
            return original_dumps(p, *a, **kw)

        def _refuses(_value):
            raise ValueError("fixture: value cannot be serialised")

        caplog.clear()
        hooks_b = [HookConfig(command=f"touch {shlex.quote(str(marker_b))}")]
        import spctr.hooks as hooks_mod

        original_dumps = hooks_mod.json.dumps
        hooks_mod.json.dumps = _value_error_dumps
        try:
            await run_hooks(
                hooks_b, "Stop", {"session_id": "f1", "meta": object()},
                interface=None,
            )
        finally:
            hooks_mod.json.dumps = original_dumps
        assert not marker_b.exists()
        records = [r for r in caplog.records if r.name == "spctr.hooks"]
        assert len(records) == 1
        assert records[0].levelno == 20  # INFO
        assert "Stop" in records[0].getMessage()

    async def test_d2_r1_non_serialisable_payload_skips_whole_chain(
        self, caplog, tmp_path
    ):
        """D2-r1: with a non-serialisable payload, a two-entry chain
        spawns NOTHING — the skip precedes every entry, not just the
        first."""
        caplog.set_level("INFO", logger="spctr.hooks")
        fa, fb = tmp_path / "a", tmp_path / "b"
        hooks = [
            HookConfig(command=f"touch {shlex.quote(str(fa))}"),
            HookConfig(command=f"touch {shlex.quote(str(fb))}"),
        ]
        payload = {"session_id": "f1", "meta": object()}
        await run_hooks(hooks, "Stop", payload, interface=None)
        assert not fa.exists()
        assert not fb.exists()
        assert "Stop" in caplog.text

    async def test_d3_r1_serialisable_payload_reaches_stdin_unchanged(
        self, tmp_path
    ):
        """D3-r1: with the guard in place, the full serialisable FR 4
        payload still reaches the hook's stdin byte-identical — no
        wrapper, no key reordering, no default= coercion."""
        out_file = tmp_path / "stdin.json"
        payload = {
            "session_id": "f1",
            "hook_event_name": "Stop",
            "interface": None,
            "background_tasks": [],
            "last_assistant_message": "done",
        }
        hooks = [HookConfig(command=f"cat > {shlex.quote(str(out_file))}")]
        await run_hooks(hooks, "Stop", payload, interface=None)
        assert json.loads(out_file.read_text()) == payload

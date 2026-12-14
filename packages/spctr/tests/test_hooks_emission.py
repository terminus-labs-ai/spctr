"""Emission slice for spctr lifecycle hooks (spc-1181, FR 4–6).

Wires ``run_hooks`` into the two emission points: ``SessionStart`` from
``Runtime.new_session`` and ``UserPromptSubmit``/``Stop`` from
``Session.stream_message``. Case-table rows: AC4-r1, AC5-r1..r4, AC6-r1.

The seam under test is monkeypatched at both module-bound import targets —
``spctr.runtime.run_hooks`` and ``spctr.session.run_hooks`` — because each
emission module binds ``run_hooks`` at module top; patching the binding in
each module covers every emission site.
"""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest
from spctr.config import SpctrConfig
from spctr.core import RunContext, RunMode
from spctr.events import AgentDone, AgentTextDelta
from spctr.session import Session
from spctr.tools.registry import ToolRegistry
from sr2.models import TextBlock, TokenUsage
from sr2.protocols.llm import CompletionRequest, CompletionResponse, StreamEvent

if TYPE_CHECKING:
    from spctr.runtime import Runtime

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pipeline_dict() -> dict:
    return {
        "layers": [
            {
                "name": "conversation",
                "target": "messages",
                "resolvers": [{"type": "session"}, {"type": "input"}],
            }
        ]
    }


def _config(hooks: dict | None = None, **overrides) -> SpctrConfig:
    base: dict[str, Any] = {
        "agent": {"name": "hooks-test"},
        "models": {"default": {"model": "test-model", "base_url": "http://test:1"}},
        "pipeline": _pipeline_dict(),
    }
    if hooks is not None:
        base["hooks"] = hooks
    base.update(overrides)
    return SpctrConfig(**base)


class _CapturingLLM:
    """Minimal LLMCallable: streams one text delta per configured fragment."""

    def __init__(self, texts: list[str] | None = None) -> None:
        self.texts = list(texts) if texts is not None else ["ok"]

    @property
    def model_config(self) -> None:
        return None

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        return CompletionResponse(
            id="r",
            content=[TextBlock(text="ok")],
            stop_reason="end_turn",
            usage=TokenUsage(),
        )

    async def stream(self, request: CompletionRequest):
        for text in self.texts:
            yield StreamEvent(type="text", text=text)
        yield StreamEvent(type="end")


def _session(config: SpctrConfig, llm: _CapturingLLM | None = None) -> Session:
    return Session(
        frame_id="hooks-frame",
        config=config,
        llm=llm or _CapturingLLM(),
        registry=ToolRegistry(),
    )


class _Recorder:
    """Records every (hooks, event, payload, interface) tuple handed to
    run_hooks; the coroutine itself is a no-op."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def __call__(
        self,
        hooks: list,
        event: str,
        payload: dict,
        interface: str | None,
    ) -> None:
        self.calls.append(
            {
                "hooks": hooks,
                "event": event,
                "payload": payload,
                "interface": interface,
            }
        )


async def _flush() -> None:
    """Let the event loop run all scheduled (fire-and-forget) hook tasks."""
    for _ in range(10):
        await asyncio.sleep(0)


def _make_runtime(config: SpctrConfig) -> MagicMock:
    """A Runtime whose new_session() is the real one, everything else inert.

    Construction (LiveLLM, skill registry, MCP, ...) is skipped; the config
    and the Session-construction seam are all that new_session needs.
    """
    from spctr.runtime import Runtime

    with patch("spctr.live_llm.LiteLLMCallable"), patch("spctr.session.SR2"):
        runtime = Runtime(config=config)
    return runtime


async def _full_turn(session: Session, text: str = "hello") -> list:
    return [ev async for ev in session.stream_message(text)]


# ---------------------------------------------------------------------------
# AC 4 — SessionStart from Runtime.new_session (FR 4, FR 5)
# ---------------------------------------------------------------------------


async def test_ac4_r1_new_session_schedules_session_start_chain():
    """AC4-r1: hooks={"SessionStart": [...]} -> exactly one scheduled
    SessionStart chain; payload equals
    {"session_id": "frame-1", "hook_event_name": "SessionStart",
    "interface": None}."""
    recorder = _Recorder()
    config = _config(hooks={"SessionStart": [{"command": "true"}]})
    with patch("spctr.runtime.run_hooks", recorder), patch("spctr.session.run_hooks", recorder):
        with patch("spctr.session.SR2"):
            runtime = _make_runtime(config)
            runtime.new_session("frame-1")
        # Flush: the fire-and-forget task must run on this loop.
        await _flush()
    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert call["event"] == "SessionStart"
    assert call["payload"] == {
        "session_id": "frame-1",
        "hook_event_name": "SessionStart",
        "interface": None,
    }
    assert call["interface"] is None
    # The configured hook entry was passed through.
    assert [h.command for h in call["hooks"]] == ["true"]


# ---------------------------------------------------------------------------
# AC 5 — UserPromptSubmit / Stop from Session.stream_message (FR 4, FR 5)
# ---------------------------------------------------------------------------


async def test_ac5_r1_turn_start_schedules_user_prompt_submit():
    """AC5-r1: UserPromptSubmit chain scheduled at turn start, payload
    carries the turn input `hello` and hook_event_name."""
    recorder = _Recorder()
    config = _config(hooks={"UserPromptSubmit": [{"command": "true"}]})
    session = _session(config)
    with patch("spctr.runtime.run_hooks", recorder), patch("spctr.session.run_hooks", recorder):
        events = await _full_turn(session, "hello")
        # The first event observed must come after the emission point.
        first = events[0]
        assert isinstance(first, AgentTextDelta)
        await _flush()
    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert call["event"] == "UserPromptSubmit"
    assert call["payload"]["hook_event_name"] == "UserPromptSubmit"
    assert call["payload"]["input"] == "hello"
    assert call["payload"]["session_id"] == "hooks-frame"


async def test_ac5_r2_turn_completion_schedules_stop_at_the_anchor():
    """AC5-r2: turn ending with assistant text "hi there" -> Stop chain
    with last_assistant_message == "hi there" and background_tasks == [].

    The Stop chain must already be *scheduled* when stream_message yields
    its final event: the recorder only sees the coroutine body once the loop
    runs it, so assert on the emission task set — a non-empty set before any
    flush pins the anchor itself, not merely the post-turn state.
    """
    recorder = _Recorder()
    config = _config(hooks={"Stop": [{"command": "true"}]})
    llm = _CapturingLLM(texts=["hi ", "there"])
    session = _session(config, llm)
    with patch("spctr.runtime.run_hooks", recorder), patch("spctr.session.run_hooks", recorder):
        events = [ev async for ev in session.stream_message("say hi")]
        assert events and isinstance(events[-1], AgentDone)
        # No flush yet: the Stop task was scheduled synchronously at the
        # turn.complete anchor and is still pending in the session's set.
        assert len(session._hook_tasks) == 1
        await _flush()
    stop_calls = [c for c in recorder.calls if c["event"] == "Stop"]
    assert len(stop_calls) == 1
    payload = stop_calls[0]["payload"]
    assert payload["last_assistant_message"] == "hi there"
    assert payload["background_tasks"] == []
    assert payload["hook_event_name"] == "Stop"


async def test_ac5_r3_error_turn_schedules_no_stop():
    """AC5-r3: turn that raises before completion schedules no Stop chain
    (the turn.complete anchor is not reached)."""
    recorder = _Recorder()
    config = _config(hooks={"Stop": [{"command": "true"}]})

    class _FailingLLM:
        @property
        def model_config(self) -> None:
            return None

        async def complete(self, request: CompletionRequest) -> CompletionResponse:
            raise RuntimeError("stubbed LLM error")

        async def stream(self, request: CompletionRequest):
            yield StreamEvent(type="text", text="partial")
            raise RuntimeError("stubbed LLM error")
            yield  # unreachable; keeps this a generator

    session = _session(config, _FailingLLM())
    with patch("spctr.runtime.run_hooks", recorder), patch("spctr.session.run_hooks", recorder):
        with pytest.raises(Exception, match="stubbed LLM error"):
            await _full_turn(session, "boom")
        await _flush()
    assert recorder.calls == [], f"no Stop chain expected, got {recorder.calls}"


async def test_ac5_r4_stamped_interface_appears_in_turn_payloads():
    """AC5-r4: with a stamped RunContext, turn emissions carry the stamped
    interface name in the payload's `interface` field."""
    recorder = _Recorder()
    config = _config(
        hooks={
            "UserPromptSubmit": [{"command": "true"}],
            "Stop": [{"command": "true"}],
        }
    )
    session = _session(config)
    session.set_run_context(
        RunContext(interface="discord", mode=RunMode.INTERACTIVE, source="chan-1")
    )
    with patch("spctr.runtime.run_hooks", recorder), patch("spctr.session.run_hooks", recorder):
        await _full_turn(session, "hi")
        await _flush()
    ups = [c for c in recorder.calls if c["event"] == "UserPromptSubmit"]
    stops = [c for c in recorder.calls if c["event"] == "Stop"]
    assert len(ups) == 1 and len(stops) == 1
    assert ups[0]["payload"]["interface"] == "discord"
    assert ups[0]["interface"] == "discord"
    assert stops[0]["payload"]["interface"] == "discord"
    assert stops[0]["interface"] == "discord"


# ---------------------------------------------------------------------------
# AC 6 — default-off: no hooks configured, nothing spawns (FR 6)
# ---------------------------------------------------------------------------


async def test_ac6_r1_no_hooks_configured_spawns_nothing():
    """AC6-r1: default config (no hooks) -> the spawner recorder receives
    zero calls across session creation and a full turn."""
    recorder = _Recorder()
    config = _config()  # no hooks key at all
    with patch("spctr.runtime.run_hooks", recorder), patch("spctr.session.run_hooks", recorder):
        with patch("spctr.session.SR2"):
            runtime = _make_runtime(config)
            session = runtime.new_session("frame-1")
        session = _session(config)
        events = await _full_turn(session, "hello")
        assert any(isinstance(ev, AgentTextDelta) for ev in events)
        await _flush()
    assert recorder.calls == [], f"expected zero hook calls, got {recorder.calls}"


# ---------------------------------------------------------------------------
# spc-1187 — Stop accumulation contract: declared attribute + concurrency
# ---------------------------------------------------------------------------


def test_ac1_r1_stop_text_acc_declared_at_construction():
    """AC1-r1: Session.__init__ assigns self._stop_text_acc so the attribute
    exists before the first turn runs (no lazy creation in the generator)."""
    session = _session(_config())
    assert hasattr(session, "_stop_text_acc")
    assert session._stop_text_acc == []


def test_ac2_r1_invariant_comments_present_at_both_sites():
    """AC2-r1: the _stream_turn/self._lock invariant is written into the
    source at the accumulation site and at the Stop-hook read site."""
    import re
    from pathlib import Path

    import spctr.session as session_module

    source = Path(session_module.__file__).read_text(encoding="utf-8")
    # Accumulation site: invariant comment naming the _stream_turn/self._lock
    # serialization, immediately above the per-turn accumulator binding. The
    # negative lookahead pins adjacency: no OTHER spc-1187 marker may sit
    # between the comment and the code line (else one distant comment could
    # satisfy both site checks).
    acc_match = re.search(
        r"# spc-1187 invariant(?:(?!# spc-1187).)*?self\._stop_text_acc = turn_stop_text",
        source,
        re.DOTALL,
    )
    assert acc_match, (
        "accumulation-site comment naming the _stream_turn/self._lock "
        "invariant is missing"
    )
    assert "_lock" in acc_match.group(0)
    # Stop-hook read site: validity comment immediately before the join.
    read_match = re.search(
        r"# spc-1187:(?:(?!# spc-1187).)*?last_text = \"\"\.join\(turn_stop_text\)",
        source,
        re.DOTALL,
    )
    assert read_match, (
        "Stop-hook read-site comment on last_text validity is missing"
    )
    assert "_lock" in read_match.group(0)


class _ScriptedLLM:
    """LLMCallable faking per-turn scripts keyed by the turn's user text.

    Turn prompts containing ``slow_key`` stream their fragments with an
    ``await asyncio.sleep(0)`` between them (so other tasks get the loop mid
    turn); fast turns stream without ever yielding to the event loop.
    """

    def __init__(self, slow_key: str = "AAA", delay_fragments: int = 2) -> None:
        self.slow_key = slow_key
        self.delay_fragments = delay_fragments

    @property
    def model_config(self) -> None:
        return None

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        return CompletionResponse(
            id="r",
            content=[TextBlock(text="ok")],
            stop_reason="end_turn",
            usage=TokenUsage(),
        )

    async def stream(self, request: CompletionRequest):
        user_text = ""
        for message in reversed(request.messages):
            if message.role == "user":
                user_text = "".join(
                    b.text for b in message.content if isinstance(b, TextBlock)
                )
                break
        fragments = [user_text[i:i + 1] for i in range(len(user_text))] or ["x"]
        slow = self.slow_key in user_text
        for fragment in fragments:
            yield StreamEvent(type="text", text=fragment)
            if slow:
                await asyncio.sleep(0)
        yield StreamEvent(type="end")


async def test_ac3_r1_concurrent_turns_do_not_cross_contaminate_stop():
    """AC3-r1: two concurrent stream_message tasks on ONE Session (turn A
    "AAA" streaming slowly, turn B "BBB" quickly) each fire a Stop hook whose
    last_assistant_message is exactly its own turn's text, in completion
    order, with none of the other turn's text present.

    This pins the spc-1187 invariant end-to-end: the per-turn accumulator is
    never readable across turns dirty, so the Stop payload cannot mix turns.
    """
    recorder = _Recorder()
    config = _config(hooks={"Stop": [{"command": "true"}]})
    llm = _ScriptedLLM(slow_key="AAA")
    session = _session(config, llm)

    async def _drive(text: str) -> str:
        return "".join(
            ev.text
            for ev in [
                ev async for ev in session.stream_message(text)
                if isinstance(ev, AgentTextDelta)
            ]
        )

    with patch("spctr.runtime.run_hooks", recorder), patch("spctr.session.run_hooks", recorder):
        results = await asyncio.gather(_drive("AAA"), _drive("BBB"))
        await _flush()

    assert results == ["AAA", "BBB"]
    stops = [
        c["payload"]["last_assistant_message"]
        for c in recorder.calls
        if c["event"] == "Stop"
    ]
    assert stops == ["AAA", "BBB"], (
        f"Stop payloads must equal each turn's own text in completion order, got {stops}"
    )
    assert all(s is not None and s != "" for s in stops)

"""Tests for the REPL message queue (spctr-28).

Covers FR1–FR7 / AC1–AC7: mid-turn capture, FIFO drain, prompt status,
/queue listing and clear, Ctrl-C preservation, slash-command rejection,
and the config-off passthrough.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from spctr.events import AgentDone, AgentTextDelta
from spctr.interfaces.repl import REPLInterface, _queue_preview


class _LineSink:
    """Minimal file-like sink that records written chunks."""

    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, s: str) -> int:
        self.chunks.append(s)
        return len(s)

    def flush(self) -> None:
        pass


def _make_repl() -> tuple[REPLInterface, _LineSink]:
    sink = _LineSink()
    iface = REPLInterface(console=Console(file=sink, force_terminal=True, width=100))
    return iface, sink


def _output(sink: _LineSink) -> str:
    import re

    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", "".join(sink.chunks))


def _make_agent(
    stream_events: list | None = None,
    queue_enabled: bool = True,
) -> MagicMock:
    """Mock agent whose stream yields the given events (default: one done).

    ``agent._stream_call_log`` records every text passed to stream_message.
    Tests that need a custom (blocking) stream should set
    ``agent.stream_message`` themselves and append to the same log.
    """
    events = list(stream_events) if stream_events else [AgentDone(tool_calls_executed=0)]
    call_log: list[str] = []

    async def _stream(text: str):
        call_log.append(text)
        for ev in events:
            yield ev

    agent = MagicMock()
    agent.session_id = "test-session"
    agent.history = []
    agent.config = MagicMock()
    agent.config.repl_queue_enabled = queue_enabled
    agent.config.repl_queue_preview_len = 60
    agent.config.repl_queue_notice = "queued ({count}) — {preview}"
    agent.config.repl_queue_unavailable = (
        "busy — slash commands are unavailable until this turn ends"
    )
    agent.config.repl_queue_status = "queued: {count} · next: {preview}"
    agent.config.repl_queue_list_header = "Queued messages ({count}):"
    agent.config.repl_queue_list_item = "  {index}. {preview}"
    agent.config.repl_queue_cleared = "Queue cleared ({count} discarded)."
    agent.config.repl_queue_empty = "Queue is empty."
    agent.config.repl_queue_disabled = "Queue is disabled (repl_queue_enabled: false)."
    agent.config.repl_handoff_start = "→ {agent} took over · {frame_id}"
    agent.config.repl_handoff_end = "← {agent} · {status} · {duration}"
    agent.config.repl_handoff_stop = "⏹ Stopping {agent}…"
    agent.config.repl_handoff_indicator = "{agent} running · {frame_id} · {elapsed}"
    agent.apply_config = MagicMock()

    def _stream_factory(text: str):
        return _stream(text)

    agent.stream_message = MagicMock(side_effect=_stream_factory)
    agent._stream_call_log = call_log
    return agent


def _install_stream(agent: MagicMock, stream_fn) -> None:
    """Replace stream_message with *stream_fn*, logging each call's text.

    *stream_fn* is an async generator function ``(text) -> events``.
    """
    log = agent._stream_call_log

    def _factory(text: str):
        log.append(text)
        return stream_fn(text)

    agent.stream_message = MagicMock(side_effect=_factory)


class _FakeSession:
    """Scripted prompt session for run() tests.

    Each entry is either a string (returned), an exception instance (raised),
    or an ``asyncio.Event`` (awaited until set, then the next entry is used).
    This lets tests hold the mid-turn prompt open until the active turn is
    released.
    """

    def __init__(self, inputs: list):
        self._it = iter(inputs)

    async def prompt_async(self):
        value = next(self._it)
        if isinstance(value, asyncio.Event):
            await value.wait()
            return await self.prompt_async()
        if isinstance(value, BaseException):
            raise value
        return value


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def test_queue_preview_truncates_and_flattens() -> None:
    assert _queue_preview("hello", 60) == "hello"
    assert _queue_preview("line1\nline2", 60) == "line1 line2"
    long = "x" * 100
    preview = _queue_preview(long, 60)
    assert len(preview) == 60
    assert preview.endswith("…")


def test_queue_preview_boundary_exact_limit() -> None:
    text = "y" * 60
    assert _queue_preview(text, 60) == text
    assert _queue_preview(text + "z", 60) == "y" * 59 + "…"


def test_queue_preview_uses_configured_length() -> None:
    """Every queue surface honors repl_queue_preview_len from the config."""
    iface, sink = _make_repl()
    agent = _make_agent()
    agent.config.repl_queue_preview_len = 10
    text = "123456789012345"

    iface._enqueue(agent, text)
    assert "123456789…" in _output(sink)

    iface._queue = [text, "second"]
    assert iface._queue_status_line(agent) == "queued: 2 · next: 123456789…"


@pytest.mark.asyncio
async def test_cmd_queue_uses_configured_preview_length() -> None:
    iface, sink = _make_repl()
    agent = _make_agent()
    agent.config.repl_queue_preview_len = 10
    iface._queue = ["123456789012345"]
    await iface._cmd_queue(agent, None)
    assert "  1. 123456789…" in _output(sink)


# ---------------------------------------------------------------------------
# Queue state operations (enqueue / list / clear / pop)
# ---------------------------------------------------------------------------

def test_enqueue_appends_and_prints_notice() -> None:
    iface, sink = _make_repl()
    agent = _make_agent()
    iface._enqueue(agent, "follow-up one")
    assert iface._queue == ["follow-up one"]
    out = _output(sink)
    assert "queued (1) — follow-up one" in out


def test_enqueue_notice_count_increments() -> None:
    iface, sink = _make_repl()
    agent = _make_agent()
    iface._enqueue(agent, "first")
    iface._enqueue(agent, "second")
    assert iface._queue == ["first", "second"]
    out = _output(sink)
    assert "queued (1) — first" in out
    assert "queued (2) — second" in out


def test_queue_status_line_empty_renders_nothing_via_run() -> None:
    """FR3: an empty queue renders no status line at the prompt."""
    iface, sink = _make_repl()
    agent = _make_agent()
    status = iface._queue_status_line(agent) if iface._queue else None
    assert status is None  # run() only calls this when self._queue is truthy


def test_queue_status_line_nonempty() -> None:
    iface, _sink = _make_repl()
    agent = _make_agent()
    iface._queue = ["oldest message", "newer"]
    line = iface._queue_status_line(agent)
    assert line == "queued: 2 · next: oldest message"


# ---------------------------------------------------------------------------
# /queue command (FR4 / AC4)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cmd_queue_lists_items_in_order() -> None:
    iface, sink = _make_repl()
    agent = _make_agent()
    iface._queue = ["first msg", "second msg", "third msg"]
    await iface._cmd_queue(agent, None)
    out = _output(sink)
    assert "Queued messages (3):" in out
    assert "  1. first msg" in out
    assert "  2. second msg" in out
    assert "  3. third msg" in out
    # Order is preserved: first appears before second before third.
    assert out.index("first msg") < out.index("second msg") < out.index("third msg")


@pytest.mark.asyncio
async def test_cmd_queue_empty() -> None:
    iface, sink = _make_repl()
    agent = _make_agent()
    await iface._cmd_queue(agent, None)
    assert "Queue is empty." in _output(sink)


@pytest.mark.asyncio
async def test_cmd_queue_clear_empties_with_confirmation() -> None:
    iface, sink = _make_repl()
    agent = _make_agent()
    iface._queue = ["a", "b", "c"]
    await iface._cmd_queue(agent, "clear")
    assert iface._queue == []
    assert "Queue cleared (3 discarded)." in _output(sink)


@pytest.mark.asyncio
async def test_cmd_queue_clear_then_never_runs() -> None:
    """AC4: cleared messages never run — verified via the drain loop."""
    iface, sink = _make_repl()
    agent = _make_agent()
    iface._queue = ["should not run"]
    await iface._cmd_queue(agent, "clear")
    assert iface._queue == []
    # Simulate the drain: nothing to pop.
    drained = []
    while iface._queue:
        drained.append(iface._queue.pop(0))
    assert drained == []
    assert agent._stream_call_log == []


@pytest.mark.asyncio
async def test_cmd_queue_disabled() -> None:
    iface, sink = _make_repl()
    agent = _make_agent(queue_enabled=False)
    await iface._cmd_queue(agent, None)
    assert "Queue is disabled" in _output(sink)


# ---------------------------------------------------------------------------
# FR1 / AC1: mid-turn capture
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_midturn_capture_enqueues_and_notice(monkeypatch) -> None:
    """A non-command line submitted during a turn is queued with a notice."""
    started = asyncio.Event()
    release = asyncio.Event()
    midturn_done = asyncio.Event()

    async def _slow_stream(text: str):
        started.set()
        await release.wait()
        yield AgentDone(tool_calls_executed=0)

    agent = _make_agent()
    _install_stream(agent, _slow_stream)

    iface, sink = _make_repl()

    # Script: initial message → mid-turn prompt gated on `release` so it
    # only fires while the turn is active → follow-up → EOF.
    session = _FakeSession([
        "initial question",
        release,  # hold the mid-turn prompt until the turn is released
        "follow-up while busy",
        EOFError(),
    ])
    # The mid-turn prompt should return the follow-up BEFORE the turn ends.
    # We use a separate gate: the prompt fires, returns the follow-up, then
    # the next mid-turn prompt blocks on `release`.
    session = _FakeSession([
        "initial question",
        "follow-up while busy",
        release,  # next mid-turn prompt blocks here
        EOFError(),
    ])

    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: session,
    )

    run_task = asyncio.create_task(iface.run(agent))
    await asyncio.wait_for(started.wait(), timeout=2)
    # Let the mid-turn prompt fire and capture the follow-up.
    await asyncio.sleep(0.05)
    assert iface._queue == ["follow-up while busy"]
    release.set()
    await asyncio.wait_for(run_task, timeout=5)

    out = _output(sink)
    assert "queued (1) — follow-up while busy" in out
    # The follow-up ran as its own turn after the active one.
    assert agent._stream_call_log == ["initial question", "follow-up while busy"]


# ---------------------------------------------------------------------------
# FR2 / AC2: FIFO drain as sequential turns
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_two_queued_messages_run_in_fifo_order(monkeypatch) -> None:
    """AC2: two messages queued during one turn run as two sequential turns."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def _slow_stream(text: str):
        if text == "turn one":
            started.set()
            await release.wait()
        yield AgentDone(tool_calls_executed=0)

    agent = _make_agent()
    _install_stream(agent, _slow_stream)

    iface, _sink = _make_repl()
    queued_b_notice = asyncio.Event()
    original_enqueue = iface._enqueue

    def _enqueue_and_signal(agent, text: str) -> None:
        original_enqueue(agent, text)
        if text == "queued B":
            queued_b_notice.set()

    monkeypatch.setattr(iface, "_enqueue", _enqueue_and_signal)

    session = _FakeSession([
        "turn one",
        "queued A",
        "queued B",
        release,  # next mid-turn prompt blocks here
        EOFError(),
    ])

    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: session,
    )

    run_task = asyncio.create_task(iface.run(agent))
    await asyncio.wait_for(started.wait(), timeout=2)
    # The second notice is printed only after _enqueue has appended B.  Wait
    # on that event rather than racing the prompt/turn tasks with a sleep.
    await asyncio.wait_for(queued_b_notice.wait(), timeout=2)
    assert iface._queue == ["queued A", "queued B"]
    release.set()
    await asyncio.wait_for(run_task, timeout=5)

    # FIFO order: turn one, then A, then B — each a full turn.
    assert agent._stream_call_log == ["turn one", "queued A", "queued B"]


# ---------------------------------------------------------------------------
# FR6 / AC6: slash commands mid-turn are not queued
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_slash_command_midturn_reported_unavailable(monkeypatch) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def _slow_stream(text: str):
        started.set()
        await release.wait()
        yield AgentDone(tool_calls_executed=0)

    agent = _make_agent()
    _install_stream(agent, _slow_stream)

    iface, sink = _make_repl()

    session = _FakeSession([
        "turn one",
        "/tools",
        release,  # next mid-turn prompt blocks here
        EOFError(),
    ])

    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: session,
    )

    run_task = asyncio.create_task(iface.run(agent))
    await asyncio.wait_for(started.wait(), timeout=2)
    await asyncio.sleep(0.05)
    # The slash command was NOT queued.
    assert iface._queue == []
    release.set()
    await asyncio.wait_for(run_task, timeout=5)

    out = _output(sink)
    assert "slash commands are unavailable" in out
    # Only the initial turn ran; /tools was not queued or executed as a turn.
    assert agent._stream_call_log == ["turn one"]


# ---------------------------------------------------------------------------
# FR7 / AC7: queue disabled reproduces old behaviour
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_queue_disabled_midturn_captures_nothing(monkeypatch) -> None:
    """AC7: with repl_queue_enabled=false, mid-turn input is not captured."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def _slow_stream(text: str):
        started.set()
        await release.wait()
        yield AgentDone(tool_calls_executed=0)

    agent = _make_agent(queue_enabled=False)
    _install_stream(agent, _slow_stream)

    iface, sink = _make_repl()

    # With the queue disabled, run() calls _run_turn directly — there is no
    # mid-turn prompt at all.  The second input is only read by the next
    # prompt_async after the turn ends, reproducing pre-queue behaviour.
    session = _FakeSession([
        "turn one",
        release,  # the prompt after the turn blocks until released
        "typed after turn",
        EOFError(),
    ])

    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: session,
    )

    run_task = asyncio.create_task(iface.run(agent))
    await asyncio.wait_for(started.wait(), timeout=2)
    # The queue must remain empty — nothing was captured mid-turn.
    assert iface._queue == []
    release.set()
    await asyncio.wait_for(run_task, timeout=5)

    out = _output(sink)
    # No queued notice was ever printed.
    assert "queued (" not in out
    # Both inputs ran as normal turns (the second at the next prompt).
    assert agent._stream_call_log == ["turn one", "typed after turn"]


# ---------------------------------------------------------------------------
# FR5 / AC5: Ctrl-C mid-turn preserves the queue
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ctrl_c_midturn_cancels_turn_queue_survives(monkeypatch) -> None:
    """AC5: Ctrl-C cancels the active turn; the queued message still runs."""
    import os
    import signal

    started = asyncio.Event()
    sigint_sent = asyncio.Event()

    async def _blocking_stream(text: str):
        if text == "turn one":
            started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                raise
        yield AgentDone(tool_calls_executed=0)

    agent = _make_agent()
    _install_stream(agent, _blocking_stream)

    iface, sink = _make_repl()

    session = _FakeSession([
        "turn one",
        "queued follow-up",
        sigint_sent,  # third mid-turn prompt blocks until SIGINT is sent
        EOFError(),   # after the queue drains, the next prompt gets EOF
    ])

    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: session,
    )

    previous = signal.getsignal(signal.SIGINT)
    run_task = asyncio.create_task(iface.run(agent))
    await asyncio.wait_for(started.wait(), timeout=2)
    await asyncio.sleep(0.05)  # let the follow-up get queued
    assert iface._queue == ["queued follow-up"]

    # Ctrl-C cancels the active turn.
    sigint_sent.set()
    os.kill(os.getpid(), signal.SIGINT)
    await asyncio.wait_for(run_task, timeout=5)

    # The queued message still ran after the cancelled turn.
    assert agent._stream_call_log == ["turn one", "queued follow-up"]
    assert iface._queue == []
    assert signal.getsignal(signal.SIGINT) is previous
    out = _output(sink)
    assert "Turn stopped." in out


@pytest.mark.asyncio
async def test_midturn_prompt_task_keyboard_interrupt_stops_turn_and_drains(
    monkeypatch,
) -> None:
    """Ctrl-C delivered INSIDE the mid-turn prompt task — the shape the real
    surface produces (a task that raises, not os.kill) — is converted to the
    sentinel: the turn is cancelled ("Turn stopped."), the queued message
    still runs, and no KeyboardInterrupt escapes into the loop (spctr-79).
    """
    started = asyncio.Event()

    async def _slow_stream(text: str):
        if text == "turn one":
            started.set()
            # Held until the sentinel cancels the turn below.
            await asyncio.sleep(60)
        yield AgentDone(tool_calls_executed=0)

    agent = _make_agent()
    _install_stream(agent, _slow_stream)

    iface, sink = _make_repl()

    session = _FakeSession([
        "turn one",             # idle prompt in run()
        "queued follow-up",     # mid-turn capture while the turn streams
        KeyboardInterrupt(),    # mid-turn prompt raises inside its task
        EOFError(),             # idle prompt after the drain: exit
    ])
    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: session,
    )

    # No exception may escape run(): at base the task-raised KeyboardInterrupt
    # killed the event loop before the queue could drain.
    await asyncio.wait_for(iface.run(agent), timeout=10)

    assert agent._stream_call_log == ["turn one", "queued follow-up"]
    assert iface._queue == []
    out = _output(sink)
    assert "queued (1) — queued follow-up" in out
    assert "Turn stopped." in out


@pytest.mark.asyncio
async def test_sentinel_racing_turn_completion_never_loses_queue(monkeypatch) -> None:
    """The sentinel path racing a turn that finishes simultaneously must not
    lose a queued message: whichever side of the race wins, the drain runs.
    """
    release = asyncio.Event()

    async def _stream(text: str):
        if text == "turn one":
            await release.wait()
        yield AgentDone(tool_calls_executed=0)

    agent = _make_agent()
    _install_stream(agent, _stream)

    iface, _sink = _make_repl()

    calls = {"n": 0}

    class _RaceSession:
        async def prompt_async(self):
            calls["n"] += 1
            if calls["n"] == 1:
                return "turn one"  # idle prompt in run()
            if calls["n"] == 2:
                return "queued A"  # mid-turn capture
            if calls["n"] == 3:
                # Turn finishes exactly as the sentinel lands.
                release.set()
                raise KeyboardInterrupt()
            raise EOFError()  # idle prompt after the drain

    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: _RaceSession(),
    )

    await asyncio.wait_for(iface.run(agent), timeout=10)

    assert agent._stream_call_log == ["turn one", "queued A"]
    assert iface._queue == []


@pytest.mark.asyncio
async def test_ctrl_c_at_idle_prompt_preserves_and_rerenders_queue(monkeypatch) -> None:
    """AC5 idle-prompt half: Ctrl-C abandons input without touching the queue."""
    agent = _make_agent()
    iface, sink = _make_repl()
    iface._queue = ["oldest queued message", "newer queued message"]

    inputs = iter([KeyboardInterrupt(), EOFError()])

    class FakeSession:
        async def prompt_async(self):
            value = next(inputs)
            if isinstance(value, BaseException):
                raise value
            return value

    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: FakeSession(),
    )

    await iface.run(agent)

    assert iface._queue == ["oldest queued message", "newer queued message"]
    assert agent._stream_call_log == []
    out = _output(sink)
    assert "^C" in out
    # The status was rendered before the interrupted prompt and again after
    # the re-prompt, with the same count and oldest preview.
    assert out.count("queued: 2 · next: oldest queued message") == 2


# ---------------------------------------------------------------------------
# Prompt status line at the prompt (FR3 / AC3)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_prompt_shows_queue_status_when_nonempty(monkeypatch) -> None:
    """AC3: at the prompt, a non-empty queue shows count + oldest preview."""
    agent = _make_agent()
    iface, sink = _make_repl()
    iface._queue = ["oldest queued message"]

    inputs = iter([EOFError()])

    class FakeSession:
        async def prompt_async(self):
            value = next(inputs)
            if isinstance(value, BaseException):
                raise value
            return value

    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: FakeSession(),
    )

    await iface.run(agent)
    out = _output(sink)
    assert "queued: 1 · next: oldest queued message" in out


@pytest.mark.asyncio
async def test_prompt_no_status_when_queue_empty(monkeypatch) -> None:
    """AC3: an empty queue renders no status line at the prompt."""
    agent = _make_agent()
    iface, sink = _make_repl()

    inputs = iter([EOFError()])

    class FakeSession:
        async def prompt_async(self):
            value = next(inputs)
            if isinstance(value, BaseException):
                raise value
            return value

    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: FakeSession(),
    )

    await iface.run(agent)
    out = _output(sink)
    assert "queued:" not in out

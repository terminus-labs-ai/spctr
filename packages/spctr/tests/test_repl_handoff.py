"""REPL rendering and Ctrl-C behavior for active handoffs."""

from __future__ import annotations

import asyncio
import os
import re
import signal
from types import SimpleNamespace

import pytest
from rich.console import Console

from spctr.config import SpctrConfig, load_config
from spctr.events import (
    AgentDone,
    AgentHandoffEnd,
    AgentHandoffStart,
    AgentTextDelta,
    AgentToolResult,
    AgentToolStart,
)
from spctr.interfaces.repl import REPLInterface
from spctr.session import HandoffHandle


class _Sink:
    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, text: str) -> int:
        self.chunks.append(text)
        return len(text)

    def flush(self) -> None:
        pass


def _config(**overrides: str) -> SpctrConfig:
    return SpctrConfig.model_validate({
        "agent": {"name": "caller"},
        "models": {"default": {"model": "test", "base_url": "http://test"}},
        "pipeline": {"layers": []},
        **overrides,
    })


def _interface() -> tuple[REPLInterface, _Sink]:
    sink = _Sink()
    return REPLInterface(Console(file=sink, force_terminal=True, width=100)), sink


def _interface_at(clock) -> tuple[REPLInterface, _Sink]:
    """An interface whose monotonic clock is *clock* (the elapsed seam)."""
    sink = _Sink()
    return (
        REPLInterface(
            Console(file=sink, force_terminal=True, width=100), clock=clock
        ),
        sink,
    )


def _output(sink: _Sink) -> str:
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", "".join(sink.chunks))


class _EventAgent:
    def __init__(self, events, config: SpctrConfig | None = None) -> None:
        self.events = events
        self.config = config or _config()
        self.session_id = "caller-frame"
        self.history = []
        self._session = SimpleNamespace(active_handoff=None)

    async def stream_message(self, text):
        for event in self.events:
            yield event


@pytest.mark.asyncio
async def test_handoff_stream_renders_takeover_events_return_and_footer_in_order():
    agent = _EventAgent([
        AgentHandoffStart(frame_id="fid", agent="role-c"),
        AgentTextDelta(text="hi", frame_id="fid"),
        AgentToolStart(name="terminal", frame_id="fid"),
        AgentToolResult(name="terminal", frame_id="fid"),
        AgentHandoffEnd(
            frame_id="fid", agent="role-c", status="done", duration_s=1412.3
        ),
        AgentDone(tool_calls_executed=1),
    ])
    interface, sink = _interface()

    await interface._stream_turn(agent, "delegate")

    output = _output(sink)
    expected = [
        "→ role-c took over · fid",
        "hi",
        "⚙ terminal",
        "✓ terminal done",
        "← role-c · DONE · 23m 32s",
    ]
    positions = [output.index(value) for value in expected]
    assert positions == sorted(positions)
    # spctr-43 appends ` · ended <YYYY-MM-DD HH:MM>` before the closing
    # dash; pin every shipped segment up through the tok estimate.
    assert re.search(
        r"— caller · session caller-f · 0 msgs · 1 tools · ~0 tok est\.", output
    )


@pytest.mark.asyncio
async def test_handoff_cancelled_return_uses_uppercase_status_and_duration():
    agent = _EventAgent([
        AgentHandoffStart(frame_id="fid", agent="role-c"),
        AgentHandoffEnd(
            frame_id="fid", agent="role-c", status="cancelled", duration_s=41
        ),
        AgentDone(),
    ])
    interface, sink = _interface()

    await interface._stream_turn(agent, "delegate")

    assert "← role-c · CANCELLED · 0m 41s" in _output(sink)


async def _cancel_active_handoff(config: SpctrConfig) -> tuple[str, int]:
    release = asyncio.Event()
    started = asyncio.Event()
    calls = 0
    session = SimpleNamespace(active_handoff=None)

    def cancel() -> None:
        nonlocal calls
        calls += 1
        session.active_handoff = None
        release.set()

    class Agent(_EventAgent):
        async def stream_message(self, text):
            started.set()
            await release.wait()
            yield AgentDone()

    agent = Agent([], config)
    agent._session = session
    session.active_handoff = HandoffHandle("fid", "role-c", 0.0, cancel)
    interface, sink = _interface()
    turn = asyncio.create_task(interface._run_turn(agent, "delegate"))
    await asyncio.wait_for(started.wait(), timeout=2)
    os.kill(os.getpid(), signal.SIGINT)
    await asyncio.wait_for(turn, timeout=2)
    return _output(sink), calls


@pytest.mark.asyncio
async def test_first_ctrl_c_cancels_only_active_handoff_and_turn_completes():
    output, calls = await _cancel_active_handoff(_config())

    assert calls == 1
    assert "⏹ Stopping role-c…" in output
    assert "Turn stopped." not in output
    assert "— caller · session caller-f" in output


@pytest.mark.asyncio
async def test_yaml_overrides_all_handoff_templates_and_defaults_remain(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        """agent: {name: caller}
models:
  default: {model: test, base_url: http://test}
pipeline: {layers: []}
repl_handoff_start: "START {agent} {frame_id}"
repl_handoff_end: "END {agent} {status} {duration}"
repl_handoff_stop: "STOP {agent}"
repl_handoff_indicator: "RUN {agent} {frame_id} {elapsed}"
""",
        encoding="utf-8",
    )
    config = load_config(path)
    defaults = _config()
    assert defaults.repl_handoff_start == "→ {agent} took over · {frame_id}"
    assert defaults.repl_handoff_end == "← {agent} · {status} · {duration}"
    assert defaults.repl_handoff_stop == "⏹ Stopping {agent}…"
    assert defaults.repl_handoff_indicator == (
        "{agent} running · {frame_id} · {elapsed}"
    )

    agent = _EventAgent([
        AgentHandoffStart(frame_id="fid", agent="role-c"),
        AgentHandoffEnd(
            frame_id="fid", agent="role-c", status="done", duration_s=61
        ),
        AgentDone(),
    ], config)
    interface, sink = _interface()
    await interface._stream_turn(agent, "delegate")
    output = _output(sink)
    assert "START role-c fid" in output
    assert "END role-c DONE 1m 1s" in output

    stop_output, calls = await _cancel_active_handoff(config)
    assert calls == 1
    assert "STOP role-c" in stop_output



# ---------------------------------------------------------------------------
# spctr-44 — persistent running-handoff indicator in the live frame
# ---------------------------------------------------------------------------


async def _drive_indicator_turn(
    script: list[tuple[float, object]],
    config: SpctrConfig | None = None,
) -> tuple[list[str], str]:
    """Stream a scripted turn against an injected monotonic clock.

    Each ``(at, event)`` step moves the fake clock to *at* immediately
    before yielding the event — the interface samples the same clock when
    the handoff starts and at every frame render — then parks briefly so
    Rich's ``Live`` refresh thread redraws the current frame.  Returns
    (live-region write payloads in order, full plain output).
    """
    clock = [0.0]

    class ClockScriptedAgent(_EventAgent):
        async def stream_message(self, text):
            for at, event in self.events:
                clock[0] = at
                yield event
                deadline = asyncio.get_running_loop().time() + 0.08
                while True:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        break
                    await asyncio.sleep(remaining)

    agent = ClockScriptedAgent(script, config)
    interface, sink = _interface_at(lambda: clock[0])
    await interface._stream_turn(agent, "delegate")
    frames = [
        chunk
        for chunk in sink.chunks
        # Scrollback prints move the cursor down; live-region frames never do.
        if "\x1b[1B" not in chunk
        and re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", chunk).strip()
    ]
    return frames, _output(sink)


@pytest.mark.asyncio
async def test_indicator_persists_in_frame_and_clears_on_return():
    """AC1-r1: the takeover line stays one-shot, the running-handoff line
    is drawn into the live frame for the duration, and after the turn no
    indicator text remains anywhere (the transient frame erases itself;
    the return line prints as today)."""
    frames, output = await _drive_indicator_turn([
        (0.0, AgentHandoffStart(frame_id="fid", agent="role-c")),
        (0.0, AgentToolStart(name="read", frame_id="fid")),
        (0.0, AgentToolResult(name="read", frame_id="fid")),
        (0.0, AgentHandoffEnd(
            frame_id="fid", agent="role-c", status="done", duration_s=1412.3
        )),
        (0.0, AgentDone()),
    ])
    assert output.count("→ role-c took over · fid") == 1  # one-shot, as today
    assert "← role-c · DONE · 23m 32s" in output         # return line, as today
    # The indicator is drawn into the live frame while the handoff runs.
    drawn = [f for f in frames if "role-c running · fid · " in f]
    assert drawn, "no live frame showed the running-handoff indicator"
    # Persistence: every live draw *between* the takeover and the return
    # shows the indicator — the failure this bead exists for is the line
    # vanishing from view while the handoff still runs.
    first = frames.index(drawn[0])
    last_returned = next(
        i for i, f in enumerate(frames) if "← role-c · DONE" in f
    )
    window = frames[first:last_returned]
    assert all("role-c running · fid · " in f for f in window), (
        "a frame during the running handoff lost the indicator"
    )
    # And it stays out of scrollback: every chunk of the plain output that
    # is not a live-region frame carries no indicator text.
    plain_frames = {re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", f) for f in frames}
    scrollback = output
    for plain in plain_frames:
        scrollback = scrollback.replace(plain, "")
    assert "role-c running" not in scrollback
    # Ordering: the one-shot takeover line precedes the first indicator draw.
    assert frames.index(next(f for f in frames if "took over" in f)) < frames.index(
        drawn[0]
    )


@pytest.mark.asyncio
async def test_indicator_elapsed_advances_across_forwarded_events():
    """AC1-r2: elapsed is rendered from the interface clock at draw time.

    The handoff starts at 0s; the injected clock moves to 90s before the
    next forwarded event, so the frame drawn then must read ``1m 30s`` —
    never the frozen ``0m 0s`` the frame was showing a moment before.
    Pins the ``{m}m {s}s`` convention exactly.
    """
    frames, _output_text = await _drive_indicator_turn([
        (0.0, AgentHandoffStart(frame_id="fid", agent="role-c")),
        (90.0, AgentToolStart(name="read", frame_id="fid")),
        (90.0, AgentHandoffEnd(
            frame_id="fid", agent="role-c", status="done", duration_s=90.0
        )),
        (90.0, AgentDone()),
    ])
    strings = set()
    for f in frames:
        strings.update(re.findall(r"role-c running · fid · \d+m \d+s", f))
    assert "role-c running · fid · 1m 30s" in strings, (
        f"indicator never advanced to the clock's 1m 30s: {sorted(strings)}"
    )


@pytest.mark.asyncio
async def test_indicator_template_comes_from_config():
    """AC4-r1 (REPL): a configured indicator template drives the frame,
    and the default text is not rendered."""
    config = _config(repl_handoff_indicator="RUN {agent} {frame_id} {elapsed}")
    frames, output = await _drive_indicator_turn([
        (0.0, AgentHandoffStart(frame_id="fid", agent="role-c")),
        (10.0, AgentToolStart(name="read", frame_id="fid")),
        (10.0, AgentHandoffEnd(
            frame_id="fid", agent="role-c", status="done", duration_s=10.0
        )),
        (10.0, AgentDone()),
    ], config=config)
    drawn = [f for f in frames if "RUN role-c fid " in f]
    assert drawn, f"configured template never drawn: {frames[:5]!r}"
    assert "role-c running" not in output


@pytest.mark.asyncio
async def test_no_active_handoff_shows_no_indicator():
    """AC3 (REPL): an ordinary turn never shows the running-handoff line."""
    frames, output = await _drive_indicator_turn([
        (0.0, AgentTextDelta(text="hello there")),
        (0.0, AgentToolStart(name="term")),
        (0.0, AgentToolResult(name="term")),
        (0.0, AgentDone()),
    ])
    assert "hello there" in output
    assert "running" not in output
    assert not [f for f in frames if " running " in f]


@pytest.mark.asyncio
async def test_repl_handoff_keeps_state_off_the_start_event():
    """F2-r2 (spctr-59): the REPL turn loop renders the running-handoff line
    from a private state object, not by stamping ``started_at`` onto the
    ``AgentHandoffStart`` it received.  Red at base, where ``handoff = ev``
    aliased the event and the loop wrote ``handoff.started_at`` on it.
    """
    start = AgentHandoffStart(frame_id="fid", agent="role-c")
    frames, _turn_output = await _drive_indicator_turn([
        (0.0, start),
        (30.0, AgentToolStart(name="read", frame_id="fid")),
        (30.0, AgentHandoffEnd(
            frame_id="fid", agent="role-c", status="done", duration_s=30.0
        )),
        (30.0, AgentDone()),
    ])
    drawn = [f for f in frames if "role-c running · fid · 0m 30s" in f]
    assert drawn, (
        "indicator never rendered elapsed from the private state object"
    )
    assert not hasattr(start, "started_at")
    assert not hasattr(start, "tool_events")


@pytest.mark.asyncio
async def test_ordinary_turn_has_no_indicator_frame_rows():
    """F4 (spctr-59): spctr-44 AC3 made self-standing in this file.

    An ordinary turn — text and tool events, no ``AgentHandoffStart``
    anywhere — adds no running-indicator row to any live frame, and the
    committed scrollback carries none.  Byte-identity is scoped exactly
    to that finding: zero indicator bytes touch the render, checked per
    raw frame (the way the AC1 draws pin their presence) and per
    escape-stripped frame, with the streamed text proven to flow through
    those same frames so the check cannot pass vacuously.
    """
    frames, output = await _drive_indicator_turn([
        (0.0, AgentTextDelta(text="all ordinary here")),
        (0.0, AgentToolStart(name="term")),
        (0.0, AgentToolResult(name="term")),
        (0.0, AgentDone()),
    ])
    assert frames, "sanity: an ordinary turn does draw live frames"
    assert any("all ordinary here" in f for f in frames), (
        "live frames never carried the streamed text"
    )
    indicator = re.compile(r"\S+ running · \S+ · \d+m \d+s")
    for frame in frames:
        plain = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", frame)
        assert " running" not in frame
        assert " running" not in plain
        assert indicator.search(plain) is None
    # output is the fully escape-stripped render of every byte the turn
    # wrote (live frames + committed scrollback): no indicator survives.
    assert "running" not in output

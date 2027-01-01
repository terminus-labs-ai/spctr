"""REPL waiting indicator (spctr-156): submission acknowledgement (AC1-3)."""
from __future__ import annotations

import asyncio
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pyte
import pytest
from rich.console import Console
from rich.live import Live as RealLive
from spctr.config import SpctrConfig
from spctr.events import (
    AgentDone,
    AgentHandoffStart,
    AgentTextDelta,
    AgentThinkingDelta,
    AgentToolStart,
)
from spctr.interfaces import repl as repl_mod
from spctr.interfaces.repl import REPLInterface


class _Sink:
    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, text: str) -> int:
        self.chunks.append(text)
        return len(text)

    def flush(self) -> None:
        pass


def _config(**overrides) -> SpctrConfig:
    return SpctrConfig.model_validate({
        "agent": {"name": "helper"},
        "models": {"default": {"model": "test", "base_url": "http://test"}},
        "pipeline": {"layers": []},
        **overrides,
    })


def _agent(stream, config: SpctrConfig | None = None) -> MagicMock:
    agent = MagicMock()
    agent.config = config or _config()
    agent.session_id = "test-session"
    agent.history = []
    agent._session = SimpleNamespace(active_handoff=None)
    agent.apply_config = MagicMock()
    agent.stream_message = stream
    return agent


def _interface(clock=None) -> tuple[REPLInterface, _Sink]:
    sink = _Sink()
    kwargs = {} if clock is None else {"clock": clock}
    return REPLInterface(Console(file=sink, force_terminal=True, width=100), **kwargs), sink


def _plain(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)


def _record_live(monkeypatch) -> list[str]:
    frames: list[str] = []

    class RecordingLive(RealLive):
        def refresh(self) -> None:
            frames.append(str(self.get_renderable()))
            return super().refresh()

    monkeypatch.setattr("rich.live.Live", RecordingLive)
    return frames


async def _held_turn(agent, interface, started: asyncio.Event):
    task = asyncio.create_task(interface._stream_turn(agent, "hi"))
    await asyncio.wait_for(started.wait(), 2)
    return task


def test_default_template_renders_local_time_agent_and_whole_seconds(monkeypatch):
    moment = datetime(2026, 12, 29, 14, 32, 5, tzinfo=UTC)
    monkeypatch.setattr(repl_mod, "datetime", type("FixedDateTime", (datetime,), {
        "now": classmethod(lambda cls, tz=None: moment),
    }))
    line = repl_mod.render_waiting_indicator("helper", moment, 12.9)
    expected_time = moment.astimezone().strftime("%H:%M")
    assert line == f"sent {expected_time} · helper is working… 12s"


@pytest.mark.asyncio
async def test_waiting_line_shows_sent_time_agent_and_elapsed(monkeypatch):
    clock = [100.0]
    frames = _record_live(monkeypatch)
    started = asyncio.Event()
    release = asyncio.Event()

    async def stream(_text):
        started.set()
        await release.wait()
        yield AgentDone()

    interface, _sink = _interface(lambda: clock[0])
    task = await _held_turn(_agent(stream, _config()), interface, started)
    clock[0] = 112.0
    await asyncio.sleep(0.35)
    release.set()
    await asyncio.wait_for(task, 2)

    assert any(re.search(r"sent \d{2}:\d{2} · helper is working… 0s", f) for f in frames)
    assert any("helper is working… 12s" in f for f in frames), frames
    assert frames[-1] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("first_event", [
    AgentTextDelta(text="answer"),
    AgentThinkingDelta(text="thinking"),
    AgentToolStart(name="terminal"),
    AgentHandoffStart(agent="helper", frame_id="frame"),
])
async def test_first_output_replaces_waiting_line(monkeypatch, first_event):
    frames = _record_live(monkeypatch)
    started = asyncio.Event()
    release = asyncio.Event()

    async def stream(_text):
        started.set()
        await release.wait()
        yield first_event
        yield AgentDone()

    interface, _sink = _interface()
    task = await _held_turn(_agent(stream), interface, started)
    await asyncio.sleep(0.3)
    assert any("is working" in frame for frame in frames)
    release.set()
    await asyncio.wait_for(task, 2)

    waiting_indexes = [i for i, frame in enumerate(frames) if "is working" in frame]
    assert waiting_indexes
    assert all("is working" not in frame for frame in frames[waiting_indexes[-1] + 1:])
    assert "is working" not in frames[-1]


@pytest.mark.asyncio
async def test_stream_error_and_ctrl_c_remove_waiting_line(monkeypatch):
    frames = _record_live(monkeypatch)

    async def failing(_text):
        if False:
            yield AgentDone()
        raise RuntimeError("boom")

    interface, sink = _interface()
    await interface._stream_turn(_agent(failing), "hi")
    assert any("is working" in frame for frame in frames)
    assert "Stream error: boom" in _plain("".join(sink.chunks))
    assert frames[-1].find("is working") == -1

    frames.clear()
    started = asyncio.Event()

    async def blocked(_text):
        started.set()
        await asyncio.Event().wait()
        yield AgentDone()

    interface, sink = _interface()
    task = await _held_turn(_agent(blocked), interface, started)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert frames[-1].find("is working") == -1


@pytest.mark.asyncio
async def test_resize_while_waiting_keeps_one_frame_row(monkeypatch):
    frames = _record_live(monkeypatch)
    loop = asyncio.get_running_loop()
    handlers = {}
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, cb, *a: handlers.__setitem__(sig, cb))
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: None)
    started = asyncio.Event()
    release = asyncio.Event()

    async def stream(_text):
        started.set()
        await release.wait()
        yield AgentDone()

    interface, _sink = _interface()
    task = await _held_turn(_agent(stream), interface, started)
    interface.console.size = (100, 12)
    handlers[signal.SIGWINCH]()
    assert len(frames[-1].splitlines()) == 1
    release.set()
    await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_configured_template_and_queued_turn_start_time(monkeypatch):
    frames = _record_live(monkeypatch)
    clock = [50.0]
    config = _config(repl_waiting_indicator="WAIT {time} {agent} {elapsed}")
    active_release = asyncio.Event()
    queued_started = asyncio.Event()
    queued_release = asyncio.Event()

    async def active_stream(_text):
        await active_release.wait()
        yield AgentDone()

    async def queued_stream(_text):
        queued_started.set()
        await queued_release.wait()
        yield AgentDone()

    agent = _agent(active_stream, config)

    def stream_factory(text):
        return queued_stream(text) if text == "queued" else active_stream(text)

    agent.stream_message = stream_factory
    interface, _sink = _interface(lambda: clock[0])
    interface._queue = ["queued"]
    class PendingSession:
        async def prompt_async(self):
            await asyncio.Event().wait()

    task = asyncio.create_task(interface._run_turn_with_queue(
        agent, "active", PendingSession()
    ))
    await asyncio.sleep(0.05)
    clock[0] = 50.0
    active_release.set()
    await asyncio.wait_for(queued_started.wait(), 2)
    clock[0] = 62.0
    await asyncio.sleep(0.35)
    queued_release.set()
    await asyncio.wait_for(task, 2)
    assert any("WAIT " in frame and " helper 12s" in frame for frame in frames)


def _src_dir() -> str:
    import spctr
    return os.path.dirname(os.path.dirname(os.path.abspath(spctr.__file__)))


_PTY_CHILD = '''\
import asyncio, pathlib, sys, time
sys.path[:0] = {path!r}
from spctr.config import SpctrConfig
from spctr.events import AgentDone, AgentTextDelta
from spctr.interfaces.repl import REPLInterface

config = SpctrConfig.model_validate({{
    "agent": {{"name": "helper"}},
    "models": {{"default": {{"model": "test", "base_url": "http://test"}}}},
    "pipeline": {{"layers": []}},
}})
class Agent:
    config = config
    session_id = "test-session"
    history = []
    async def stream_message(self, text):
        release = pathlib.Path({release!r})
        while not release.exists():
            await asyncio.sleep(0.02)
        yield AgentTextDelta(text="answer")
        yield AgentDone()
asyncio.run(REPLInterface()._stream_turn(Agent(), "hi"))
'''


def test_pty_shows_waiting_line_before_first_event_and_erases_it():
    with tempfile.TemporaryDirectory() as directory:
        import fcntl
        release = Path(directory) / "release"
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        env = dict(os.environ, TERM="xterm-256color", COLUMNS="80", LINES="24")
        env.pop("NO_COLOR", None)
        proc = subprocess.Popen(
            [sys.executable, "-c", _PTY_CHILD.format(path=[_src_dir()], release=str(release))],
            stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True,
        )
        os.close(slave)
        chunks = []
        try:
            end = time.monotonic() + 5
            while time.monotonic() < end:
                ready, _, _ = select.select([master], [], [], 0.1)
                if ready:
                    chunks.append(os.read(master, 65536))
                screen = pyte.HistoryScreen(80, 24, history=100)
                pyte.ByteStream(screen).feed(b"".join(chunks))
                visible = "\n".join(line.rstrip() for line in screen.display)
                if "helper is working" in visible:
                    break
            else:
                pytest.fail("waiting line was not visible on a real PTY")
            assert re.search(r"sent \d{2}:\d{2} · helper is working… \d+s", visible)
            release.touch()
            proc.wait(timeout=5)
            while True:
                ready, _, _ = select.select([master], [], [], 0.1)
                if not ready:
                    break
                try:
                    chunks.append(os.read(master, 65536))
                except OSError:
                    break
        finally:
            os.close(master)
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        screen = pyte.HistoryScreen(80, 24, history=100)
        pyte.ByteStream(screen).feed(b"".join(chunks))
        final = "\n".join(
            line.rstrip()
            for line in list(screen.history.top) + list(screen.display)
        )
        assert "helper is working" not in final
        assert "answer" in final

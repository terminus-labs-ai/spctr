"""PTY test: Ctrl-C mid-turn on the REAL prompt surface (spctr-79, AC5.1).

Why a real PromptSession over a PTY: the frozen unit tests drive the queue
with ``_FakeSession`` and ``os.kill`` SIGINT, neither of which exercises the
real prompt_toolkit input path.  On a real terminal the mid-turn prompt owns
the tty in raw mode and converts Ctrl-C into a KeyboardInterrupt raised
inside its asyncio task; before spctr-79's repair that exception escaped
into the event loop and killed the process before the queue could drain
(G r2, spctr-77 probe).  Only a real prompt reproduces the delivery shape.

The child runs the production ``REPLInterface.run`` with a real
``PromptSession`` and a fake streaming agent; the parent drives the slave
side of the PTY like a human operator, following the probe's repro shape:
submit a turn, queue a follow-up while it streams, send Ctrl-C, and assert
the turn stops, the process survives, and the queued follow-up still runs.
"""
from __future__ import annotations

import fcntl
import os
import pty
import re
import select
import struct
import subprocess
import sys
import termios
import time


# The child: production REPLInterface.run + real PromptSession + fake agent.
# Braces are doubled because the template goes through .format(path=...).
_CHILD_SCRIPT = '''\
import asyncio, sys
sys.path[:0] = {path!r}

from unittest.mock import MagicMock
from rich.console import Console

from spctr.interfaces.repl import REPLInterface
from spctr.events import AgentDone, AgentTextDelta


async def main() -> None:
    agent = MagicMock()
    agent.session_id = "abcdef123456"
    agent.history = []
    agent.config.repl_queue_enabled = True
    agent.config.repl_queue_preview_len = 60
    agent.config.repl_queue_notice = "queued ({{count}}) — {{preview}}"
    agent.config.repl_queue_status = "queued: {{count}} · next: {{preview}}"
    agent.config.repl_queue_unavailable = "busy — slash commands are unavailable"
    agent.apply_config = MagicMock()

    async def stream(text):
        if text == "turn one":
            await asyncio.sleep(3.0)  # hold the turn so the follow-up queues
        yield AgentTextDelta(text="resp: " + text)
        yield AgentDone(tool_calls_executed=0)

    agent.stream_message = stream

    await asyncio.wait_for(
        REPLInterface(console=Console()).run(agent), timeout=30
    )


asyncio.run(main())
'''


def _src_dir() -> str:
    """The repo's src/ directory, so the child imports the working tree."""
    import spctr

    return os.path.dirname(os.path.dirname(os.path.abspath(spctr.__file__)))


class _PtyDriver:
    """Drive the slave side of the child's PTY like a human operator."""

    def __init__(self, master: int, proc: subprocess.Popen) -> None:
        self.master = master
        self.proc = proc
        self._ansi = re.compile(rb"\x1b\[[0-9;?]*[A-Za-z]")
        self._buf = b""

    @property
    def out(self) -> str:
        """Everything the terminal received so far, ANSI-stripped."""
        return self._ansi.sub(b"", self._buf).decode("utf-8", "replace")

    def _pump(self, dur: float = 0.1) -> None:
        end = time.monotonic() + dur
        while time.monotonic() < end and self.proc.poll() is None:
            ready, _, _ = select.select([self.master], [], [], 0.05)
            if ready:
                try:
                    data = os.read(self.master, 65536)
                except OSError:
                    return
                if data:
                    self._buf += data

    def wait_for(self, marker: str, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._pump(0.1)
            if marker in self.out:
                return
            if self.proc.poll() is not None:
                self._pump(0.3)  # drain trailing bytes
                raise AssertionError(
                    f"child exited (rc={self.proc.returncode}) before "
                    f"{marker!r} appeared:\n{self.out}"
                )
        raise AssertionError(f"timeout waiting for {marker!r}:\n{self.out}")

    def type_str(self, text: str) -> None:
        for ch in text:
            os.write(self.master, ch.encode())
            self._pump(0.03)

    def send(self, data: bytes) -> None:
        os.write(self.master, data)
        self._pump(0.1)

    def close(self) -> None:
        try:
            self.proc.kill()
        except ProcessLookupError:
            pass
        self.proc.wait(timeout=10)
        os.close(self.master)


def _spawn_child(cols: int = 100, rows: int = 30) -> tuple[int, subprocess.Popen]:
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    env = dict(os.environ, TERM="xterm-256color", COLUMNS=str(cols), LINES=str(rows))
    env.pop("NO_COLOR", None)
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD_SCRIPT.format(path=[_src_dir()])],
        stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True,
    )
    os.close(slave)
    return master, proc


def test_ctrl_c_midturn_on_real_prompt_stops_turn_and_drains_queue() -> None:
    """AC5.1 on the real surface: mid-turn Ctrl-C stops the turn, the REPL
    loop survives, and the queued follow-up still runs as a full turn."""
    master, proc = _spawn_child()
    drv = _PtyDriver(master, proc)
    try:
        drv.wait_for("spctr REPL", 30)  # boot banner
        drv.wait_for("\n>", 15)  # idle prompt rendered

        drv.type_str("turn one")
        drv.send(b"\r")
        drv.wait_for("You: turn one", 15)

        # While turn one streams, submit a follow-up: it must be captured.
        drv.type_str("follow-up")
        drv.send(b"\r")
        drv.wait_for("queued (1)", 15)

        # Ctrl-C on the mid-turn prompt (raw mode: in-task KeyboardInterrupt).
        drv.send(b"\x03")
        drv.wait_for("Turn stopped.", 15)

        # The loop survived the interrupt: the queued follow-up still runs.
        drv.wait_for("You: follow-up", 15)
        drv.wait_for("resp: follow-up", 15)

        # The idle prompt is back and answers a clean EOF: the process exits
        # normally instead of dying on an uncaught KeyboardInterrupt.
        drv.send(b"\x04")
        drv.proc.wait(timeout=30)

        out = drv.out
        assert drv.proc.returncode == 0, (
            f"child exited {drv.proc.returncode} — the loop did not survive:\n{out}"
        )
        assert "Turn stopped." in out
        assert "You: follow-up" in out
        assert "resp: follow-up" in out
        assert "KeyboardInterrupt" not in out
    finally:
        drv.close()

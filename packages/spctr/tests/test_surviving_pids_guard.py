"""Guard tests for the shared cleanup helper (spc-1081).

The spc-947 process-group cleanup tests (terminal, dispatch, test_guard,
complete_step, discord handler, handoff) all ask ``_surviving_pids`` /
``_wait_no_pids`` whether a token in their child command lines still
carries a process. Those six cleanup assertions are only worth anything
if the helper still reports a genuine survivor, so this file pins the
helper's own behavior against real processes it spawns and kills:

* AC1-r3: a marked child with a marked grandchild that is deliberately
  NOT killed is reported exactly — the fix does not weaken spc-947
  detection.
* the same pair, killed by process group, stops being reported
  (otherwise "reports exactly those survivors" would be trivially true
  of a helper that reports everything);
* a per-run token does not carry the literal of the run before it
  (spc-1081's host-wide substring collision, deterministically);
* a zombie — exited, unreaped — counts as dead;
* ``_wait_no_pids`` closes the kernel-reaper window: it returns as soon
  as the survivor list empties, and ends its wait at the timeout with a
  real survivor in hand instead of after a fixed sleep.
"""

from __future__ import annotations

import asyncio
import os
import signal
import time
from pathlib import Path

import pytest

from tests.conftest import _new_cleanup_token, _surviving_pids, _wait_no_pids

# Head of the fake child: a long-lived marked process that keeps a marked
# grandchild alive. Both stay visible in /proc until they are killed.
_CHILD_SCRIPT = (
    "import sys, time\n"
    "child = __import__('subprocess').Popen([sys.executable, '-c', "
    "'import time; time.sleep(120)', sys.argv[1]])\n"
    "print(child.pid, flush=True)\n"
    "time.sleep(120)\n"
)


async def _spawn_marked_pair(token: str) -> tuple[int, int, asyncio.subprocess.Process]:
    """Spawn a marked python child holding a marked grandchild.

    Returns (child pid, grandchild pid, child handle). The child runs in
    its own session/process group, the same idiom the production cleanup
    paths under test use.
    """
    proc = await asyncio.create_subprocess_exec(
        "python3", "-c", _CHILD_SCRIPT, token, f"{token}-grandchild",
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    assert proc.stdout is not None
    grandchild_line = await asyncio.wait_for(proc.stdout.readline(), timeout=15)
    grandchild_pid = int(grandchild_line)
    # Give both /proc entries a moment to be readable before scanning.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        marked = _surviving_pids(token)
        if proc.pid in marked and grandchild_pid in marked:
            return proc.pid, grandchild_pid, proc
        await asyncio.sleep(0.05)
    pytest.fail(
        f"marked pair never became visible: child={proc.pid} "
        f"grandchild={grandchild_pid} scan={_surviving_pids(token)}"
    )


async def _kill_group_and_reap(proc: asyncio.subprocess.Process) -> None:
    os.killpg(proc.pid, signal.SIGKILL)
    await proc.wait()


class TestSurvivorDetectionIntact:
    async def test_marked_child_and_grandchild_survive_a_scan(self) -> None:
        """AC1-r3: a marked child + marked grandchild that are NOT killed
        are both reported by the scoped check — exactly those two pids."""
        token = _new_cleanup_token("spc1081-guard", unique=str(os.getpid()))
        child_pid, grandchild_pid, proc = await _spawn_marked_pair(token)
        try:
            assert sorted(_surviving_pids(token)) == sorted([child_pid, grandchild_pid])
            # The wait helper keeps reporting them for its whole window:
            # a genuine survivor still ends the wait by failing.
            assert sorted(await _wait_no_pids(token, timeout=1.0)) == sorted(
                [child_pid, grandchild_pid]
            )
        finally:
            await _kill_group_and_reap(proc)

    async def test_killed_pair_stops_being_reported(self) -> None:
        """The scan is not simply "everything that ever matched": after the
        group kill both pids disappear from it."""
        token = _new_cleanup_token("spc1081-guard", unique=str(os.getpid()))
        child_pid, grandchild_pid, proc = await _spawn_marked_pair(token)
        assert child_pid in _surviving_pids(token)
        await _kill_group_and_reap(proc)
        assert await _wait_no_pids(token, timeout=5.0) == []

    async def test_fresh_token_ignores_a_foreign_survivor(self) -> None:
        """spc-1081 itself: a marked process from an earlier run must not
        decide this run's verdict — each run gets its own unguessable
        token, so an unrelated carrier cannot make a fresh token match."""
        stale = _new_cleanup_token("spc1081-stale", unique=str(os.getpid()))
        proc = await asyncio.create_subprocess_exec(
            "python3", "-c", "import time; time.sleep(120)", stale,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and _surviving_pids(stale) == []:
                await asyncio.sleep(0.05)
            assert _surviving_pids(stale) == [proc.pid]
            fresh = _new_cleanup_token("spc1081-fresh", unique=str(os.getpid()))
            assert _surviving_pids(fresh) == []
            assert await _wait_no_pids(fresh, timeout=1.0) == []
        finally:
            proc.kill()
            await proc.wait()


class TestZombieCountsDead:
    async def test_unreaped_zombie_is_not_a_survivor(self) -> None:
        """An exited child that is never reaped stays in /proc as state Z
        with its argv intact — the scan must count it dead, or a killed
        group with an unreaped member would never go empty.

        Construction: a marked ``sleep`` backgrounded by a shell that
        exits at once (the sleep's argv comes first; the ``#`` keeps the
        token visible to the scan without confusing sleep). The shell
        never reaps, so the sleep is an orphan: this container's
        podman-init (pid 1) adopts it, and when the sleep finishes its
        exit state is Z until init reaps it. Whether the observer
        catches the Z window or the entry is already gone is machine
        timing (probed on kodiak, 2026-11-18); both branches assert the
        contract, and the raw cmdline of a caught Z proves the naive
        substring scan would have called it a survivor.
        """
        token = _new_cleanup_token("spc1081-zombie", unique=str(os.getpid()))
        spawner = await asyncio.create_subprocess_shell(
            # Redirect inside the shell before backgrounding: without it
            # the orphan inherits the stdout pipe and any reader of it
            # blocks until the sleep ends.
            "sleep 1 %s >/dev/null 2>&1 & exit 0" % token
        )
        await spawner.wait()

        caught_zombie = False
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            entry_seen = False
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    cmdline = (entry / "cmdline").read_bytes()
                except OSError:
                    continue
                if token.encode() not in cmdline:
                    continue
                entry_seen = True
                try:
                    stat = (entry / "stat").read_text()
                except OSError:
                    continue
                if stat.rpartition(") ")[2].split()[0] == "Z":
                    # The zombie still carries the marker in its argv:
                    assert token.encode() in cmdline
                    caught_zombie = True
                    break
            if caught_zombie:
                break
            # Entry fully gone: nothing left to pin, contract holds.
            if not entry_seen and time.monotonic() < deadline - 0.2:
                break
            await asyncio.sleep(0.02)

        if caught_zombie:
            assert _surviving_pids(token) == []
        # Either way (Z caught, or adopted and reaped), the wait helper
        # reports nothing for this token.
        assert await _wait_no_pids(token, timeout=5.0) == []


class TestWaitNoPidsPolls:
    async def test_returns_before_a_survivor_is_reaped(self) -> None:
        """A survivor killed while we wait makes the wait end early, with
        an empty list — the reaper-window case a fixed sleep mis-reports
        whenever the snapshot lands before the kernel finished."""
        token = _new_cleanup_token("spc1081-poll", unique=str(os.getpid()))
        proc = await asyncio.create_subprocess_exec(
            "python3", "-c", "import time; time.sleep(120)", token,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and _surviving_pids(token) == []:
                await asyncio.sleep(0.05)
            assert _surviving_pids(token) == [proc.pid]

            loop = asyncio.get_running_loop()
            loop.call_later(0.2, proc.kill)
            started = time.monotonic()
            assert await _wait_no_pids(token, timeout=30.0) == []
            elapsed = time.monotonic() - started
            # Polled the kill down (well under the 30s budget) instead of
            # returning a fixed-sleep-sized window.
            assert elapsed < 15.0
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()

    async def test_genuine_survivor_ends_the_wait_with_a_list(self) -> None:
        """A survivor that is never killed ends the wait at the timeout,
        listing exactly it — never an early false empty."""
        token = _new_cleanup_token("spc1081-stuck", unique=str(os.getpid()))
        proc = await asyncio.create_subprocess_exec(
            "python3", "-c", "import time; time.sleep(120)", token,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and _surviving_pids(token) == []:
                await asyncio.sleep(0.05)
            started = time.monotonic()
            assert await _wait_no_pids(token, timeout=1.0) == [proc.pid]
            assert time.monotonic() - started >= 1.0
        finally:
            proc.kill()
            await proc.wait()

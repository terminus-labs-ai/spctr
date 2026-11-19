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
* the numeric token survives the call sites' real spawn shape
  (``sh -c 'exec sleep <token>'``): a live leaked child is reported,
  and a killed one stops being reported (spc-1081 repair — attempt 1's
  ``# token`` carrier was stripped by the shell and passed vacuously);
* ``_wait_no_pids`` closes the kernel-reaper window: it returns as soon
  as the survivor list empties, and ends its wait at the timeout with a
  real survivor in hand instead of after a fixed sleep.

Every "survivor MUST be visible" assert in this file goes through
:func:`_wait_until_pids` first, the mirror of ``_wait_no_pids`` in the
opposite direction (spc-1081 repair round 4). On this kernel a
``/proc/<pid>/cmdline`` read transiently returns ``b""`` (~1-2% of
rapid reads, more under process churn), so a SINGLE scan taken
immediately after — or instead of — a visibility loop reports a live
marked child as invisible roughly once in three loaded full-suite
runs. Bounded polling until the expected pids appear is deterministic
(G's probe: 0/10 misses under sustained polling). The grace window
never weakens detection: if the token mechanism ever stops surviving
``exec`` the wait times out and the assert goes RED on a real
survivor, exactly as before — polling here is poll-until-PRESENT, so
it can only ever turn a spurious red green, never the reverse. The
inverse direction (a killed group momentarily invisible) is covered by
``_wait_no_pids`` returning only after TWO consecutive empty scans.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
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


async def _wait_until_pids(
    token: str, expected: list[int], timeout: float = 5.0, interval: float = 0.05
) -> list[int]:
    """Poll :func:`_surviving_pids` until it reports EXACTLY *expected*.

    Bounded retry in the "survivor must be visible" direction, the mirror
    of ``_wait_no_pids`` and the same cadence. A ``/proc/<pid>/cmdline``
    read transiently returns empty on this kernel, so any single scan —
    even right after a visibility loop hit — can miss a live child; the
    final equality assert therefore polls until the set matches and
    returns the last scan, so a momentary read-empty cannot decide the
    verdict. Detection is NOT weakened: this can only ever wave through
    a miss of the very pids it waits for; a genuinely invisible
    survivor (e.g. the token stripped by the shell at ``exec``) never
    makes the set match, so the wait ends at the timeout with the
    short-sighted scan in hand and the caller's assert fails.

    Returns immediately on the first matching scan (no trailing
    ``interval`` sleep) — same shape as ``_wait_no_pids`` returning on
    the first clean scan, so a matching sweep is not delayed by one
    poll tick.
    """
    deadline = time.monotonic() + timeout
    while True:
        seen = _surviving_pids(token)
        if sorted(seen) == sorted(expected):
            return seen
        if time.monotonic() >= deadline:
            return seen
        await asyncio.sleep(interval)


async def _spawn_marked_pair(token: str) -> tuple[int, int, asyncio.subprocess.Process]:
    """Spawn a marked python child holding a marked grandchild.

    Returns (child pid, grandchild pid, child handle). The child runs in
    its own session/process group, the same idiom the production cleanup
    paths under test use. Both are read back through ``_wait_until_pids``
    so a transient empty ``/proc`` read cannot stall the handshake.
    """
    proc = await asyncio.create_subprocess_exec(
        "python3", "-c", _CHILD_SCRIPT, token, f"{token}-grandchild",
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    assert proc.stdout is not None
    grandchild_line = await asyncio.wait_for(proc.stdout.readline(), timeout=15)
    grandchild_pid = int(grandchild_line)
    pair = sorted([proc.pid, grandchild_pid])
    seen = await _wait_until_pids(token, pair, timeout=10.0)
    if sorted(seen) != pair:
        pytest.fail(
            f"marked pair never became visible: child={proc.pid} "
            f"grandchild={grandchild_pid} scan={seen}"
        )
    return proc.pid, grandchild_pid, proc


async def _kill_group_and_reap(proc: asyncio.subprocess.Process) -> None:
    os.killpg(proc.pid, signal.SIGKILL)
    await proc.wait()


class TestSurvivorDetectionIntact:
    async def test_marked_child_and_grandchild_survive_a_scan(self) -> None:
        """AC1-r3: a marked child + marked grandchild that are NOT killed
        are both reported by the scoped check — exactly those two pids."""
        token = _new_cleanup_token()
        child_pid, grandchild_pid, proc = await _spawn_marked_pair(token)
        try:
            pair = sorted([child_pid, grandchild_pid])
            # Bounded re-poll: the pair was visible microseconds ago; a
            # single scan that misses them now is the kernel's transient
            # empty read, not a detection failure.
            assert sorted(await _wait_until_pids(token, pair)) == pair
            # The wait helper keeps reporting them for its whole window:
            # a genuine survivor still ends the wait by failing.
            assert sorted(await _wait_no_pids(token, timeout=1.0)) == pair
        finally:
            await _kill_group_and_reap(proc)

    async def test_killed_pair_stops_being_reported(self) -> None:
        """The scan is not simply "everything that ever matched": after the
        group kill both pids disappear from it."""
        token = _new_cleanup_token()
        child_pid, grandchild_pid, proc = await _spawn_marked_pair(token)
        # ``_spawn_marked_pair`` already proved both pids are visible;
        # no single-scan re-assert here to miss them (spc-1081 repair).
        await _kill_group_and_reap(proc)
        assert await _wait_no_pids(token, timeout=5.0) == []

    async def test_fresh_token_ignores_a_foreign_survivor(self) -> None:
        """spc-1081 itself: a marked process from an earlier run must not
        decide this run's verdict — each run gets its own unguessable
        token, so an unrelated carrier cannot make a fresh token match."""
        stale = _new_cleanup_token()
        proc = await asyncio.create_subprocess_exec(
            "python3", "-c", "import time; time.sleep(120)", stale,
            start_new_session=True,
        )
        try:
            seen = await _wait_until_pids(stale, [proc.pid], timeout=10.0)
            assert seen == [proc.pid]
            fresh = _new_cleanup_token()
            # Negative asserts get one confirmation scan (spc-1081
            # repair): the token is fresh and unguessable, so a real
            # match cannot vanish on a re-scan; a False match caused by
            # two /proc pids being recycled onto the same digits within
            # the double-read window can.
            assert _surviving_pids(fresh) == []
            assert _surviving_pids(fresh) == []
            assert await _wait_no_pids(fresh, timeout=1.0) == []
        finally:
            proc.kill()
            await proc.wait()

    async def test_token_survives_the_real_exec_spawn_shape(self) -> None:
        """Detection is pinned at the call-site mechanism (spc-1081).

        The cleanup tests spawn ``sh -c 'exec sleep <token>'``: the
        token is a plain numeric argv word, and ``/proc`` cmdline bytes
        keep NUL between argv words, so the byte-substring scan matches
        only the complete argv word — the token must stay undecorated.
        A shell strips ``# ...`` at parse time, so attempt 1's comment
        carrier vanished at the ``exec`` and ``_surviving_pids``
        returned ``[]`` while the child lived: the cleanup tests passed
        vacuously. This test replicates the real spawn shape with the
        real token, deliberately kills NOTHING, proves the sleeper is
        alive and un-rejected (``sleep`` errors on any non-numeric
        duration), and asserts the committed helper reports exactly
        that live leaked child; after killing the process group it must
        stop reporting it. Copying a spawn here that hides the token
        fails the report assert.

        The report assert is reached through the bounded visibility
        wait, never a single scan (spc-1081 repair round 4):
        ``/proc/<pid>/cmdline`` reads transiently return empty on this
        kernel (~1-2% of rapid reads, more under churn), so one scan
        misses a live child about once in three loaded full-suite runs.
        Non-vacuity holds: if the token ever stops surviving ``exec``
        the wait times out with the child LIVE (the returncode assert
        below stays green) and the scan still short — RED.
        """
        token = _new_cleanup_token()
        proc = await asyncio.create_subprocess_exec(
            "sh", "-c", f"exec sleep {token}",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            # One shared deadline for "visible AND still running":
            # polling, then asserting, on separate clocks cannot tell a
            # transient scan-miss from an early exit under load. A
            # single poll iteration reads /proc once per pid, so the
            # visibility assert below cannot contradict this loop.
            deadline = time.monotonic() + 10
            visible = False
            while time.monotonic() < deadline:
                if proc.returncode is not None:
                    break
                if proc.pid in _surviving_pids(token):
                    visible = True
                    break
                await asyncio.sleep(0.05)
            assert visible and proc.returncode is None, (
                "a leaked `exec sleep <token>` child is invisible to the "
                f"scan (pid={proc.pid}, returncode={proc.returncode}): "
                "the token does not survive exec — stderr="
                f"{(await proc.stderr.read()).decode()!r}"
            )
            # Re-poll before the exact assert too: same kernel transient.
            assert await _wait_until_pids(token, [proc.pid]) == [proc.pid]
            # The wait helper must fail on it too, not wave it through.
            assert await _wait_no_pids(token, timeout=1.0) == [proc.pid]
        finally:
            os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
        assert await _wait_no_pids(token, timeout=5.0) == []


class TestZombieCountsDead:
    async def test_unreaped_zombie_is_not_a_survivor(self) -> None:
        """An exited child that is never reaped stays in /proc as state Z
        with its argv intact — the scan must count it dead, or a killed
        group with an unreaped member would never go empty.

        The test process owns the reaper: the dying process is a DIRECT
        child of this python process (``subprocess.Popen`` of the marked
        sleeper), and it is SIGKILLed with no wait/waitpid call, so it
        stays Z under this process until the loop machinery reaps it.
        ``/proc/<pid>/stat`` is read inside the process before that
        machinery runs, pinning state 'Z' for the exact pid, then the
        scan is asserted to count the still-zombied token as dead.
        """
        token = _new_cleanup_token()
        proc = subprocess.Popen(
            ["sh", "-c", f"exec sleep {token}"],
            start_new_session=True,
        )
        os.kill(proc.pid, signal.SIGKILL)
        # No wait/waitpid: the child is Z under this process until the
        # event loop reaps it (the finally below).
        deadline = time.monotonic() + 10
        zombie_state = None
        while time.monotonic() < deadline and zombie_state != "Z":
            try:
                stat = Path("/proc", str(proc.pid), "stat").read_text()
                zombie_state = stat.rpartition(") ")[2].split()[0]
            except OSError:
                break  # reaped before we could observe it
            await asyncio.sleep(0.01)
        assert zombie_state == "Z", (
            f"never observed state Z for direct child pid={proc.pid} "
            f"(last={zombie_state!r}) — container reaped it too fast"
        )

        # The zombie still carries the token in /proc yet counts as dead.
        # Two confirmation scans (spc-1081 repair): "dead" must be seen
        # twice before it is believed, so one pathological read cannot
        # fake the verdict in either direction.
        assert _surviving_pids(token) == []
        assert _surviving_pids(token) == []
        # And the wait helper reports nothing while it lingers —
        # _wait_no_pids itself requires two consecutive empty scans.
        assert await _wait_no_pids(token, timeout=1.0) == []

    def test_proc_state_parses_z_for_owned_dead_child(self) -> None:
        """Same construction, asserted at the parser level: the state
        letter of a freshly-killed owned direct child parses as 'Z',
        while a live sibling parses as 'S' — the letter the scan keys
        off, pinned on a real /proc/<pid>/stat value in both cases."""
        token = _new_cleanup_token()
        live = subprocess.Popen(
            ["sh", "-c", f"exec sleep {token}"],
            start_new_session=True,
        )
        dead = subprocess.Popen(
            ["sh", "-c", f"exec sleep {token}"],
            start_new_session=True,
        )
        try:
            os.kill(dead.pid, signal.SIGKILL)
            deadline = time.monotonic() + 10
            dead_state = None
            while time.monotonic() < deadline and dead_state != "Z":
                try:
                    dead_state = Path("/proc", str(dead.pid), "stat").read_text() \
                        .rpartition(") ")[2].split()[0]
                except OSError:
                    break
                time.sleep(0.01)
            assert dead_state == "Z", (
                f"never observed Z for direct child pid={dead.pid} "
                f"(last={dead_state!r})"
            )
            live_state = Path("/proc", str(live.pid), "stat").read_text() \
                .rpartition(") ")[2].split()[0]
            assert live_state == "S"
        finally:
            try:
                os.killpg(live.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            live.wait()
            dead.wait()


class TestWaitNoPidsPolls:
    async def test_returns_before_a_survivor_is_reaped(self) -> None:
        """A survivor killed while we wait makes the wait end early, with
        an empty list — the reaper-window case a fixed sleep mis-reports
        whenever the snapshot lands before the kernel finished."""
        token = _new_cleanup_token()
        proc = await asyncio.create_subprocess_exec(
            "python3", "-c", "import time; time.sleep(120)", token,
            start_new_session=True,
        )
        try:
            # Visibility precondition via the bounded wait — never a
            # single scan deciding "it was there".
            assert await _wait_until_pids(token, [proc.pid], timeout=10.0) == [proc.pid]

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
        token = _new_cleanup_token()
        proc = await asyncio.create_subprocess_exec(
            "python3", "-c", "import time; time.sleep(120)", token,
            start_new_session=True,
        )
        try:
            assert await _wait_until_pids(token, [proc.pid], timeout=10.0) == [proc.pid]
            started = time.monotonic()
            assert await _wait_no_pids(token, timeout=1.0) == [proc.pid]
            assert time.monotonic() - started >= 1.0
        finally:
            proc.kill()
            await proc.wait()

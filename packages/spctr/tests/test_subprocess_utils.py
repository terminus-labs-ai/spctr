"""Shared process-group kill helper — frozen unit tests for spc-1106.

Ground truth for the extraction of the six module-local
``_kill_process_group``/``_reap`` copies into
``spctr.subprocess_utils.kill_process_group`` / ``spctr.subprocess_utils.reap``.
The contract under test (bead AC1): SIGKILL the child's process group,
fall back to ``proc.kill()`` when the group is gone (swallowing
``ProcessLookupError``/``OSError``), plus an async bounded ``reap``
(~0.5 s ``wait_for`` on ``proc.wait()``, ``CancelledError`` never
swallowed).

Case-table coverage (bead spc-1106, all rows unit layer):

- AC1-r2  group-kill semantics: a child in its own session that forks a
          grandchild holding the pipes — the group SIGKILL takes the whole
          group down (grandchild included), the pipes close, and a process
          outside the group is left alone.
- AC2-r3  the six call-site modules import and call the shared helper(s);
          no module-local ``_kill_process_group``/``_reap`` remains.
- AC3-r4  regression net: the documented timeout/cleanup tests exist with
          their expectation markers intact (the green full-suite run over
          base..head is the behavioural half of the row; C runs it, D
          verifies).
- AC4-r1  fallback path: group already gone -> the direct child is still
          killed and no exception escapes.
- AC3-r4  also carries the static regression-net guards below (files exist,
          grandchild-test expectations intact); the green full-suite run
          itself is executed by Role C / verified by Role D.

Container-specific care baked into these tests (measured, not guessed):

1. Every child is spawned ``start_new_session=True`` — the same spawn the
   six call sites use. Without it, this container's uv-shim exec chain
   leaves the child's initial group dead-on-arrival.
2. Signal-0 group probes are made ONLY against a group the caller does not
   belong to: in this container a ``killpg`` whose target group does not
   exist is answered by the kernel SIGKILLing the caller (observed: the
   test runner died with "Killed"), so no test ever issues ``killpg``
   against a possibly-dead pgid except as the behavior under test.
3. Marker strings are pid-suffixed and the helper scripts contain no
   paths: a ``/proc`` survey for a marker matches exactly this run's
   spawned processes — never the pytest wrapper (whose argv contains this
   module's path and, on single-node runs, the test name) and never a
   stale helper from an earlier run.
4. In this container ``os.setsid()`` raises PermissionError for non-root
   (CapEff 0, Seccomp 2), so the AC4-r1 dead-group fixture never uses it:
   the relay is spawned ``start_new_session=True`` and the forked child
   moves groups with ``os.setpgid(0, 0)``, which is permitted because the
   child is not a group leader. The fixture kills the *group leader* with
   ``os.kill`` (a pid-scoped signal; a leader IS its group), never with
   ``killpg``, and only after the real child detached into its own group.

These tests import ``spctr.subprocess_utils`` (Role C's artifact) and are
expected to fail until the implementation exists.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import os
import re
import signal
import time
from pathlib import Path

import pytest

from spctr.subprocess_utils import kill_process_group, reap

# The suite-wide process-survey helper used by the spc-947 cleanup tests.
from tests.conftest import _surviving_pids

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_RUN = f"spc1106{os.getpid()}"

# The AC4-r1 live-child fixture. The test spawns a RELAY with
# start_new_session=True (so the relay leads a fresh group, pgid == relay
# pid — exactly like the six call sites' spawns). The relay forks the real
# marker-bearing child (whose script name carries the marker in argv);
# before sleeping the child calls os.setpgid(0, 0) to move itself into its
# own group — permitted because the forked child is not a group leader —
# then the relay prints "READY <child_pid>" and exits. The test SIGKILLs
# the relay (the leader of the child's original group, os.kill on a
# leader IS the group kill) once the readiness line is in; what remains is
# a live marker-bearing child whose original group is gone.
_HELPER_SETPGID_THEN_SLEEP = """\
import os, sys, time
child = os.fork()
if child == 0:
    os.setpgid(0, 0)  # child is not a group leader: permitted
    sys.stdout.write("READY %d\\n" % os.getpid())
    sys.stdout.flush()
    time.sleep(600)
os.waitpid(child, 0)
"""


def _surviving(marker: str) -> list[int]:
    return _surviving_pids(marker)


def _pgid_of(pid: int) -> int | None:
    """Process-group id of *pid* read from /proc (None once the pid is
    gone). Fields after the parenthesised comm: state(0) ppid(1) pgrp(2)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return int(stat[stat.rfind(")") + 2 :].split()[2])


def _group_exists(gid: int) -> bool:
    """Is *gid* an existing process group? Signal 0 via ``killpg`` — only
    ever called with a gid the caller is NOT a member of (see header note
    2)."""
    try:
        os.killpg(gid, 0)
        return True
    except ProcessLookupError:
        return False


async def _wait_until(predicate, limit: float = 5.0) -> bool:
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return False


async def _readline_eof(reader, limit: float = 10.0) -> bytes:
    try:
        return await asyncio.wait_for(reader.readline(), limit)
    except asyncio.TimeoutError:
        return b""


async def _wait_eof(reader, limit: float = 5.0) -> bytes:
    """Read to EOF without hanging if the stream never closes (a failed
    close reads as a sentinel, never as a false EOF)."""
    try:
        return await asyncio.wait_for(reader.read(), limit)
    except asyncio.TimeoutError:
        return b"\x00NO-EOF"


async def _hard_cleanup(proc: asyncio.subprocess.Process) -> None:
    """Test-end cleanup: SIGKILL the child's own group and reap it,
    tolerating a dead process. Never raises; the group targeted is the
    still-existing group of the child pid we spawned, never our own."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        # Group gone (or already reaped): fall back to the direct child.
        try:
            proc.kill()
        except (ProcessLookupError, OSError):
            pass
    try:
        await asyncio.wait_for(proc.wait(), 5.0)
    except (TimeoutError, asyncio.TimeoutError):
        pass


# ---------------------------------------------------------------------------
# AC4-r1 — fallback path: group already gone
# ---------------------------------------------------------------------------


async def test_fallback_group_gone_still_kills_direct_child(tmp_path):
    """AC4-r1: a child is alive and running while its process group no
    longer exists.

    Fixture: a relay spawned ``start_new_session=True`` leads a fresh
    group (``pgid == relay.pid``); it forks the real marker-bearing child,
    which moves itself out of that group with ``os.setpgid(0, 0)`` before
    sleeping, and the relay then prints a readiness line and exits. The
    test SIGKILLs the relay — the leader of the child's original group
    (``os.kill`` on a leader is exactly the group kill; the relay's group
    is the caller's, so it is never ``killpg``-probed) — leaving a live
    marker-bearing child whose original group is gone. The helper must
    fall back to ``proc.kill()``: the direct child dies and no exception
    escapes.
    """
    # The row's fallback semantics ("kill the DIRECT child") are only
    # observable while the direct child is ALIVE: once this relay has been
    # reaped, ``proc.kill()`` addresses a dead pid, and the real fallback
    # outcome (the direct child dies) belongs to the sibling test
    # ``test_fallback_child_already_reaped_raises_nothing``. The item-1
    # "relay exits" reading additionally hits a container wall here: with
    # an exited-but-UNREAPED relay, ``killpg(getpgid(pid))`` succeeds
    # against the pid's own zombie (it is still its group's leader) — so
    # the fallback would never run, and a reaped relay makes the fallback
    # a no-op (verified). The row's input ("the group is gone") is a
    # state of the GROUP, not of the direct child; the frozen AC1-r2
    # shape holds the group leader in the foreground and SIGKILLs the
    # relay (the original group's leader) into a zombie in the
    # background, where the group drops once the child detaches.
    marker = f"{_RUN}dgrp"
    relay_script = tmp_path / f"{marker}.py"
    relay_script.write_text(_HELPER_SETPGID_THEN_SLEEP)
    relay = await asyncio.create_subprocess_exec(
        "python",
        "-I",
        str(relay_script),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        cwd=str(tmp_path),
        start_new_session=True,
    )
    original_group = relay.pid  # the relay leads the group the child leaves
    assert _pgid_of(original_group) == original_group, (
        "precondition failed: relay is not its own group leader"
    )

    # Readiness: the forked child has announced itself on the pipe.
    line = await _readline_eof(relay.stdout)
    match = re.match(rb"READY (\d+)\n", line)
    assert match, (
        f"relay never announced a forked child (read line: {line!r})"
    )
    child_pid = int(match.group(1))
    # The forked child inherits the relay's argv, so its /proc cmdline
    # carries the marker too: the survey below finds it.

    # Precondition: the child has already moved into its own group while
    # the original group is still alive — the row's exact input state.
    assert await _wait_until(
        lambda: _pgid_of(child_pid) == child_pid, limit=5.0
    ), "child never left the original group"

    # Kill the group leader (pid == pgid for the relay: a leader IS its
    # group), leaving the detached child alive with a dead original group.
    os.kill(original_group, signal.SIGKILL)
    try:
        await asyncio.wait_for(relay.wait(), 5.0)
    except (TimeoutError, asyncio.TimeoutError):
        pass

    # The relay is dead (its /proc entry is gone, so it cannot be in the
    # survey below).
    assert _pgid_of(original_group) is None, "relay never died"

    # (P1) The child is alive and out of the original group.
    assert await _wait_until(
        lambda: _pgid_of(child_pid) is not None
        and all(
            (pg := _pgid_of(p)) is not None and pg != original_group
            for p in _surviving(marker)
        ),
        limit=5.0,
    ), "child never left the doomed group"
    assert _pgid_of(child_pid) == child_pid, (
        "precondition failed: the forked child is not in its own group"
    )
    # (P2) The original group is unaddressable (safe: it is the relay's
    # group, which the caller does not belong to).
    assert not _group_exists(original_group), (
        "precondition failed: the child's original group still exists"
    )
    # (P3) The child's own group still exists: proves "original group
    # gone, child alive elsewhere", not "child dead".
    assert _group_exists(child_pid), (
        "precondition failed: the child's own group is gone — the child "
        "is not the live-outside-its-old-group input the row names"
    )

    # Expected outcome (AC4-r1): no exception escapes and the direct child
    # dies within a bounded timeout. ``relay`` is the asyncio Process the
    # call sites would hand to the helper.
    kill_process_group(relay)
    assert await _wait_until(
        lambda: _pgid_of(child_pid) is None, limit=5.0
    ), "fallback proc.kill() did not take down the direct child"


async def test_fallback_child_already_reaped_raises_nothing(tmp_path):
    """AC4-r1 (no-escape half): a child that has fully exited — group gone,
    every kill path broken — yields no exception from kill_process_group,
    and the bounded reap still completes."""
    proc = await asyncio.create_subprocess_exec(
        "true",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        cwd=str(tmp_path),
        start_new_session=True,
    )
    await proc.wait()  # reaped; any further signal hits ProcessLookupError
    assert not _group_exists(proc.pid), (
        "precondition failed: the exited child's group still exists"
    )

    kill_process_group(proc)  # must not raise

    await asyncio.wait_for(reap(proc), 5.0)


# ---------------------------------------------------------------------------
# AC1-r2 — SIGKILL the whole process group; pipes close
# ---------------------------------------------------------------------------


async def test_group_kill_terminates_forked_grandchild_and_closes_pipes(
    tmp_path,
):
    """AC1-r2: a child spawned in its own session forks a grandchild holding
    the stdout/stderr pipes. ``kill_process_group`` SIGKILLs the group: the
    whole group dies (group-leader child and forked grandchild), the pipes
    reach EOF, the bounded ``reap`` completes instead of hanging on the
    live grandchild — and a decoy process in its own session survives.

    Shape-separating assertions:
    - plain ``proc.kill()`` (the spc-951 revert mutant): the forked
      grandchild stays alive and keeps the pipes open → EOF and grandchild
      assertions fail;
    - a spray at all processes: fails the decoy-survival assertion;
    - the correct group kill satisfies everything.
    """
    marker_parent = f"{_RUN}gcp"
    marker_child = f"{_RUN}gcc"
    marker_decoy = f"{_RUN}dcoy"
    # Marker-bearing sleeper scripts run by name (argv carries the marker).
    # dash forks the subshell (grandchild) into the same group; the shell
    # execs the parent marker, staying the group leader — the child pid IS
    # the pgid, exactly the call-site layout.
    parent_script = tmp_path / f"{marker_parent}.py"
    parent_script.write_text("import time\ntime.sleep(600)\n")
    child_script = tmp_path / f"{marker_child}.py"
    child_script.write_text("import time\ntime.sleep(600)\n")
    decoy_script = tmp_path / f"{marker_decoy}.py"
    decoy_script.write_text("import time\ntime.sleep(600)\n")
    script = f"( python -I {child_script} ) & exec python -I {parent_script}"
    decoy: asyncio.subprocess.Process | None = None
    proc = await asyncio.create_subprocess_shell(
        script,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(tmp_path),
        start_new_session=True,
    )
    try:
        # Both group members are up before the kill; the grandchild holds
        # the pipes.
        assert await _wait_until(
            lambda: bool(_surviving(marker_parent))
            and bool(_surviving(marker_child)),
            limit=5.0,
        ), "holder shell and/or forked grandchild never started"
        assert _pgid_of(proc.pid) == proc.pid, (
            "child is not its own process-group leader despite "
            "start_new_session=True"
        )
        assert _group_exists(proc.pid)

        # Decoy: its own session (own group), started before the kill; a
        # correct group kill must not reach it.
        decoy = await asyncio.create_subprocess_exec(
            "python",
            "-I",
            str(decoy_script),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=str(tmp_path),
            start_new_session=True,
        )
        assert _pgid_of(decoy.pid) == decoy.pid != proc.pid

        kill_process_group(proc)

        # Bounded reap: an unbounded ``proc.wait()`` would hang while the
        # grandchild lives; after a group kill it completes.
        await asyncio.wait_for(reap(proc), 5.0)

        # Pipes closed: EOF on both streams.
        assert await _wait_eof(proc.stdout) == b""
        assert await _wait_eof(proc.stderr) == b""

        # The whole group died: group-leader child and forked grandchild.
        assert await _wait_until(
            lambda: not _surviving(marker_parent)
            and not _surviving(marker_child),
            limit=5.0,
        ), "a member of the killed process group survived"

        # The decoy — outside the child's group — is still alive.
        assert decoy.returncode is None, (
            "kill_process_group killed a process outside the target group"
        )
    finally:
        if decoy is not None:
            await _hard_cleanup(decoy)
        await _hard_cleanup(proc)


# ---------------------------------------------------------------------------
# AC1 — reap semantics (bounded, cancellation-transparent)
# ---------------------------------------------------------------------------


async def test_reap_completes_on_exiting_child(tmp_path):
    """``reap`` is awaitable and returns once the child exits."""
    proc = await asyncio.create_subprocess_shell(
        "true",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        cwd=str(tmp_path),
        start_new_session=True,
    )
    await asyncio.wait_for(reap(proc), 5.0)
    assert proc.returncode == 0


async def test_reap_of_live_child_is_bounded(tmp_path):
    """``reap`` is bounded (~0.5 s ``wait_for``): on a child that never
    exits it does not hang. It either returns within the bound (swallowing
    the timeout, as the call sites' ``_reap`` does) or surfaces the bounded
    timeout; either way the caller stays in control well past 0.5 s, and
    the child is untouched until the test cleans it up."""
    marker = f"{_RUN}bnd"
    sleeper = tmp_path / f"{marker}.py"
    sleeper.write_text("import time\ntime.sleep(600)\n")
    proc = await asyncio.create_subprocess_exec(
        "python",
        "-I",
        str(sleeper),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        cwd=str(tmp_path),
        start_new_session=True,
    )
    try:
        assert await _wait_until(lambda: bool(_surviving(marker))), (
            "bounded-reap child never started"
        )
        t0 = time.monotonic()
        try:
            await reap(proc)
        except (TimeoutError, asyncio.TimeoutError):
            pass  # surfacing the bounded timeout is equally acceptable
        elapsed = time.monotonic() - t0
        assert elapsed < 3.0, f"reap() hung {elapsed:.1f}s on a live child"
        # The child was not killed by reaping — it is still running.
        assert proc.returncode is None
        assert _surviving(marker), "reap() killed the child it was reaping"
    finally:
        await _hard_cleanup(proc)


async def test_reap_never_swallows_cancellation(tmp_path):
    """``reap`` must re-raise ``CancelledError``: an outside cancellation
    keeps propagating (the call sites' cancel handlers depend on this)."""
    marker = f"{_RUN}cxl"
    sleeper = tmp_path / f"{marker}.py"
    sleeper.write_text("import time\ntime.sleep(600)\n")
    proc = await asyncio.create_subprocess_exec(
        "python",
        "-I",
        str(sleeper),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        cwd=str(tmp_path),
        start_new_session=True,
    )
    try:
        assert await _wait_until(lambda: bool(_surviving(marker)))

        async def call_reap():
            await reap(proc)

        task = asyncio.create_task(call_reap())
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        await _hard_cleanup(proc)


# ---------------------------------------------------------------------------
# AC2-r3 — the six call-site modules use the shared helper
# ---------------------------------------------------------------------------

MODULE_NAMES = [
    "spctr.schedules.command",
    "spctr.tools.builtins.code_exec",
    "spctr.tools.builtins.complete_step",
    "spctr.tools.builtins.terminal",
    "spctr.tools.builtins.test_guard",
    "spctr.interfaces.discord.handler",
]


def _module_source(module_name: str) -> tuple[str, str]:
    import importlib

    module = importlib.import_module(module_name)
    path = Path(inspect.getfile(module)).resolve()
    parts = path.parts
    label = "/".join(parts[parts.index("spctr") + 1 :])  # repo-flavoured label
    return label, path.read_text()


@pytest.mark.parametrize("module_name", MODULE_NAMES)
def test_call_site_imports_and_calls_shared_helper(module_name):
    """AC2-r3: each site imports ``kill_process_group`` from
    ``spctr.subprocess_utils`` and calls it."""
    label, source = _module_source(module_name)
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "spctr.subprocess_utils"
        ):
            imported.update(alias.asname or alias.name for alias in node.names)
    assert "kill_process_group" in imported, (
        f"{label} does not import kill_process_group from "
        f"spctr.subprocess_utils (imports: {sorted(imported)})"
    )
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "kill_process_group" in called, (
        f"{label} imports but never calls kill_process_group"
    )


@pytest.mark.parametrize("module_name", MODULE_NAMES)
def test_call_site_has_no_module_local_helper(module_name):
    """AC2-r3: no module-local ``_kill_process_group``/``_reap`` definition
    remains at any site."""
    label, source = _module_source(module_name)
    tree = ast.parse(source)
    local_defs = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in {"_kill_process_group", "_reap"}
    }
    assert local_defs == set(), f"{label} still defines {sorted(local_defs)}"


# ---------------------------------------------------------------------------
# AC3-r4 — regression net present with unmodified expectations
# ---------------------------------------------------------------------------

REGRESSION_FILES = [
    "packages/spctr/tests/test_tool_code_exec.py",
    "packages/spctr/tests/test_tool_terminal.py",
    "packages/spctr/tests/test_schedules_core.py",
]


def _repo_root() -> Path:
    # this file: <root>/packages/spctr/tests/test_subprocess_utils.py
    return Path(__file__).resolve().parents[3]


def test_regression_net_files_exist():
    root = _repo_root()
    for rel in REGRESSION_FILES:
        assert (root / rel).exists(), f"regression net file missing: {rel}"


def test_timeout_kills_forked_grandchild_expectation_intact():
    """AC3-r4: test_timeout_kills_forked_grandchild is still present and its
    assertions (timed_out plus the elapsed bound proving the grandchild did
    not outlive the kill) are unchanged."""
    source = (
        _repo_root() / "packages/spctr/tests/test_schedules_core.py"
    ).read_text()
    # Stop at the next top-level def/decorator OR at the next zero-indent
    # line (EOF); "elapsed < 5.0" lives past any in-body decorator.
    match = re.search(
        r"def test_timeout_kills_forked_grandchild\b.*?(?=\n(?:@|async def|def)|\n(?=[^ \t\n])|\Z)",
        source,
        re.S,
    )
    assert match, "test_timeout_kills_forked_grandchild no longer exists"
    body = match.group(0)
    assert "assert result.timed_out" in body
    assert "elapsed < 5.0" in body, (
        "the grandchild-outlived-the-kill assertion changed; AC3 forbids "
        "changing existing expectations"
    )

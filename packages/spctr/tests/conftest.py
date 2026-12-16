"""Shared fixtures for TUI testing with Textual Pilot harness.

All TUI feature tests (spc-55 through spc-61) import from here.
Tests drive the app via Pilot, assert on widget content — never stdout.
"""

from __future__ import annotations

import asyncio
import secrets
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Callable
from unittest.mock import AsyncMock, MagicMock, PropertyMock

import pytest

from spctr.core import RunContext, RunMode
from spctr.events import (
    AgentDone,
    AgentEvent,
    AgentTextDelta,
    AgentThinkingDelta,
    AgentToolResult,
    AgentToolStart,
)
from spctr.interfaces.tui import SpctrTUI, TUIInterface


@pytest.fixture(autouse=True)
def _isolate_sr2_home(tmp_path_factory, monkeypatch) -> None:
    """Point SR2_HOME at a per-test temp dir.

    Runtime writes session logs under $SR2_HOME/logs/sessions and sweeps
    that directory; without this, tests touch the real ~/.sr2 the bots use.
    Tests that need a specific SR2_HOME still set or delete it themselves.

    An inherited ``SR2_SESSION_LOG_DIR`` (e.g. from the documented dispatch
    launch) takes precedence over SR2_HOME in ``SessionLogManager.directory``
    and would redirect session logs out of the isolated home, breaking every
    test that asserts on log location or absence. Drop it so the default
    under the fixture SR2_HOME applies; tests that need a specific value
    still set it themselves.

    ``SR2_SESSION_LOG_SHARED`` (exported by agent containers for
    cross-user-readable host logs, spc-1055) switches the log modes to
    0755/0644 and must not leak in either: it would flip the owner-only
    permission test red. Drop it; the shared-mode tests in
    ``test_run_log.py`` set it explicitly via monkeypatch.

    ``SR2_ACTIVE_MODEL_FILE`` names the writable active-model pointer the
    agent-container unit exports per agent, and it is the file the REPL and
    Discord ``/model`` commands write. Leaked in, a test that switches
    models without pinning the pointer rewrites the running agent's model —
    and it fails outright when the pointer's parent directory does not
    exist. Drop it; the tests that exercise pointer persistence set it
    themselves.
    """
    monkeypatch.setenv("SR2_HOME", str(tmp_path_factory.mktemp("sr2_home")))
    monkeypatch.delenv("SR2_SESSION_LOG_DIR", raising=False)
    monkeypatch.delenv("SR2_SESSION_LOG_SHARED", raising=False)
    monkeypatch.delenv("SR2_ACTIVE_MODEL_FILE", raising=False)


def _make_mock_agent(
    session_id: str = "test-session",
    history: list | None = None,
    tools: list[str] | None = None,
    stream_events: list[AgentEvent] | None = None,
) -> MagicMock:
    """Return a minimal mock agent for TUI tests.

    The mock satisfies the Agent API surface the TUI needs:
    - session_id, history, registry.list_names
    - set_run_context / run_context
    - stream_message (yields *stream_events* or empty by default)

    Args:
        stream_events: Events to yield from stream_message(). If None,
            yields an empty stream.
    """
    agent = MagicMock()
    agent.session_id = session_id
    agent.history = history or []
    agent.registry = MagicMock()
    agent.registry.list_names = MagicMock(return_value=tools or ["tool_a"])

    # Return a real RunContext so we can inspect it
    rc = RunContext(interface="tui", mode=RunMode.INTERACTIVE, source="/tmp")
    type(agent).run_context = PropertyMock(return_value=rc)

    events = list(stream_events) if stream_events else []

    # Build a real async iterator factory so `async for` works,
    # wrapped in a MagicMock so we can assert calls.
    call_log: list[str] = []

    async def _stream(_text: str) -> AsyncIterator[AgentEvent]:
        for ev in events:
            yield ev

    def _stream_factory(text: str):
        call_log.append(text)
        return _stream(text)

    agent.stream_message = MagicMock(side_effect=_stream_factory)
    # Attach call_log so tests can inspect what was dispatched
    agent._stream_call_log = call_log

    # spctr-47: /load imports the transcript through SR2; the double keeps
    # the observable effect — history grows by the imported messages.
    async def _import_history(messages, *, session_id):
        agent.session_id = session_id
        agent.history = []
        agent.history.extend(messages)

    agent.import_history = AsyncMock(side_effect=_import_history)
    return agent


@pytest.fixture
def mock_agent() -> MagicMock:
    """Minimal mock agent for TUI tests (empty stream)."""
    return _make_mock_agent()


@pytest.fixture
def tui_app(mock_agent: MagicMock) -> SpctrTUI:
    """SpctrTUI app instance wired to a mock agent."""
    return SpctrTUI(mock_agent)


@pytest.fixture
def tui_interface() -> TUIInterface:
    """TUIInterface instance for lifecycle tests."""
    return TUIInterface()


# ---------------------------------------------------------------------------
# Factory fixtures — downstream tasks use these to configure event streams
# ---------------------------------------------------------------------------

@pytest.fixture
def make_mock_agent() -> Callable[..., MagicMock]:
    """Factory to create mock agents with configurable event streams.

    Usage:
        agent = make_mock_agent(stream_events=[
            AgentTextDelta(text="Hello "),
            AgentTextDelta(text="world"),
            AgentDone(tool_calls_executed=0),
        ])
    """
    return _make_mock_agent


# ---------------------------------------------------------------------------
# Helper utilities for test authors
# ---------------------------------------------------------------------------

def _new_cleanup_token() -> str:
    """A per-run numeric token to use as a cleanup test's sleep DURATION.

    The spc-947 cleanup tests (terminal, dispatch, test_guard,
    complete_step, discord handler, handoff) embed a token in the command
    line of the process group they kill, then ask :func:`_wait_no_pids`
    for survivors. The token must be unguessable and unique to *this run
    of this test*: a shared literal (spc-1081) is matched host-wide, so a
    second spctr suite running the same test — or any unrelated command
    line merely containing the literal, including the shell orchestrating
    the test — decided the verdict.

    The token is pure digits in the 1e15..1e16 range so it can BE the
    ``sleep`` argument: ``exec sleep <token>``. A shell strips ``# ...``
    at parse time, so a comment carrier (``exec sleep 9945 # token`` in
    attempt 1 of spc-1081) left no trace of the token once ``exec``
    replaces the shell — the scan went blind exactly when a child leaked
    (pinned by test_surviving_pids_guard.py). A numeric argv word
    survives ``exec`` untouched: ``/proc`` then shows ``sleep <token>``
    with NUL separators, so :func:`_surviving_pids` — which matches raw
    cmdline BYTES — can only ever find the complete argv word. That is
    why the token carries no decoration: ``<digits>-<suffix>`` is not a
    byte substring of ``sleep <digits>``, and prefix text glued to the
    number makes sleep error out anyway. A duration of a megasecond-plus
    also means the sleeper can never exit on its own.
    """
    token = str(10**15 + secrets.randbelow(9 * 10**15))
    return token


def _proc_state(pid: int) -> str | None:
    """Process state letter from /proc/<pid>/stat, or None if it vanished.

    A zombie (state ``Z``) is a process that exited: its argv is gone but
    /proc keeps the directory until the parent reaps it, so a survivor
    scan must count it dead or an unreaped child would never disappear.
    """
    try:
        stat = Path("/proc", str(pid), "stat").read_text()
    except OSError:
        return None
    # comm (field 2) is parenthesized and may itself hold spaces: the
    # state letter is field 3 counting from the *last* ')'.
    _, _, rest = stat.rpartition(") ")
    parts = rest.split()
    return parts[0] if parts else None


def _surviving_pids(marker: str) -> list[int]:
    """PIDs of not-yet-dead processes whose /proc cmdline contains *marker*.

    Shared by the spc-947 process-group cleanup tests (terminal, dispatch,
    test_guard, complete_step, discord handler, handoff): each test embeds
    a per-run token (:func:`_new_cleanup_token`) in its child command line,
    then asserts none of those processes survived a timeout or cancel.

    Zombies count as dead (see :func:`_proc_state`); a process whose
    ``/proc`` entry disappears mid-read counts as dead too. No scoping by
    pgid or pid set is possible here: the tested cleanup is exactly "kill
    the whole process group", so a surviving grandchild keeps its own pgid
    and would be invisible to a scan keyed on the killed group, and a
    marker-less child never enters the test's known-descendant set either.
    """
    encoded = marker.encode()
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if encoded in cmdline:
            pid = int(entry.name)
            if _proc_state(pid) != "Z":
                pids.append(pid)
    return pids


async def _wait_no_pids(
    marker: str, timeout: float = 5.0, interval: float = 0.05
) -> list[int]:
    """Poll :func:`_surviving_pids` until *marker* carries no process.

    Replaces the old fixed ``asyncio.sleep(0.3)`` plus single snapshot
    (spc-1081): a snapshot taken before the kernel finished reaping the
    killed group reported a survivor that was already dead, and because
    the window closed only on a signal that need never arrive, it stayed
    red. Polling closes that window. A genuine survivor — a descendant
    that really outlived the kill — is still reported: it never empties,
    so the wait ends at the timeout with the survivor list (spc-947
    detection intact; see test_surviving_pids_guard.py).

    Returns whatever survives at the end, so the caller decides how to
    report it (``assert await _wait_no_pids(tok) == []``). Usable from
    any of the consumer tests: every one runs in a pytest-asyncio loop
    (spctr sets ``asyncio_mode = "auto"``).

    "Clean" needs TWO consecutive empty scans (spc-1081 repair round 4):
    on this kernel a ``/proc/<pid>/cmdline`` read transiently returns
    ``b""``, so a single all-empty sweep can wave a live survivor
    through vacuously — the green-direction twin of the miss this file
    pins. One extra poll of latency (``interval``) at most, and the
    killed-group case still drains well inside the timeout. The
    signature and the "returns the survivors at the end" contract are
    unchanged.
    """
    deadline = time.monotonic() + timeout
    prev_empty = False
    while True:
        survivors = _surviving_pids(marker)
        if not survivors:
            if prev_empty:
                return survivors
            prev_empty = True
            if time.monotonic() >= deadline:
                return survivors
        else:
            prev_empty = False
            if time.monotonic() >= deadline:
                return survivors
        await asyncio.sleep(interval)


async def submit_input(pilot, app: SpctrTUI, text: str) -> None:
    """Type text into the prompt input and submit."""
    from textual.widgets import Input
    inp = app.query_one("#prompt", Input)
    inp.value = text
    await inp.run_action("submit")
    await pilot.pause()


def get_log_lines(app: SpctrTUI) -> list[str]:
    """Return the RichLog lines as a list of strings."""
    from textual.widgets import RichLog
    log = app.query_one("#output", RichLog)
    return [str(line.text) for line in log.lines]


def assert_log_contains(app: SpctrTUI, substring: str) -> None:
    """Assert the RichLog contains a line with the given substring."""
    lines = get_log_lines(app)
    assert any(substring in line for line in lines), (
        f"Log does not contain '{substring}'. Lines: {lines}"
    )

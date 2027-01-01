"""Tests for TUI input dispatch + slash commands — FR3/4.

Tests drive the app via Pilot, assert on widget content and agent calls.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock

import pytest
from sr2.pipeline.provenance import TURN_ARCHIVE_LAYER, InMemoryProvenanceStore

from spctr.core import RunContext, RunMode
from spctr.events import AgentDone, AgentEvent, AgentTextDelta
from spctr.interfaces.tui import SpctrTUI
from tests.conftest import (
    _make_mock_agent,
    assert_log_contains,
    get_log_lines,
    submit_input,
)
from tests.test_repl_resume import FRESH_KEY_RE, _live_agent


# ---------------------------------------------------------------------------
# FR3: Input dispatch
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_non_slash_input_dispatches_to_agent(tui_app: SpctrTUI) -> None:
    """Non-empty non-slash input must call agent.stream_message()."""
    agent = tui_app.agent
    async with tui_app.run_test(headless=True) as pilot:
        await submit_input(pilot, tui_app, "tell me a joke")
        await pilot.pause()
        assert agent._stream_call_log == ["tell me a joke"]


@pytest.mark.asyncio
async def test_slash_input_does_not_dispatch_to_agent(tui_app: SpctrTUI) -> None:
    """Slash-prefixed input must NOT call agent.stream_message()."""
    agent = tui_app.agent
    async with tui_app.run_test(headless=True) as pilot:
        await submit_input(pilot, tui_app, "/help")
        await pilot.pause()
        assert agent._stream_call_log == []


@pytest.mark.asyncio
async def test_empty_input_does_not_dispatch(tui_app: SpctrTUI) -> None:
    """Empty/whitespace input must not dispatch to agent."""
    agent = tui_app.agent
    async with tui_app.run_test(headless=True) as pilot:
        await submit_input(pilot, tui_app, "   ")
        await pilot.pause()
        assert agent._stream_call_log == []


# ---------------------------------------------------------------------------
# FR4: Slash commands
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_quit_command_exits_app(tui_app: SpctrTUI) -> None:
    """/quit must exit the app."""
    async with tui_app.run_test(headless=True) as pilot:
        await submit_input(pilot, tui_app, "/quit")
        await pilot.pause()
        assert not tui_app.is_running


@pytest.mark.asyncio
async def test_exit_command_exits_app(tui_app: SpctrTUI) -> None:
    """/exit must exit the app."""
    async with tui_app.run_test(headless=True) as pilot:
        await submit_input(pilot, tui_app, "/exit")
        await pilot.pause()
        assert not tui_app.is_running


@pytest.mark.asyncio
async def test_reset_command_starts_new_session(tui_app: SpctrTUI) -> None:
    """/new must call agent.new_session() and show confirmation."""
    async with tui_app.run_test(headless=True) as pilot:
        await submit_input(pilot, tui_app, "/new")
        await pilot.pause()
        tui_app.agent.new_session.assert_called_once()
        assert_log_contains(tui_app, "New session started")


async def test_ac19_c1_new_on_explicit_key_moves_to_a_fresh_key() -> None:
    """AC19-c1: /new on an explicit key never lands on the shared
    <name>-default (spc-1236, FR 15)."""
    store = InMemoryProvenanceStore()
    agent, _llm = _live_agent("pinned-a", store)

    await SpctrTUI(agent)._handle_command("/new", None, MagicMock())
    await agent.handle_user_message("next")

    assert await store.get_session("miranda-default") == []
    assert FRESH_KEY_RE.match(agent.session_id)
    assert len(await store.get_session(agent.session_id, TURN_ARCHIVE_LAYER)) == 2


async def test_ac19_c2_new_on_default_key_resets_it_in_place() -> None:
    """AC19-c2: a TUI on <name>-default keeps that key across /new, and the
    next turn sends the model nothing from before it."""
    agent, llm = _live_agent("miranda-default", InMemoryProvenanceStore())
    await agent.handle_user_message("old topic")

    await SpctrTUI(agent)._handle_command("/new", None, MagicMock())
    await agent.handle_user_message("new topic")

    assert agent.session_id == "miranda-default"
    assert "new topic" in llm.sent[-1]
    assert "old topic" not in llm.sent[-1]


@pytest.mark.asyncio
async def test_help_command_shows_help(tui_app: SpctrTUI) -> None:
    """/help must display the help text in the log."""
    async with tui_app.run_test(headless=True) as pilot:
        await submit_input(pilot, tui_app, "/help")
        await pilot.pause()
        assert_log_contains(tui_app, "Commands:")
        assert_log_contains(tui_app, "/quit")


@pytest.mark.asyncio
async def test_tools_command_lists_tools(tui_app: SpctrTUI) -> None:
    """/tools must list available tool names in the log."""
    agent = tui_app.agent
    agent.registry.list_names = MagicMock(return_value=["edit", "grep", "terminal"])
    async with tui_app.run_test(headless=True) as pilot:
        await submit_input(pilot, tui_app, "/tools")
        await pilot.pause()
        lines = get_log_lines(tui_app)
        joined = "\n".join(lines)
        assert "edit" in joined
        assert "grep" in joined
        assert "terminal" in joined


@pytest.mark.asyncio
async def test_history_command_shows_summary(tui_app: SpctrTUI) -> None:
    """/history must show the conversation history summary."""
    # Create a mock agent with some history
    from sr2.models import Message, TextBlock

    history = [
        Message(role="user", content=[TextBlock(text="hello")]),
        Message(role="assistant", content=[TextBlock(text="hi there")]),
    ]
    agent = _make_mock_agent(history=history)
    app = SpctrTUI(agent)

    async with app.run_test(headless=True) as pilot:
        await submit_input(pilot, app, "/history")
        await pilot.pause()
        assert_log_contains(app, "History (2 messages)")


@pytest.mark.asyncio
async def test_history_empty_shows_message(tui_app: SpctrTUI) -> None:
    """/history with no history must show 'No conversation history'."""
    async with tui_app.run_test(headless=True) as pilot:
        await submit_input(pilot, tui_app, "/history")
        await pilot.pause()
        assert_log_contains(tui_app, "No conversation history")


@pytest.mark.asyncio
async def test_save_command_saves_session(tmp_path: Path, tui_app: SpctrTUI) -> None:
    """/save [path] must serialize history to JSON at the given path."""
    from sr2.models import Message, TextBlock

    history = [
        Message(role="user", content=[TextBlock(text="test message")]),
    ]
    agent = _make_mock_agent(history=history)
    app = SpctrTUI(agent)

    save_path = tmp_path / "test_session.json"

    async with app.run_test(headless=True) as pilot:
        await submit_input(pilot, app, f"/save {save_path}")
        await pilot.pause()
        assert_log_contains(app, "Session saved")
        # Verify file was written
        assert save_path.exists()
        data = json.loads(save_path.read_text())
        assert len(data) == 1
        assert data[0]["role"] == "user"


@pytest.mark.asyncio
async def test_save_default_path(tmp_path: Path, tui_app: SpctrTUI) -> None:
    """/save without path must use default location."""
    from sr2.models import Message, TextBlock

    history = [
        Message(role="user", content=[TextBlock(text="test")]),
    ]
    agent = _make_mock_agent(history=history)
    app = SpctrTUI(agent)

    async with app.run_test(headless=True) as pilot:
        await submit_input(pilot, app, "/save")
        await pilot.pause()
        # Should mention "Session saved"
        assert_log_contains(app, "Session saved")


@pytest.mark.asyncio
async def test_load_command_loads_session(tmp_path: Path) -> None:
    """/load [path] must deserialize history from JSON and restore it."""
    from sr2.models import Message, TextBlock

    # Create a save file
    save_path = tmp_path / "load_test.json"
    save_data = [
        {"role": "user", "content": [{"type": "text", "text": "loaded message"}]},
    ]
    save_path.write_text(json.dumps(save_data))

    agent = _make_mock_agent(history=[])
    agent.config.agent.name = "edi"
    app = SpctrTUI(agent)

    async with app.run_test(headless=True) as pilot:
        await submit_input(pilot, app, f"/load {save_path}")
        await pilot.pause()
        assert_log_contains(app, "Session loaded")
        # Verify history was restored
        assert len(app.agent.history) == 1
        # spctr-47 (AC20): /load mints a fresh conversation id and switches
        # to it — never reuses the current (possibly non-empty) identity.
        assert app.agent.session_id.startswith("edi-repl-")
        assert app.agent.session_id != "test-session"


@pytest.mark.asyncio
async def test_load_nonexistent_file(tui_app: SpctrTUI) -> None:
    """/load with missing path must show error in log."""
    async with tui_app.run_test(headless=True) as pilot:
        await submit_input(pilot, tui_app, "/load /nonexistent/path.json")
        await pilot.pause()
        assert_log_contains(tui_app, "Error")


@pytest.mark.asyncio
async def test_unknown_command_shows_hint(tui_app: SpctrTUI) -> None:
    """/unknown must show 'Unknown command' hint in log."""
    async with tui_app.run_test(headless=True) as pilot:
        await submit_input(pilot, tui_app, "/foobar")
        await pilot.pause()
        assert_log_contains(tui_app, "Unknown command")


# ---------------------------------------------------------------------------
# Quick-and-dirty agent response render (unblock ahead of full spc-56)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_agent_text_response_rendered_to_log() -> None:
    """Accumulated AgentTextDelta must be committed to the log on AgentDone."""
    agent = _make_mock_agent(stream_events=[
        AgentTextDelta(text="Hello "),
        AgentTextDelta(text="world"),
        AgentDone(tool_calls_executed=0),
    ])
    app = SpctrTUI(agent)
    async with app.run_test(headless=True) as pilot:
        await submit_input(pilot, app, "hi")
        await pilot.pause()
        assert_log_contains(app, "Hello world")


@pytest.mark.asyncio
async def test_tool_events_rendered_to_log() -> None:
    """Tool start/result events must surface in the log."""
    from spctr.events import AgentToolResult, AgentToolStart

    agent = _make_mock_agent(stream_events=[
        AgentToolStart(tool_id="t1", name="read_file", input={"path": "x"}),
        AgentToolResult(tool_id="t1", name="read_file", content="ok"),
        AgentDone(tool_calls_executed=1),
    ])
    app = SpctrTUI(agent)
    async with app.run_test(headless=True) as pilot:
        await submit_input(pilot, app, "read x")
        await pilot.pause()
        assert_log_contains(app, "read_file")

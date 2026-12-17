"""Tests for DiscordInterface — Interface protocol implementation.

Tests the interface lifecycle and message routing logic using mocked
adapter objects. Does NOT require discord.py installed.

Covers:
1.  Interface protocol (name, start, stop, run)
2.  Message routing (mention filter, channel filter)
3.  Slash command processing (/new, /help, /status, /ask)
4.  Agent stream integration (text delta collection, history management)
5.  Session isolation per channel
6.  Error handling during agent streaming
"""
from __future__ import annotations

import asyncio
import logging
import sys
from collections import namedtuple
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from multidict import CIMultiDict
from sr2.models import TextBlock  # noqa: F811  (spctr-45 helpers; re-imported below)

from spctr.events import AgentDone, AgentTextDelta, AgentToolResult, AgentToolStart
from spctr.interfaces.discord.adapter import DiscordBotAdapter
from spctr.interfaces.discord.config import DiscordConfig
from spctr.interfaces.discord.config_source import DiscordConfigSource
from spctr.interfaces.discord.interface import DiscordInterface
from spctr.interfaces.discord.session_map import ChannelSession

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aiohttp_session_support import FakeResponse, FakeSession  # noqa: E402
from discord_resume_support import _seed_resume_doubles  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_agent(events: list | None = None) -> MagicMock:
    """Create a mock Agent with configurable stream events."""
    agent = MagicMock()
    agent.history = []
    agent.session_id = "discord-test"
    _seed_resume_doubles(agent)

    if events is None:
        events = [AgentTextDelta(text="Hello!"), AgentDone(tool_calls_executed=0)]

    # spctr-47: the interface drives each channel's Session; the double's
    # per-channel stream replays these events and grows its own history.
    agent._turn_events = events
    return agent


def _make_mock_message(
    content: str = "hello",
    channel_id: int = 12345,
) -> MagicMock:
    """Create a mock discord.Message."""
    message = MagicMock()
    message.content = content

    channel = MagicMock()
    channel.id = channel_id
    message.channel = channel

    author = MagicMock()
    author.id = 99999
    message.author = author

    return message


def _make_mock_adapter(is_thread: bool = False) -> MagicMock:
    """Create a fully async-compatible mock adapter."""
    mock_adapter = MagicMock()
    mock_adapter.bot_id = 11111
    mock_adapter.bot_mentions = ["<@11111>"]
    mock_adapter.start = AsyncMock()
    mock_adapter.stop = AsyncMock()
    mock_adapter.send_message = AsyncMock(return_value=MagicMock(id=888))
    mock_adapter.edit_message = AsyncMock()
    mock_adapter.send_embed = AsyncMock()
    mock_adapter.set_message_handler = MagicMock()
    mock_adapter.set_slash_handler = MagicMock()
    mock_adapter.interaction_send = AsyncMock()
    mock_adapter.interaction_defer = AsyncMock()
    mock_adapter.access_allowed = MagicMock(return_value=True)
    mock_adapter.is_thread_channel = MagicMock(return_value=is_thread)
    # Area resolution (spc-48): these tests do not exercise areas, so the
    # area-bearing channel is "none". Inert until the interface asks.
    mock_adapter.area_channel = MagicMock(return_value=(None, None))

    # channel_typing returns an async context manager (no-op in tests)
    typing_ctx = AsyncMock()
    typing_ctx.__aenter__ = AsyncMock()
    typing_ctx.__aexit__ = AsyncMock(return_value=None)
    mock_adapter.channel_typing = MagicMock(return_value=typing_ctx)

    return mock_adapter


# ---------------------------------------------------------------------------
# Interface protocol
# ---------------------------------------------------------------------------

class TestInterfaceProtocol:
    def test_name_attribute(self) -> None:
        interface = DiscordInterface()
        assert interface.name == "discord"

    def test_default_config(self) -> None:
        interface = DiscordInterface()
        assert isinstance(interface.config, DiscordConfig)
        assert interface.config.token == ""

    def test_custom_config(self) -> None:
        config = DiscordConfig(token="test-token")
        interface = DiscordInterface(config=config)
        assert interface.config.token == "test-token"

    def test_config_source_overrides_a_static_config(self) -> None:
        source = DiscordConfigSource(
            lambda: DiscordConfig(token="from-source", mention_only=True),
            DiscordConfig(token="from-source"),
        )
        interface = DiscordInterface(config=DiscordConfig(token="ignored"),
                                     config_source=source)

        assert interface.config.token == "from-source"

    def test_config_follows_the_source_across_a_reload(self) -> None:
        """The interface must see the values reloaded for the current message."""
        source = DiscordConfigSource(
            lambda: DiscordConfig(token="t", max_message_length=500),
            DiscordConfig(token="t"),
        )
        interface = DiscordInterface(config_source=source)

        assert interface.config.max_message_length == 2000
        source.reload()
        assert interface.config.max_message_length == 500


@pytest.mark.asyncio
async def test_start_initializes_adapter() -> None:
    """start() creates adapter, sets handler, calls adapter.start()."""
    config = DiscordConfig(token="test")
    interface = DiscordInterface(config=config)
    agent = _make_mock_agent()

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        # The adapter gets the SHARED config source, not a config object:
        # it performs the per-message reload the interface then reads from.
        MockAdapter.assert_called_once_with(interface._config_source)
        assert interface._config_source.current == config
        mock_adapter.start.assert_called_once()


@pytest.mark.asyncio
async def test_stop_cleans_up() -> None:
    """stop() calls adapter.stop() and clears sessions."""
    config = DiscordConfig(token="test")
    interface = DiscordInterface(config=config)

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(_make_mock_agent())
        await interface.stop()

        mock_adapter.stop.assert_called_once()
        assert interface._session_map.active() == []


# ---------------------------------------------------------------------------
# Message routing
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ignores_empty_messages() -> None:
    """Messages with empty content are ignored."""
    interface = DiscordInterface(DiscordConfig(token="test"))
    agent = _make_mock_agent()

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="")
        await interface._process_message(msg)

        # send_message should NOT have been called
        assert not mock_adapter.send_message.called


@pytest.mark.asyncio
async def test_responds_to_regular_message() -> None:
    """Non-mention messages trigger agent when mention_only is False."""
    interface = DiscordInterface(DiscordConfig(mention_only=False))
    agent = _make_mock_agent([AgentTextDelta(text="Hi!"), AgentDone()])

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="hello bot")
        await interface._process_message(msg)

        assert mock_adapter.send_message.called
        assert mock_adapter.edit_message.called


@pytest.mark.asyncio
async def test_mention_filter_blocks_non_mentions() -> None:
    """With mention_only=True, messages without mentions are ignored."""
    interface = DiscordInterface(DiscordConfig(mention_only=True))
    agent = _make_mock_agent()

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="hello bot")  # No mention
        await interface._process_message(msg)

        assert not mock_adapter.send_message.called


# ---------------------------------------------------------------------------
# Slash commands
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_slash_resets_channel_session() -> None:
    """/new clears the channel's conversation history."""
    interface = DiscordInterface(DiscordConfig())
    agent = _make_mock_agent()

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        # First populate history on the channel's own Session (spctr-47)
        session = interface._channel_session(12345)
        session.session.history.append(
            Message(role="user", content=[TextBlock(text="hi")])
        )
        assert len(session.session.history) == 1

        msg = _make_mock_message(content="/new", channel_id=12345)
        await interface._process_message(msg)

        assert session.session.history == []


@pytest.mark.asyncio
async def test_slash_help_sends_help_text() -> None:
    """/help sends the help text to the channel."""
    interface = DiscordInterface(DiscordConfig())
    agent = _make_mock_agent()

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="/help")
        await interface._process_message(msg)

        call_args = mock_adapter.send_message.call_args
        assert "/ask" in call_args[0][1]


@pytest.mark.asyncio
async def test_slash_hb_posts_probe_without_agent() -> None:
    """/hb runs the Harbinger probe and posts it, bypassing the agent."""
    interface = DiscordInterface(DiscordConfig())
    agent = _make_mock_agent()

    with patch(
        "spctr.interfaces.discord.interface.DiscordBotAdapter"
    ) as MockAdapter, patch(
        "spctr.interfaces.discord.interface.probe_harbinger_status",
        new=AsyncMock(return_value="```\nLive slots: busy=1\n```"),
    ) as mock_probe:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="/hb", channel_id=777)
        await interface._process_message(msg)

        mock_probe.assert_awaited_once()
        sent = mock_adapter.send_message.call_args[0][1]
        assert "Live slots: busy=1" in sent
        # Bypasses the LLM: the agent path would first post "⏳ Thinking…"
        # and send multiple messages; the probe posts exactly one.
        assert mock_adapter.send_message.call_count == 1
        thinking_sent = any(
            "Thinking" in c.args[1] for c in mock_adapter.send_message.call_args_list
        )
        assert not thinking_sent


# ---------------------------------------------------------------------------
# Agent stream integration
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_stream_collects_text_and_sends_final() -> None:
    """Text deltas are collected, final response edits the thinking message."""
    interface = DiscordInterface(DiscordConfig())
    events = [
        AgentTextDelta(text="Hello"),
        AgentTextDelta(text=", "),
        AgentTextDelta(text="world!"),
        AgentDone(tool_calls_executed=0),
    ]
    agent = _make_mock_agent(events)

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="say hello", channel_id=54321)
        await interface._process_message(msg)

        # Final edit should contain the complete response
        edit_calls = mock_adapter.edit_message.call_args_list
        assert len(edit_calls) > 0
        final_content = edit_calls[-1][0][2]
        assert "Hello, world!" in final_content


@pytest.mark.asyncio
async def test_history_isolated_per_channel() -> None:
    """Each channel maintains its own conversation history."""
    interface = DiscordInterface(DiscordConfig())
    agent = _make_mock_agent([AgentTextDelta(text="OK"), AgentDone()])

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        # Message in channel 1
        await interface._process_message(_make_mock_message(content="msg1", channel_id=1))
        s1 = interface._session_map.get_or_create(1)
        assert len(s1.session.history) == 2  # user + assistant

        # Message in channel 2
        await interface._process_message(_make_mock_message(content="msg2", channel_id=2))
        s2 = interface._session_map.get_or_create(2)
        assert len(s2.session.history) == 2

        # Channel 1 should still have its own history
        assert s1.session.history[0].content[0].text == "msg1"
        assert s2.session.history[0].content[0].text == "msg2"


@pytest.mark.asyncio
async def test_long_response_chunked() -> None:
    """Responses over max_message_length are split into multiple messages."""
    interface = DiscordInterface(DiscordConfig(max_message_length=100))
    long_text = "x" * 250
    agent = _make_mock_agent([AgentTextDelta(text=long_text), AgentDone()])

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="tell me something long")
        await interface._process_message(msg)

        # Should have at least an edit + extra send messages
        assert mock_adapter.send_message.call_count >= 1
        assert mock_adapter.edit_message.call_count >= 1


@pytest.mark.asyncio
async def test_agent_error_handled_gracefully() -> None:
    """Agent errors don't crash the interface; error message is sent."""
    async def _failing_stream(text: str, images: list[Any] | None = None) -> Any:
        yield AgentTextDelta(text="partial")
        raise RuntimeError("LLM is down")

    agent = _seed_resume_doubles(MagicMock())
    agent.history = []
    agent.session_id = "test"
    agent._turn_events = _failing_stream

    interface = DiscordInterface(DiscordConfig())

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="hello")
        await interface._process_message(msg)

        # Should have edited the thinking message with error
        edit_calls = mock_adapter.edit_message.call_args_list
        assert len(edit_calls) > 0
        final_content = edit_calls[-1][0][2]
        assert "Error" in final_content


@pytest.mark.asyncio
async def test_slash_ask_routes_to_agent() -> None:
    """/ask with content routes through the agent."""
    interface = DiscordInterface(DiscordConfig())
    agent = _make_mock_agent([AgentTextDelta(text="Answer"), AgentDone()])

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="/ask what is the weather?")
        await interface._process_message(msg)

        # send_message should have been called (thinking message + final)
        assert mock_adapter.send_message.called


@pytest.mark.asyncio
async def test_slash_ask_resolves_thread_channel() -> None:
    """/ask resolves the target channel through _resolve_target_channel,
    so it routes to the thread when auto_thread is enabled.

    Regression: previously /ask sent to the raw message channel (parent),
    bypassing thread resolution. This caused messages to split across
    parent and thread.
    """
    parent_id = 11111
    thread_id = 22222
    interface = DiscordInterface(DiscordConfig(auto_thread=True))
    agent = _make_mock_agent([AgentTextDelta(text="Answer"), AgentDone()])

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter(is_thread=False)
        MockAdapter.return_value = mock_adapter
        # Pre-link the parent to a thread
        mock_adapter.create_thread = AsyncMock(return_value=thread_id)

        await interface.start(agent)

        msg = _make_mock_message(content="/ask what is the weather?", channel_id=parent_id)
        await interface._process_message(msg)

        # The parent-channel mention creates a fresh thread; send_message
        # should target that THREAD, not the parent.
        send_calls = mock_adapter.send_message.call_args_list
        for call in send_calls:
            target_channel = call[0][0]
            assert target_channel == thread_id, (
                f"/ask sent to channel {target_channel} instead of thread {thread_id}"
            )


@pytest.mark.asyncio
async def test_tool_events_merged_into_thinking_message() -> None:
    """Tool start/result events accumulate in the thinking message itself,
    not a separate tool-log message.

    Regression: previously each tool event sent a separate embed message,
    then a separate tool-log message. Now everything lives in one message.
    """
    interface = DiscordInterface(DiscordConfig(tool_embed_enabled=True))
    events = [
        AgentToolStart(tool_id="t1", name="grep", input={"pattern": "test"}),
        AgentToolResult(tool_id="t1", name="grep", content="found it", is_error=False),
        AgentToolStart(tool_id="t2", name="file_read", input={"path": "x.py"}),
        AgentToolResult(tool_id="t2", name="file_read", content="contents", is_error=False),
        AgentTextDelta(text="Done"),
        AgentDone(),
    ]
    agent = _make_mock_agent(events)

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="search for something")
        await interface._process_message(msg)

        # send_embed should NOT be called (no embeds, plain text in thinking msg)
        assert not mock_adapter.send_embed.called

        # Only ONE send_message call: the "⏳ Thinking..." placeholder.
        # Tool lines are flushed via edit_message, not separate sends.
        send_calls = [c for c in mock_adapter.send_message.call_args_list]
        assert mock_adapter.send_message.call_count == 1
        assert send_calls[0][0][1] == "⏳ Thinking..."

        # The thinking message was edited to include tool lines
        edit_calls = mock_adapter.edit_message.call_args_list
        tool_edits = [c for c in edit_calls if "▶" in c[0][2]]
        assert len(tool_edits) > 0, "Expected at least one edit containing tool lines"

        # Verify tool lines accumulated (last tool edit should have all events)
        last_tool_content = tool_edits[-1][0][2]
        assert "`grep`" in last_tool_content
        assert "`file_read`" in last_tool_content
        assert "✓" in last_tool_content  # tool success marker


@pytest.mark.asyncio
async def test_interleaved_text_and_tools_do_not_clobber() -> None:
    """In-progress edits show tool lines AND streamed text together.

    Regression (the "edited back and forth" bug): the tool path rendered
    "tool lines + Thinking..." while the text path rendered "text + ...",
    each on the SAME thinking message. Interleaved events made the message
    flip between tool-only and text-only content. Now both funnel through a
    single renderer, so any in-progress edit carrying the streamed text must
    also still carry the accumulated tool lines.
    """
    interface = DiscordInterface(DiscordConfig(tool_embed_enabled=True))
    events = [
        AgentToolStart(tool_id="t1", name="grep", input={"pattern": "x"}),
        AgentToolResult(tool_id="t1", name="grep", content="hit", is_error=False),
        AgentTextDelta(text="Answer"),
        AgentDone(),
    ]
    agent = _make_mock_agent(events)

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="search then answer", channel_id=4242)
        await interface._process_message(msg)

        edit_contents = [c[0][2] for c in mock_adapter.edit_message.call_args_list]

        # Every IN-PROGRESS edit (marked with "...") that shows the streamed
        # text must also retain the tool line — never one without the other.
        in_progress_with_text = [c for c in edit_contents if "Answer..." in c]
        assert in_progress_with_text, "Expected an in-progress edit carrying the streamed text"
        for content in in_progress_with_text:
            assert "`grep`" in content, (
                f"In-progress edit dropped tool lines: {content!r} "
                f"(the back-and-forth clobber bug)"
            )


@pytest.mark.asyncio
async def test_tool_log_suppressed_when_disabled() -> None:
    """When tool_embed_enabled=False, no tool log messages are sent."""
    interface = DiscordInterface(DiscordConfig(tool_embed_enabled=False))
    events = [
        AgentToolStart(tool_id="t1", name="search", input={"q": "test"}),
        AgentToolResult(tool_id="t1", name="search", content="result", is_error=False),
        AgentTextDelta(text="Done"),
        AgentDone(),
    ]
    agent = _make_mock_agent(events)

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="search for something")
        await interface._process_message(msg)

        # Only the "⏳ Thinking..." message should be sent (no tool log)
        send_calls = mock_adapter.send_message.call_args_list
        thinking_sends = [c for c in send_calls if c[0][1] == "⏳ Thinking..."]
        assert len(thinking_sends) == 1
        # No additional messages beyond thinking + final answer path
        non_thinking_sends = [c for c in send_calls if c[0][1] != "⏳ Thinking..."]
        assert len(non_thinking_sends) == 0


# ---------------------------------------------------------------------------
# Streaming edit race condition
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_streaming_edit_does_not_overwrite_final_message() -> None:
    """The last streaming edit (with '...') must not overwrite the finalized message.

    Regression test: when the stream ends quickly, a pending ensure_future
    from _maybe_edit_stream could resolve after finalization and overwrite
    the clean final text with the '...' version.
    """
    import asyncio

    interface = DiscordInterface(
        DiscordConfig(edit_stream_interval=0.1, max_message_length=2000)
    )
    events = [
        AgentTextDelta(text="Hey"),
        AgentDone(tool_calls_executed=0),
    ]
    agent = _make_mock_agent(events)

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        msg = _make_mock_message(content="heya", channel_id=54321)
        await interface._process_message(msg)

        # The LAST edit_message call must be the clean final text (no "...")
        edit_calls = mock_adapter.edit_message.call_args_list
        assert len(edit_calls) > 0
        final_content = edit_calls[-1][0][2]
        assert final_content == "Hey", (
            f"Final message was '{final_content}' — the '...' streaming edit "
            f"overwrote the clean final text (race condition not fixed)"
        )
        assert "..." not in final_content


@pytest.mark.asyncio
async def test_cancel_pending_stream_edit_clears_future() -> None:
    """_cancel_pending_stream_edit cancels the tracked future."""
    import asyncio

    interface = DiscordInterface()

    # Simulate a pending future
    future: asyncio.Future[None] = asyncio.get_event_loop().create_future()
    interface._pending_stream_edit = future

    interface._cancel_pending_stream_edit()

    assert future.cancelled()
    assert interface._pending_stream_edit is None


# ---------------------------------------------------------------------------
# Thread-aware mention bypass
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mention_bypassed_in_thread_with_active_session() -> None:
    """Inside a thread where the agent has an active session, skip the mention check.

    When auto_thread is enabled and mention_only is True, the first message
    in a parent channel must mention the bot. But once inside a thread with
    an active session, follow-up messages should not require a mention.
    """
    thread_id = 99999
    interface = DiscordInterface(DiscordConfig(mention_only=True))
    agent = _make_mock_agent([AgentTextDelta(text="Follow-up answer"), AgentDone()])

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter(is_thread=True)
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        # Pre-create the session so the thread is recognized as "active"
        interface._session_map.get_or_create(thread_id)

        # Message WITHOUT mention in the thread
        msg = _make_mock_message(content="what about the other thing?", channel_id=thread_id)
        await interface._process_message(msg)

        # Should have responded (mention bypassed because active thread session)
        assert mock_adapter.send_message.called


@pytest.mark.asyncio
async def test_mention_still_required_in_thread_without_session() -> None:
    """A thread with no active session still requires a mention.

    If the bot hasn't started a conversation in a thread (no session exists),
    mention_only still applies.
    """
    thread_id = 77777
    interface = DiscordInterface(DiscordConfig(mention_only=True))
    agent = _make_mock_agent()

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter(is_thread=True)
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        # No session created for this thread_id
        msg = _make_mock_message(content="hello", channel_id=thread_id)
        await interface._process_message(msg)

        # Should NOT respond — no session, still needs mention
        assert not mock_adapter.send_message.called


@pytest.mark.asyncio
async def test_mention_still_required_in_parent_channel() -> None:
    """Parent channels always require a mention when mention_only is True,
    regardless of whether a thread session exists for them.
    """
    parent_id = 11111
    thread_id = 22222
    interface = DiscordInterface(DiscordConfig(mention_only=True))
    agent = _make_mock_agent()

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        # Parent channel is NOT a thread
        mock_adapter = _make_mock_adapter(is_thread=False)
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        # A parent channel with no mention must not respond, regardless of
        # any prior thread activity.
        interface._session_map.get_or_create(thread_id)

        msg = _make_mock_message(content="no mention here", channel_id=parent_id)
        await interface._process_message(msg)

        assert not mock_adapter.send_message.called


@pytest.mark.asyncio
async def test_mention_bypass_not_applied_when_mention_only_false() -> None:
    """When mention_only is False, the bypass is irrelevant — all messages respond."""
    interface = DiscordInterface(DiscordConfig(mention_only=False))
    agent = _make_mock_agent([AgentTextDelta(text="OK"), AgentDone()])

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter(is_thread=False)
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        # No session, not a thread, mention_only=False → still responds
        msg = _make_mock_message(content="anything at all", channel_id=55555)
        await interface._process_message(msg)

        assert mock_adapter.send_message.called


# ---------------------------------------------------------------------------
# /status — real session info
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_slash_status_renders_session_info() -> None:
    """/status renders real per-channel session info (session_id + message count).

    Regression: previously /status returned a dead stub string that the
    interface never rendered. Now it shows actual session data.
    """
    channel_id = 77777
    interface = DiscordInterface(DiscordConfig())
    agent = _make_mock_agent()

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)

        # Pre-populate the channel Session's history (spctr-47: Message
        # objects on the Session, not dicts on the map entry)
        session = interface._channel_session(channel_id)
        session.session.history.append(
            Message(role="user", content=[TextBlock(text="hello")]))
        session.session.history.append(
            Message(role="assistant", content=[TextBlock(text="hi")]))

        msg = _make_mock_message(content="/status", channel_id=channel_id)
        await interface._process_message(msg)

        # The status response should contain the session ID and message count
        sent = mock_adapter.send_message.call_args[0][1]
        assert "discord-77777" in sent
        assert "2" in sent  # 2 messages in history
        assert "Session" in sent
        assert "Messages" in sent


# ---------------------------------------------------------------------------
# Native slash commands (_handle_slash) — interactions gateway path
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_long_run_progress_shows_latest_activity_not_frozen_head() -> None:
    """In-progress edits must show the LATEST activity on a long, overflowing run.

    Regression ("40 minutes of no visibility"): the progress message
    head-truncated to max_message_length. Once accumulated tool lines first
    exceeded the limit, every later edit kept the STALE head and dropped the
    newest tool activity and streamed text. The tail-window fix keeps the end,
    so the final in-progress edit reflects the most recent events.
    """
    # Small limit so a handful of tool events overflows it deterministically.
    interface = DiscordInterface(
        DiscordConfig(tool_embed_enabled=True, max_message_length=200)
    )
    events = [
        AgentToolStart(tool_id=f"t{i}", name=f"tool_{i:02d}", input={"n": i})
        for i in range(40)
    ]
    events.append(AgentTextDelta(text="FINAL_ANSWER"))
    events.append(AgentDone())
    agent = _make_mock_agent(events)

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter

        await interface.start(agent)
        msg = _make_mock_message(content="do a long run", channel_id=7777)
        await interface._process_message(msg)

        edit_contents = [c[0][2] for c in mock_adapter.edit_message.call_args_list]

        # Every in-progress edit stays within the configured limit.
        in_progress = [c for c in edit_contents if c.endswith("...")]
        assert in_progress, "expected in-progress edits"
        for content in in_progress:
            assert len(content) <= 200

        # The last in-progress edit (before finalization) must carry the LATEST
        # tool activity, not the frozen earliest tools.
        last_in_progress = in_progress[-1]
        assert "tool_39" in last_in_progress, "latest tool activity was dropped"
        assert "tool_00" not in last_in_progress, "frozen on stale head"


def _make_mock_interaction(channel_id: int = 12345) -> MagicMock:
    """Create a mock discord.py Interaction for slash-command tests."""
    interaction = MagicMock()
    interaction.channel_id = channel_id
    channel = MagicMock()
    channel.id = channel_id
    interaction.channel = channel
    return interaction


async def _started_interface(config: DiscordConfig, agent: Any) -> tuple:
    """Start an interface against a mocked adapter and return (interface, adapter)."""
    interface = DiscordInterface(config)
    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter
        await interface.start(agent)
    return interface, mock_adapter


@pytest.mark.asyncio
async def test_start_wires_the_slash_handler() -> None:
    """start() must register _handle_slash so native commands reach the interface."""
    interface, mock_adapter = await _started_interface(DiscordConfig(), _make_mock_agent())
    mock_adapter.set_slash_handler.assert_called_once_with(interface._handle_slash)


@pytest.mark.asyncio
async def test_slash_help_responds_via_interaction() -> None:
    """/help slash command answers through the interaction, not a channel message."""
    interface, mock_adapter = await _started_interface(DiscordConfig(), _make_mock_agent())

    await interface._handle_slash("help", "", _make_mock_interaction())

    sent = mock_adapter.interaction_send.call_args[0][1]
    assert "/ask" in sent
    mock_adapter.send_message.assert_not_called()


@pytest.mark.asyncio
async def test_slash_reset_clears_session_via_interaction() -> None:
    """/new slash command clears channel history and confirms via interaction."""
    interface, mock_adapter = await _started_interface(DiscordConfig(), _make_mock_agent())
    session = interface._channel_session(12345)
    session.session.history.append(
        Message(role="user", content=[TextBlock(text="hi")]))

    await interface._handle_slash("reset", "", _make_mock_interaction(12345))

    assert session.session.history == []
    mock_adapter.interaction_send.assert_awaited()


@pytest.mark.asyncio
async def test_slash_status_reports_session_via_interaction() -> None:
    """/status slash command renders real session info through the interaction."""
    agent = _make_mock_agent()
    interface, mock_adapter = await _started_interface(DiscordConfig(), agent)
    session = interface._channel_session(555)
    session.session.history.append(
        Message(role="user", content=[TextBlock(text="hi")]))

    await interface._handle_slash("status", "", _make_mock_interaction(555))

    sent = mock_adapter.interaction_send.call_args[0][1]
    assert session.session_id in sent
    assert "Messages" in sent


@pytest.mark.asyncio
async def test_slash_hb_defers_then_posts_probe() -> None:
    """/hb slash command defers (probe is slow) then posts the probe output."""
    interface, mock_adapter = await _started_interface(DiscordConfig(), _make_mock_agent())

    with patch(
        "spctr.interfaces.discord.interface.probe_harbinger_status",
        new=AsyncMock(return_value="```\nLive slots: busy=1\n```"),
    ):
        await interface._handle_slash("hb", "", _make_mock_interaction(777))

    mock_adapter.interaction_defer.assert_awaited_once()
    sent = mock_adapter.interaction_send.call_args[0][1]
    assert "Live slots" in sent


@pytest.mark.asyncio
async def test_slash_ask_anchors_then_routes_to_agent() -> None:
    """/ask slash command echoes the prompt as an anchor and runs the agent."""
    interface, mock_adapter = await _started_interface(DiscordConfig(), _make_mock_agent())

    with patch.object(interface, "_process_through_agent", new=AsyncMock()) as proc:
        await interface._handle_slash("ask", "what is the weather?", _make_mock_interaction(42))

    anchor = mock_adapter.interaction_send.call_args[0][1]
    assert "what is the weather?" in anchor
    proc.assert_awaited_once_with("what is the weather?", 42, None)


@pytest.mark.asyncio
async def test_slash_ask_without_text_warns_and_skips_agent() -> None:
    """/ask with empty text must warn and never invoke the agent."""
    interface, mock_adapter = await _started_interface(DiscordConfig(), _make_mock_agent())

    with patch.object(interface, "_process_through_agent", new=AsyncMock()) as proc:
        await interface._handle_slash("ask", "   ", _make_mock_interaction())

    proc.assert_not_awaited()
    mock_adapter.interaction_send.assert_awaited()


@pytest.mark.asyncio
async def test_slash_respects_channel_allowlist() -> None:
    """Slash commands enforce the same channel allowlist as the message path."""
    config = DiscordConfig(channels=[111])
    interface, mock_adapter = await _started_interface(config, _make_mock_agent())
    mock_adapter.access_allowed.return_value = False

    with patch.object(interface, "_process_through_agent", new=AsyncMock()) as proc:
        await interface._handle_slash("ask", "hi", _make_mock_interaction(999))

    proc.assert_not_awaited()
    sent = mock_adapter.interaction_send.call_args[0][1]
    assert "user, server, or channel" in sent


@pytest.mark.asyncio
async def test_denied_slash_skips_agent_config_area_and_execution() -> None:
    """The shared gate must run before all slash-command work."""
    interface, mock_adapter = await _started_interface(DiscordConfig(), _make_mock_agent())
    mock_adapter.access_allowed.return_value = False

    with patch.object(interface, "_apply_agent_config") as apply, patch.object(
        interface, "_stamp_area"
    ) as stamp, patch.object(
        interface, "_process_through_agent", new=AsyncMock()
    ) as process:
        await interface._handle_slash("ask", "hi", _make_mock_interaction())

    apply.assert_not_called()
    stamp.assert_not_called()
    process.assert_not_awaited()
    mock_adapter.interaction_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_allowed_slash_applies_config_and_executes() -> None:
    interface, mock_adapter = await _started_interface(DiscordConfig(), _make_mock_agent())

    with patch.object(interface, "_apply_agent_config") as apply, patch.object(
        interface, "_process_through_agent", new=AsyncMock()
    ) as process:
        await interface._handle_slash("ask", "hi", _make_mock_interaction(73))

    apply.assert_called_once()
    process.assert_awaited_once_with("hi", 73, None)


@pytest.mark.asyncio
async def test_native_slash_uses_real_shared_parent_channel_gate() -> None:
    """A listed parent admits a thread, while another parent remains denied."""
    config = DiscordConfig(channels=[111])
    interface = DiscordInterface(config)
    interface._agent = _make_mock_agent()
    adapter = DiscordBotAdapter(config)
    adapter.interaction_send = AsyncMock()
    interface._adapter = adapter
    allowed_thread = MagicMock()
    allowed_thread.user.id = 1
    allowed_thread.guild_id = 2
    allowed_thread.channel_id = 999
    allowed_thread.channel.id = 999
    allowed_thread.channel.parent.id = 111
    denied_thread = MagicMock()
    denied_thread.user.id = 1
    denied_thread.guild_id = 2
    denied_thread.channel_id = 998
    denied_thread.channel.id = 998
    denied_thread.channel.parent.id = 222

    with patch.object(interface, "_stamp_area"), patch.object(
        interface, "_process_through_agent", new=AsyncMock()
    ) as process:
        await interface._handle_slash("ask", "allowed", allowed_thread)
        await interface._handle_slash("ask", "denied", denied_thread)

    process.assert_awaited_once_with("allowed", 999, None)
    assert adapter.interaction_send.await_count == 2



# ---------------------------------------------------------------------------
# /model — interface wiring (reads live config, writes the pointer file)
# ---------------------------------------------------------------------------

from spctr.config import AgentConfig, ModelConfig, SpctrConfig  # noqa: E402
from spctr.config_source import SpctrConfigSource  # noqa: E402
from spctr.interfaces.discord.config_source import DiscordConfigView  # noqa: E402


def _spctr_with_models(active: str = "default") -> SpctrConfig:
    return SpctrConfig(
        agent=AgentConfig(name="t"),
        models={
            "default": ModelConfig(model="m-default", base_url="http://default/v1"),
            "fast": ModelConfig(model="m-fast", base_url="http://fast/v1"),
        },
        pipeline={"layers": []},
        active_model=active,
        discord=DiscordConfig(token="t"),
    )


def _view_interface(active: str = "default") -> DiscordInterface:
    source = SpctrConfigSource.static(_spctr_with_models(active))
    return DiscordInterface(config_source=DiscordConfigView(source))


@pytest.mark.asyncio
async def test_model_command_lists_models() -> None:
    interface = _view_interface()
    out = await interface._model_command("")
    assert "`default`" in out and "`fast`" in out
    assert "← active" in out


@pytest.mark.asyncio
async def test_model_command_writes_pointer_on_switch(tmp_path, monkeypatch) -> None:
    pointer = tmp_path / "active_model"
    monkeypatch.setenv("SR2_ACTIVE_MODEL_FILE", str(pointer))
    interface = _view_interface()

    out = await interface._model_command("fast")

    assert "Switched to" in out and "fast" in out
    assert pointer.read_text() == "fast\n"


@pytest.mark.asyncio
async def test_model_command_refuses_when_no_pointer(monkeypatch) -> None:
    monkeypatch.delenv("SR2_ACTIVE_MODEL_FILE", raising=False)
    interface = _view_interface()

    out = await interface._model_command("fast")

    assert "SR2_ACTIVE_MODEL_FILE" in out


@pytest.mark.asyncio
async def test_model_command_rejects_unknown_without_writing(tmp_path, monkeypatch) -> None:
    pointer = tmp_path / "active_model"
    monkeypatch.setenv("SR2_ACTIVE_MODEL_FILE", str(pointer))
    interface = _view_interface()

    out = await interface._model_command("ghost")

    assert "Unknown model" in out
    assert not pointer.exists()


@pytest.mark.asyncio
async def test_model_command_unavailable_without_whole_config() -> None:
    # A plain DiscordConfigSource carries no SpctrConfig, so /model can't run.
    source = DiscordConfigSource(lambda: DiscordConfig(token="t"), DiscordConfig(token="t"))
    interface = DiscordInterface(config_source=source)

    out = await interface._model_command("fast")

    assert "isn't available" in out


# ---------------------------------------------------------------------------
# /stop — cancel the in-flight agent run
# ---------------------------------------------------------------------------

import asyncio  # noqa: E402


@pytest.mark.asyncio
async def test_stop_with_no_active_run_reports_idle() -> None:
    interface = DiscordInterface(DiscordConfig())
    out = await interface._stop_command(555)
    assert "Nothing is running" in out


@pytest.mark.asyncio
async def test_run_agent_tracks_and_clears_the_task() -> None:
    """A completed run leaves no dangling entry in _active_runs."""
    interface = DiscordInterface(DiscordConfig(mention_only=False))
    agent = _make_mock_agent([AgentTextDelta(text="hi"), AgentDone()])

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        MockAdapter.return_value = _make_mock_adapter()
        await interface.start(agent)

        await interface._run_agent("hello", 12345)

        assert 12345 not in interface._active_runs


@pytest.mark.asyncio
async def test_stop_cancels_active_run_and_finalizes_partial() -> None:
    """/stop mid-stream cancels the run, renders the partial + a stop note,
    and keeps channel history paired."""
    channel = 12345
    first_delta = asyncio.Event()

    async def _blocking_stream(text: str, images: list[Any] | None = None):
        yield AgentTextDelta(text="partial answer")
        first_delta.set()
        await asyncio.Event().wait()  # block until cancelled
        yield AgentDone()  # never reached

    interface = DiscordInterface(DiscordConfig(mention_only=False))
    agent = _make_mock_agent()
    agent._turn_events = _blocking_stream

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter
        await interface.start(agent)

        run = asyncio.ensure_future(interface._run_agent("go", channel))
        await first_delta.wait()  # ensure the stream has produced partial text
        assert channel in interface._active_runs

        out = await interface._stop_command(channel)
        assert "Stopping" in out

        await run  # _run_agent swallows CancelledError and finalizes

        # The run task is cleared.
        assert channel not in interface._active_runs
        # The thinking message was edited to show the stop note.
        edits = [c.args for c in mock_adapter.edit_message.call_args_list]
        assert any("Stopped" in a[2] for a in edits)
        # History stays paired: user turn + an assistant turn.
        session = interface._session_map.get_or_create(channel)
        roles = [m.role for m in session.session.history]
        assert roles[-2:] == ["user", "assistant"]


# ---------------------------------------------------------------------------
# /area (show) and /retry — obsidian-fqps.5
# ---------------------------------------------------------------------------

from spctr.core import RunContext, RunMode  # noqa: E402


def _agent_with_area(area: str) -> MagicMock:
    """A mock agent whose run_context carries a resolved area."""
    agent = _make_mock_agent()
    agent.run_context = RunContext(
        interface="discord", mode=RunMode.INTERACTIVE, source=None, area=area
    )
    return agent


@pytest.mark.asyncio
async def test_area_command_reports_resolved_area() -> None:
    """/area (text-prefix) shows the area the channel resolves to."""
    channel_id = 4242
    interface = DiscordInterface(DiscordConfig())
    agent = _agent_with_area("normandy")

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter
        await interface.start(agent)

        msg = _make_mock_message(content="/area", channel_id=channel_id)
        await interface._process_message(msg)

        sent = mock_adapter.send_message.call_args[0][1]
        assert "normandy" in sent


@pytest.mark.asyncio
async def test_slash_area_reports_via_interaction() -> None:
    """/area (native) answers through the interaction with the resolved area."""
    agent = _agent_with_area("grindforge")
    interface, mock_adapter = await _started_interface(DiscordConfig(), agent)

    await interface._handle_slash("area", "", _make_mock_interaction(555))

    sent = mock_adapter.interaction_send.call_args[0][1]
    assert "grindforge" in sent
    mock_adapter.send_message.assert_not_called()


@pytest.mark.asyncio
async def test_retry_reruns_last_user_message() -> None:
    """/retry (text-prefix) trims the last turn and re-runs its user message."""
    channel_id = 700
    interface = DiscordInterface(DiscordConfig())
    agent = _make_mock_agent()

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        MockAdapter.return_value = _make_mock_adapter()
        await interface.start(agent)

        session = interface._channel_session(channel_id)
        session.session.history.append(
            Message(role="user", content=[TextBlock(text="hello")]))
        session.session.history.append(
            Message(role="assistant", content=[TextBlock(text="hi")]))

        with patch.object(interface, "_run_agent", new=AsyncMock()) as run:
            msg = _make_mock_message(content="/retry", channel_id=channel_id)
            await interface._process_message(msg)

        run.assert_awaited_once_with("hello", channel_id, None)
        # The recalled turn (user + its reply) is dropped so the rerun does not
        # duplicate it; _run_agent (patched here) would re-append the user turn.
        assert session.session.history == []


@pytest.mark.asyncio
async def test_retry_with_no_history_reports_nothing() -> None:
    """/retry with an empty channel history reports there is nothing to retry."""
    channel_id = 701
    interface = DiscordInterface(DiscordConfig())
    agent = _make_mock_agent()

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter()
        MockAdapter.return_value = mock_adapter
        await interface.start(agent)

        with patch.object(interface, "_run_agent", new=AsyncMock()) as run:
            msg = _make_mock_message(content="/retry", channel_id=channel_id)
            await interface._process_message(msg)

        run.assert_not_awaited()
        sent = mock_adapter.send_message.call_args[0][1]
        assert "Nothing to retry" in sent


@pytest.mark.asyncio
async def test_slash_retry_reruns_last_user_message() -> None:
    """/retry (native) anchors the recalled prompt and re-runs the agent."""
    channel_id = 800
    agent = _make_mock_agent()
    interface, mock_adapter = await _started_interface(DiscordConfig(), agent)

    session = interface._channel_session(channel_id)
    session.session.history.append(
        Message(role="user", content=[TextBlock(text="again?")]))
    session.session.history.append(
        Message(role="assistant", content=[TextBlock(text="sure")]))

    with patch.object(interface, "_run_agent", new=AsyncMock()) as run:
        await interface._handle_slash("retry", "", _make_mock_interaction(channel_id))

    run.assert_awaited_once_with("again?", channel_id, None)
    anchor = mock_adapter.interaction_send.call_args[0][1]
    assert "again?" in anchor
    assert session.session.history == []


@pytest.mark.asyncio
async def test_slash_retry_with_no_history_reports_nothing() -> None:
    """/retry (native) with no history reports there is nothing to retry."""
    agent = _make_mock_agent()
    interface, mock_adapter = await _started_interface(DiscordConfig(), agent)

    with patch.object(interface, "_run_agent", new=AsyncMock()) as run:
        await interface._handle_slash("retry", "", _make_mock_interaction(801))

    run.assert_not_awaited()
    sent = mock_adapter.interaction_send.call_args[0][1]
    assert "Nothing to retry" in sent


# ---------------------------------------------------------------------------
# Inbound attachment ingest (spc-1143)
# ---------------------------------------------------------------------------

def _make_capturing_agent() -> tuple[MagicMock, list[str]]:
    """Mock agent whose stream_message records the prompt text it receives."""
    agent = _seed_resume_doubles(MagicMock())
    agent.history = []
    agent.session_id = "discord-attach-test"
    captured: list[str] = []

    async def _stream(text: str, images: list[Any] | None = None) -> Any:
        captured.append(text)
        yield AgentTextDelta(text="ok")
        yield AgentDone(tool_calls_executed=0)

    agent._turn_events = _stream
    return agent, captured


def _make_attachment(
    filename: str = "crash.log",
    size: int = 1234,
    content_type: str = "text/plain",
    url: str = "https://cdn.discordapp.com/attachments/1/crash.log",
) -> MagicMock:
    att = MagicMock()
    att.filename = filename
    att.size = size
    att.content_type = content_type
    att.url = url
    return att


def _make_message_with_attachments(
    content: str,
    attachments: list[MagicMock] | None,
    author_name: str = "gui",
    channel_id: int = 12345,
) -> MagicMock:
    """Mock discord.Message with a real list of attachment mocks."""
    message = MagicMock()
    message.content = content
    # A real list — the ingest only treats list/tuple as attachments.
    message.attachments = attachments if attachments is not None else []

    channel = MagicMock()
    channel.id = channel_id
    message.channel = channel

    author = MagicMock()
    author.name = author_name
    author.display_name = author_name
    message.author = author
    return message


@pytest.mark.asyncio
async def test_attachment_prompt_names_path_size_type(tmp_path) -> None:
    """A text+attachment turn downloads the file and names it in the prompt."""
    agent, captured = _make_capturing_agent()
    interface, _ = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(tmp_path / "inbox")), agent
    )

    msg = _make_message_with_attachments(
        "why does this happen?", [_make_attachment()]
    )
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", FakeSession
    ):
        await interface._process_message(msg)

    expected = tmp_path / "inbox" / "gui" / "crash.log"
    assert expected.read_bytes() == b"attachment-bytes"
    prompt = captured[0]
    assert str(expected) in prompt
    assert "crash.log | 1234 bytes | text/plain" in prompt


@pytest.mark.asyncio
async def test_attachments_header_default_names_block_in_prompt(tmp_path) -> None:
    """Default config renders the block under the 'Attachments:' header."""
    agent, captured = _make_capturing_agent()
    interface, _ = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(tmp_path / "inbox")), agent
    )

    msg = _make_message_with_attachments("check this", [_make_attachment()])
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", FakeSession
    ):
        await interface._process_message(msg)

    prompt = captured[0]
    assert "Attachments:" in prompt


@pytest.mark.asyncio
async def test_attachments_header_override_lands_in_prompt(tmp_path) -> None:
    """spc-1145: the block header is config text, varied per deployment."""
    agent, captured = _make_capturing_agent()
    interface, _ = await _started_interface(
        DiscordConfig(
            token="t",
            inbox_dir=str(tmp_path / "inbox"),
            attachments_header="Dateien:",
        ),
        agent,
    )

    msg = _make_message_with_attachments("check this", [_make_attachment()])
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", FakeSession
    ):
        await interface._process_message(msg)

    prompt = captured[0]
    assert "Dateien:" in prompt
    assert "Attachments:" not in prompt


@pytest.mark.asyncio
async def test_attachment_only_with_mention_triggers_turn(tmp_path) -> None:
    """An attachment-only message with a mention triggers a turn (FR 2)."""
    agent, captured = _make_capturing_agent()
    interface, mock_adapter = await _started_interface(
        DiscordConfig(token="t", mention_only=True, inbox_dir=str(tmp_path / "inbox")),
        agent,
    )

    msg = _make_message_with_attachments("<@11111>", [_make_attachment()])
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", FakeSession
    ):
        await interface._process_message(msg)

    assert mock_adapter.send_message.called
    assert "crash.log" in captured[0]


@pytest.mark.asyncio
async def test_attachment_without_mention_no_turn_no_download(tmp_path) -> None:
    """A non-responding context with an attachment: no turn, no download."""
    agent, captured = _make_capturing_agent()
    interface, mock_adapter = await _started_interface(
        DiscordConfig(token="t", mention_only=True, inbox_dir=str(tmp_path / "inbox")),
        agent,
    )

    msg = _make_message_with_attachments("", [_make_attachment()])
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", FakeSession
    ):
        await interface._process_message(msg)

    assert not mock_adapter.send_message.called
    assert captured == []
    assert not (tmp_path / "inbox").exists()


@pytest.mark.asyncio
async def test_empty_content_type_shown_as_received(tmp_path) -> None:
    """A present-but-empty content_type is shown as received (AC1-r2).

    No sniffing, no application/octet-stream substitution: the prompt
    block shows the empty type verbatim and the download proceeds.
    """
    agent, captured = _make_capturing_agent()
    interface, mock_adapter = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(tmp_path / "inbox")), agent
    )

    msg = _make_message_with_attachments(
      "what type is this?", [_make_attachment(content_type="")]
    )
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", FakeSession
    ):
        await interface._process_message(msg)

    expected = tmp_path / "inbox" / "gui" / "crash.log"
    assert expected.read_bytes() == b"attachment-bytes"
    prompt = captured[0]
    # The line ends with the empty type: "... bytes | " shown as received.
    assert "crash.log | 1234 bytes | \n" in f"{prompt}\n"
    assert "octet-stream" not in prompt
    # No error was reported to the channel and the reply arrived normally.
    texts = [
      str(call.args[0]) if call.args else ""
      for call in mock_adapter.send_message.call_args_list
    ]
    assert not any(
      "failed" in t.lower() or "error" in t.lower() for t in texts
    )
    assert mock_adapter.send_message.called


@pytest.mark.asyncio
async def test_default_inbox_resolves_under_workspace_root(
    tmp_path, monkeypatch
) -> None:
    """With no inbox_dir override, files land under SR2_WORKSPACE/inbox/discord."""
    monkeypatch.setenv("SR2_WORKSPACE", str(tmp_path / "ws"))
    agent, _ = _make_capturing_agent()
    interface, _ = await _started_interface(DiscordConfig(token="t"), agent)

    msg = _make_message_with_attachments("take a look", [_make_attachment()])
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", FakeSession
    ):
        await interface._process_message(msg)

    assert (tmp_path / "ws" / "inbox" / "discord" / "gui" / "crash.log").exists()


@pytest.mark.asyncio
async def test_attachment_without_url_is_skipped_turn_proceeds(tmp_path) -> None:
    """A missing URL logs a skip in the prompt block; the turn still runs."""
    agent, captured = _make_capturing_agent()
    interface, mock_adapter = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(tmp_path / "inbox")), agent
    )

    broken = _make_attachment(filename="broken.bin", url="")
    msg = _make_message_with_attachments("what is this?", [broken])
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", FakeSession
    ):
        await interface._process_message(msg)

    assert mock_adapter.send_message.called
    assert "broken.bin | NOT SAVED" in captured[0]


# ---------------------------------------------------------------------------
# Attachment ingest hardening (spc-1144): sanitize, collisions, size cap
# ---------------------------------------------------------------------------

class _ScriptedSession:
    """Fake aiohttp.ClientSession class: per-URL canned bytes or exception.

    Patched over ``aiohttp.ClientSession`` in the interface module, so it
    records every URL the production code actually requested — that is how
    the cap test proves no HTTP request was made.
    """

    urls: list[str] = []
    bodies: dict[str, bytes] = {}
    errors: dict[str, Exception] = {}

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    async def __aenter__(self) -> "_ScriptedSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def get(self, url: str) -> Any:
        type(self).urls.append(url)
        if url in type(self).errors:
            return _RaisingResponse(type(self).errors[url])
        return FakeResponse(type(self).bodies.get(url, b"attachment-bytes"))


class _RaisingAsyncIterator:
    """Async-only iterator that raises as soon as a chunk is requested.

    Async surface on purpose (no ``__iter__``), as with real aiohttp: a
    synchronous ``for`` would raise the wrong ``TypeError``.
    """

    def __init__(self, error: Exception) -> None:
        self._error = error

    def __aiter__(self) -> "_RaisingAsyncIterator":
        return self

    async def __anext__(self) -> bytes:
        raise self._error


class _EmptyAsyncIterator:
    """Async-only, immediately-exhausted iterator (HTTP errors never stream)."""

    def __aiter__(self) -> "_EmptyAsyncIterator":
        return self

    async def __anext__(self) -> bytes:
        raise StopAsyncIteration


class _RaisingContent:
    """Content shim: HTTP errors never reach it (they fail at ``raise_for_status``);
    transport/timeout errors raise when the chunk iterator produces its
    first chunk, having yielded none (spc-1147: the stream surface replaces
    ``read()``). Both answers are async-only objects, as in real aiohttp.
    """

    def __init__(self, error: Exception) -> None:
        self._error = error

    def iter_chunked(self, n: int) -> Any:
        if not isinstance(self._error, aiohttp.ClientResponseError):
            return _RaisingAsyncIterator(self._error)
        # HTTP errors fail at ``raise_for_status``, before the stream is
        # ever touched; yield nothing if a caller does reach it.
        return _EmptyAsyncIterator()


class _RaisingResponse:
    """Response whose ``raise_for_status`` (HTTP error) or chunk stream (timeout) fails."""

    def __init__(self, error: Exception) -> None:
        self._error = error
        self.content = _RaisingContent(error)

    def raise_for_status(self) -> None:
        if isinstance(self._error, aiohttp.ClientResponseError):
            raise self._error

    async def __aenter__(self) -> "_RaisingResponse":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


@pytest.fixture
def scripted_session():
    """Fresh _ScriptedSession class state, installed over the real ClientSession."""
    _ScriptedSession.urls = []
    _ScriptedSession.bodies = {}
    _ScriptedSession.errors = {}
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", _ScriptedSession
    ):
        yield _ScriptedSession


def _sentinel_urls(count: int) -> list[str]:
    return [f"https://cdn.invalid/att/{i}" for i in range(count)]


def _http_error(status: int) -> aiohttp.ClientResponseError:
    """A ClientResponseError that stringifies (its request_info is read by __str__)."""
    info = namedtuple("SimpleRequestInfo", ["real_url", "method", "headers"])(
        f"https://cdn.invalid/att/{status}", "GET", CIMultiDict()
    )
    return aiohttp.ClientResponseError(info, (), status=status, message="Boom")


@pytest.mark.asyncio
async def test_hostile_and_colliding_names_land_as_distinct_safe_files(
    tmp_path, scripted_session
) -> None:
    """AC3-r1/r2/r6 + AC4-r5: traversal names save safely and all four files coexist."""
    inbox = tmp_path / "inbox"
    agent, captured = _make_capturing_agent()
    interface, _ = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(inbox)), agent
    )
    urls = _sentinel_urls(4)
    scripted_session.bodies = {url: f"body-{i}".encode() for i, url in enumerate(urls)}

    author_dir = inbox / "gui"
    before = sorted(p.name for p in author_dir.iterdir()) if author_dir.exists() else []
    assert before == []  # nothing exists until the turn runs

    msg = _make_message_with_attachments(
      "three hostile names",
      [
        _make_attachment(filename="../x.png", url=urls[0]),
        _make_attachment(filename="x.png", url=urls[1]),
        _make_attachment(filename="a/b.png", url=urls[2]),
        _make_attachment(filename="..\\x.png", url=urls[3]),
      ],
    )
    await interface._process_message(msg)

    assert author_dir.is_dir()
    # Nothing outside the author directory, and no nested paths were created.
    assert sorted(p.name for p in inbox.iterdir()) == ["gui"]

    saved = sorted(p.name for p in author_dir.iterdir())
    # Three names sanitize to `x.png` (`../x.png`, plain `x.png`, `..\x.png`)
    # and land as x.png, x-1.png, x-2.png; `a/b.png` saves as its own
    # basename, `b.png`. No file was overwritten to make room.
    assert saved == ["b.png", "x-1.png", "x-2.png", "x.png"]
    assert (author_dir / "x.png").read_bytes() == b"body-0"
    assert (author_dir / "x-1.png").read_bytes() == b"body-1"
    assert (author_dir / "x-2.png").read_bytes() == b"body-3"
    assert (author_dir / "b.png").read_bytes() == b"body-2"

    prompt = captured[0]
    for name in ("x.png", "x-1.png", "x-2.png", "b.png"):
        assert str(author_dir / name) in prompt
    # The hostile name never reaches the prompt as a path.
    assert "../" not in prompt
    assert "\\" not in prompt


@pytest.mark.asyncio
async def test_same_name_in_two_messages_keeps_earlier_file(tmp_path, scripted_session) -> None:
    """AC3-r4: the inbox persists, so a repeat name gets a suffix and the first file survives."""
    inbox = tmp_path / "inbox"
    agent, captured = _make_capturing_agent()
    interface, _ = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(inbox)), agent
    )
    first_url, second_url = _sentinel_urls(2)
    scripted_session.bodies = {first_url: b"first-body", second_url: b"second-body"}

    author_dir = inbox / "gui"
    await interface._process_message(
      _make_message_with_attachments("msg one", [_make_attachment(filename="x.png", url=first_url)])
    )
    original = author_dir / "x.png"
    assert original.read_bytes() == b"first-body"

    await interface._process_message(
      _make_message_with_attachments("msg two", [_make_attachment(filename="x.png", url=second_url)])
    )

    # The earlier attachment is intact on disk — never overwritten — and both
    # turns named their own distinct file.
    assert original.read_bytes() == b"first-body"
    assert (author_dir / "x-1.png").read_bytes() == b"second-body"
    assert sorted(p.name for p in author_dir.iterdir()) == ["x-1.png", "x.png"]
    assert str(original) in captured[0]
    assert str(author_dir / "x-1.png") in captured[1]


@pytest.mark.asyncio
async def test_name_sanitizing_to_empty_falls_back_to_attachment(
    tmp_path, scripted_session
) -> None:
    """AC3-r5: `..` saves as `attachment`, and collisions suffix it the same way."""
    inbox = tmp_path / "inbox"
    agent, captured = _make_capturing_agent()
    interface, _ = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(inbox)), agent
    )
    urls = _sentinel_urls(2)
    scripted_session.bodies = {url: f"body-{i}".encode() for i, url in enumerate(urls)}

    author_dir = inbox / "gui"
    await interface._process_message(
      _make_message_with_attachments(
        "dot names",
        [
          _make_attachment(filename="..", url=urls[0]),
          _make_attachment(filename="..", url=urls[1]),
        ],
      )
    )

    assert sorted(p.name for p in author_dir.iterdir()) == ["attachment", "attachment-1"]
    assert (author_dir / "attachment").read_bytes() == b"body-0"
    assert (author_dir / "attachment-1").read_bytes() == b"body-1"
    assert "attachment" in captured[0]


@pytest.mark.asyncio
async def test_over_cap_attachment_is_skipped_without_request(
    tmp_path, scripted_session, caplog
) -> None:
    """AC4-r1: 30 MB against a 25 MB cap — no download, size and cap in the prompt."""
    inbox = tmp_path / "inbox"
    agent, captured = _make_capturing_agent()
    interface, mock_adapter = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(inbox), max_attachment_mb=25), agent
    )
    url = _sentinel_urls(1)[0]
    size = 30 * 1024 * 1024

    with caplog.at_level(logging.WARNING, logger="spctr.interfaces.discord.interface"):
        await interface._process_message(
          _make_message_with_attachments(
            "big file", [_make_attachment(filename="huge.zip", size=size, url=url)]
          )
        )

    assert scripted_session.urls == []  # no HTTP request was made
    assert not inbox.exists()  # and nothing was written

    prompt = captured[0]
    assert "huge.zip | NOT SAVED" in prompt
    assert f"{size} bytes" in prompt
    assert "25 MB cap" in prompt

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("huge.zip" in m and "cap" in m for m in warnings)

    # The turn ran normally: reply delivered, no error surfaced to the channel.
    assert mock_adapter.send_message.called
    final = mock_adapter.edit_message.call_args_list[-1].args[2]
    assert final == "ok"


@pytest.mark.asyncio
async def test_at_cap_size_still_downloads(tmp_path, scripted_session) -> None:
    """The cap is exclusive: exactly max_attachment_mb is not 'over' it."""
    inbox = tmp_path / "inbox"
    agent, captured = _make_capturing_agent()
    interface, _ = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(inbox), max_attachment_mb=1), agent
    )
    url = _sentinel_urls(1)[0]
    size = 1 * 1024 * 1024

    await interface._process_message(
      _make_message_with_attachments(
        "boundary", [_make_attachment(filename="edge.bin", size=size, url=url)]
      )
    )

    assert scripted_session.urls == [url]
    assert (inbox / "gui" / "edge.bin").exists()
    assert "NOT SAVED" not in captured[0]


@pytest.mark.asyncio
async def test_failed_download_is_noted_and_the_rest_of_the_turn_proceeds(
    tmp_path, scripted_session, caplog
) -> None:
    """AC4-r2: one failing download is noted and logged; the healthy one lands."""
    inbox = tmp_path / "inbox"
    agent, captured = _make_capturing_agent()
    interface, mock_adapter = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(inbox)), agent
    )
    bad_url, good_url = _sentinel_urls(2)
    scripted_session.errors = {bad_url: _http_error(500)}
    scripted_session.bodies = {good_url: b"healthy-bytes"}

    with caplog.at_level(logging.WARNING, logger="spctr.interfaces.discord.interface"):
        await interface._process_message(
          _make_message_with_attachments(
            "one bad one good",
            [
              _make_attachment(filename="bad.png", url=bad_url),
              _make_attachment(filename="good.png", url=good_url),
            ],
          )
        )

    assert not (inbox / "gui" / "bad.png").exists()
    assert (inbox / "gui" / "good.png").read_bytes() == b"healthy-bytes"

    prompt = captured[0]
    assert "bad.png | NOT SAVED (download failed" in prompt
    assert str(inbox / "gui" / "good.png") in prompt

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("bad.png" in m and "download" in m for m in warnings)

    # The turn proceeded to a normal reply.
    assert mock_adapter.send_message.called
    assert mock_adapter.edit_message.call_args_list[-1].args[2] == "ok"


@pytest.mark.asyncio
async def test_timeout_download_is_noted_like_an_http_error(
    tmp_path, scripted_session
) -> None:
    """AC4-r2's timeout half: a stalled read yields a noted ref, not a stalled turn."""
    inbox = tmp_path / "inbox"
    agent, captured = _make_capturing_agent()
    interface, mock_adapter = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(inbox)), agent
    )
    url = _sentinel_urls(1)[0]
    scripted_session.errors = {url: asyncio.TimeoutError()}

    await interface._process_message(
      _make_message_with_attachments("slow cdn", [_make_attachment(filename="slow.png", url=url)])
    )

    assert "slow.png | NOT SAVED (download failed" in captured[0]
    assert not (inbox / "gui" / "slow.png").exists()
    assert mock_adapter.send_message.called


@pytest.mark.asyncio
async def test_missing_url_attachment_is_skipped_with_reason(
    tmp_path, scripted_session
) -> None:
    """AC4-r3: no URL means no request, a noted reason, and a healthy sibling."""
    inbox = tmp_path / "inbox"
    agent, captured = _make_capturing_agent()
    interface, mock_adapter = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(inbox)), agent
    )
    good_url = _sentinel_urls(1)[0]
    scripted_session.bodies = {good_url: b"good-bytes"}

    await interface._process_message(
      _make_message_with_attachments(
        "url-less",
        [
          _make_attachment(filename="nourl.bin", url=""),
          _make_attachment(filename="good.png", url=good_url),
        ],
      )
    )

    assert scripted_session.urls == [good_url]
    assert "nourl.bin | NOT SAVED (no download URL)" in captured[0]
    assert (inbox / "gui" / "good.png").read_bytes() == b"good-bytes"
    assert mock_adapter.send_message.called


@pytest.mark.asyncio
async def test_zero_byte_attachment_downloads_as_empty_file(
    tmp_path, scripted_session
) -> None:
    """AC4-r4: an empty body is a success — the cap must not reject 0 bytes."""
    inbox = tmp_path / "inbox"
    agent, captured = _make_capturing_agent()
    interface, mock_adapter = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(inbox), max_attachment_mb=25), agent
    )
    url = _sentinel_urls(1)[0]
    scripted_session.bodies = {url: b""}

    await interface._process_message(
      _make_message_with_attachments(
        "empty file", [_make_attachment(filename="empty.txt", size=0, url=url)]
      )
    )

    saved = inbox / "gui" / "empty.txt"
    assert saved.exists()
    assert saved.stat().st_size == 0
    assert "empty.txt | NOT SAVED" not in captured[0]
    assert "| 0 bytes |" in captured[0]
    assert mock_adapter.edit_message.call_args_list[-1].args[2] == "ok"


@pytest.mark.asyncio
async def test_failed_download_does_not_claim_the_name_a_retry_would_need(
    tmp_path, scripted_session
) -> None:
    """AC4-r5: a failed download leaves no file behind; the later success keeps its own name."""
    inbox = tmp_path / "inbox"
    agent, captured = _make_capturing_agent()
    interface, _ = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(inbox)), agent
    )
    bad_url, good_url = _sentinel_urls(2)
    scripted_session.errors = {bad_url: _http_error(502)}
    scripted_session.bodies = {good_url: b"recovered-bytes"}

    await interface._process_message(
      _make_message_with_attachments(
        "first try fails", [_make_attachment(filename="x.png", url=bad_url)]
      )
    )
    assert not (inbox / "gui" / "x.png").exists()
    assert "x.png | NOT SAVED (download failed" in captured[0]

    await interface._process_message(
      _make_message_with_attachments(
        "retry succeeds", [_make_attachment(filename="x.png", url=good_url)]
      )
    )

    # The retry saved under the plain name because nothing occupied it, and the
    # failed attempt left nothing that could be mistaken for a saved file.
    assert sorted(p.name for p in (inbox / "gui").iterdir()) == ["x.png"]
    assert (inbox / "gui" / "x.png").read_bytes() == b"recovered-bytes"
    assert "x.png | NOT SAVED" not in captured[1]


# ---------------------------------------------------------------------------
# Vision passthrough (spc-1149): image attachments ride the turn as base64
# content parts when the active model has vision, and are stored on the
# channel turn so restores replay them.
# ---------------------------------------------------------------------------

import base64 as _b64  # noqa: E402

from spctr.config import AgentConfig, ModelConfig, SpctrConfig  # noqa: E402
from spctr.config_source import SpctrConfigSource  # noqa: E402
from spctr.interfaces.discord.config_source import DiscordConfigView  # noqa: E402
from sr2.models import ImageBlock, Message, TextBlock  # noqa: E402


def _spctr_vision(active_vision: bool, inbox: str = "/tmp/spc-1149-inbox") -> SpctrConfig:
    return SpctrConfig(
        agent=AgentConfig(name="t"),
        models={
            "default": ModelConfig(
                model="GLM-5.3-Flash-EXL3",
                base_url="http://relay/v1",
                vision=active_vision,
            ),
        },
        pipeline={"layers": []},
        discord=DiscordConfig(token="t", inbox_dir=inbox),
    )


def _view_interface_with_vision(
    active_vision: bool, agent: Any, inbox: str = "/tmp/spc-1149-inbox"
) -> DiscordInterface:
    source = SpctrConfigSource.static(_spctr_vision(active_vision, inbox))
    interface = DiscordInterface(config_source=DiscordConfigView(source))
    interface._agent = agent
    interface._adapter = _make_mock_adapter()
    return interface


def _image_attachment(
    filename: str = "pose0.85_00065_.png",
    size: int = 141_312,
    content_type: str = "image/png",
    url: str = "https://cdn.invalid/att/0",
) -> MagicMock:
    return _make_attachment(
        filename=filename,
        size=size,
        content_type=content_type,
        url=url,
    )


@pytest.mark.asyncio
async def test_vision_model_stores_image_blocks_on_the_turn(tmp_path) -> None:
    """A vision model's image turn carries stored image blocks in history."""
    agent, captured = _make_capturing_agent()
    interface = _view_interface_with_vision(True, agent, str(tmp_path / "inbox"))

    msg = _make_message_with_attachments(
        "what is this?", [_image_attachment()]
    )
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", FakeSession
    ):
        await interface._process_message(msg)

    session = interface._session_map.get_or_create(12345)
    turn = session.session.history[0]
    image_block = next(
        b for b in turn.content if isinstance(b, ImageBlock)
    )
    assert image_block.media_type == "image/png"
    assert _b64.b64decode(image_block.data) == b"attachment-bytes"
    # The prompt still names the saved path for the file tools.
    assert "pose0.85_00065_.png" in captured[0]
    # And the capability note says the pixels are visible.
    assert "you can see the pixels" in captured[0]


@pytest.mark.asyncio
async def test_non_vision_model_stores_no_image_blocks(tmp_path) -> None:
    """Without the vision flag, behavior is exactly spc-1143's text-only."""
    agent, captured = _make_capturing_agent()
    interface = _view_interface_with_vision(False, agent, str(tmp_path / "inbox"))

    msg = _make_message_with_attachments(
        "what is this?", [_image_attachment()]
    )
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", FakeSession
    ):
        await interface._process_message(msg)

    session = interface._session_map.get_or_create(12345)
    turn = session.session.history[0]
    assert all(isinstance(b, TextBlock) for b in turn.content)
    assert "cannot see their pixels" in captured[0]


@pytest.mark.asyncio
async def test_vision_off_by_default_on_plain_config(tmp_path) -> None:
    """A plain DiscordConfig (no model metadata) never enables vision."""
    agent, _ = _make_capturing_agent()
    interface, _ = await _started_interface(
        DiscordConfig(token="t", inbox_dir=str(tmp_path / "inbox")), agent
    )
    assert interface._active_model_vision() is False
    assert interface._vision_image_blocks([]) == []


@pytest.mark.asyncio
async def test_channel_history_holds_image_blocks(tmp_path) -> None:
    """spctr-47: a vision turn's stored image lands on the channel Session's
    history as an ImageBlock (SR2-owned Message shape, not a dict)."""
    agent, _ = _make_capturing_agent()
    interface = _view_interface_with_vision(True, agent, str(tmp_path / "inbox"))

    msg = _make_message_with_attachments(
        "what is this?", [_image_attachment()]
    )
    with patch(
        "spctr.interfaces.discord.interface.aiohttp.ClientSession", FakeSession
    ):
        await interface._process_message(msg)

    session = interface._session_map.get_or_create(12345)
    assert len(session.session.history) >= 1
    msg = session.session.history[0]
    assert msg.role == "user"
    assert isinstance(msg.content[0], TextBlock)
    assert isinstance(msg.content[1], ImageBlock)


# ---------------------------------------------------------------------------
# Schedules silent-start guards (spc-1157, r1/r2)
# ---------------------------------------------------------------------------

def test_start_schedules_no_handle_logs_info(caplog) -> None:
    """r1: no schedules handle — exactly one INFO naming the skip, no engine."""
    from types import SimpleNamespace

    agent = SimpleNamespace(schedules=None)
    interface = DiscordInterface(config=DiscordConfig(token="test"))

    with caplog.at_level(logging.INFO, logger="spctr.interfaces.discord.interface"):
        interface._start_schedules(agent)

    records = [
        r for r in caplog.records if r.name == "spctr.interfaces.discord.interface"
    ]
    infos = [
        r for r in records
        if r.levelno == logging.INFO
        and "schedules" in r.getMessage()
        and "no schedules handle" in r.getMessage()
    ]
    assert len(infos) == 1
    assert interface._schedules_engine is None
    assert interface._schedules_start_task is None


def test_start_schedules_guard_trips_logs_warning(caplog) -> None:
    """r2: recover_claimed_async sync (guard trips) — one WARNING, no engine."""
    from types import SimpleNamespace

    def _sync_recover():
        return []

    store = SimpleNamespace(recover_claimed_async=_sync_recover)
    agent = SimpleNamespace(
        schedules=SimpleNamespace(
            store=store,
            tool=None,
            poll_seconds=30.0,
            tz=None,
            agent_name="test",
            command_timeout=600.0,
            agent_timeout=600.0,
        )
    )
    interface = DiscordInterface(config=DiscordConfig(token="test"))

    with caplog.at_level(logging.INFO, logger="spctr.interfaces.discord.interface"):
        interface._start_schedules(agent)

    records = [
        r for r in caplog.records if r.name == "spctr.interfaces.discord.interface"
    ]
    warnings = [
        r for r in records
        if r.levelno == logging.WARNING
        and "recover_claimed_async" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert interface._schedules_engine is None
    assert interface._schedules_start_task is None


# ---------------------------------------------------------------------------
# spctr-22 (FR 8–10): the handoff end-to-end, proven against the REAL
# Session → SR2 → pipeline stack and a capturing fake model backend. The
# rows below are the case table's Discord-level halves: AC7-r1, AC7-r2,
# AC9-r1, AC9-r2. The request is captured as the model boundary sees it;
# its wire form is rendered by sr2's shipped ImageBlock converter
# (LiteLLMCallable._build_messages, called through its module-level
# entry point so this stays reading code, not exercising it).
# ---------------------------------------------------------------------------

import copy as _copy  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

from sr2.config.models import PipelineConfig  # noqa: E402
from sr2.integrations.litellm import LiteLLMCallable as _LiteLLM  # noqa: E402
from sr2.models import Message as _SrMessage  # noqa: E402
from sr2.models import TextBlock as _SrText  # noqa: E402
from sr2.models import TokenUsage as _SrUsage  # noqa: E402
from sr2.protocols.llm import (  # noqa: E402
    CompletionRequest as _CompletionRequest,
    CompletionResponse as _CompletionResponse,
    StreamEvent as _StreamEvent,
)

from spctr.agent import Agent as _Agent
from spctr.session import Session as _RealSession  # noqa: E402
from spctr.tools.registry import ToolRegistry as _ToolRegistry  # noqa: E402

# Distinctive stand-ins for PNG bytes: each sentinel's base64 may appear
# only inside an image_url part, never inside any text part.
VIMG_1 = b"VIMG22A-fixture-png-bytes-one"
VIMG_2 = b"VIMG22B-fixture-png-bytes-two"


def _vdata(image: bytes) -> str:
    return _b64.b64encode(image).decode("ascii")


def _vuri(image: bytes) -> str:
    return f"data:image/png;base64,{_vdata(image)}"


class _VisionCapturingLLM:
    """LLMCallable double recording each request handed to ``stream``.

    ``model`` mirrors the shipped handle's attribute (the
    ``test_resume_discord.FakeLLM`` shape); ``model_config`` stays None —
    Session._build_sr2 only probes it when ``retarget`` exists.
    """

    model = "test-vision"

    def __init__(self) -> None:
        self.requests: list[Any] = []

    @property
    def model_config(self) -> None:
        # Session._build_sr2 probes retarget/model_config on the handle;
        # this fixture handle is stable and has neither.
        return None

    async def complete(self, request: Any) -> Any:
        self.requests.append(request)
        return _CompletionResponse(
            id="r",
            content=[_SrText(text="ok")],
            stop_reason="end_turn",
            usage=_SrUsage(),
        )

    async def stream(self, request: Any):
        self.requests.append(request)
        yield _StreamEvent(type="text", text="ok")
        yield _StreamEvent(type="end")


def _vision_spctr_config(inbox: str, active_vision: bool) -> SpctrConfig:
    return SpctrConfig(
        agent=AgentConfig(name="s22-d"),
        models={
            "default": ModelConfig(
                model="test-vision", base_url="http://test:1", vision=active_vision
            )
        },
        pipeline=PipelineConfig.model_validate(
            {
                "layers": [
                    {
                        "name": "conversation",
                        "target": "messages",
                        "resolvers": [{"type": "session"}, {"type": "input"}],
                    }
                ]
            }
        ),
        discord=DiscordConfig(token="t", inbox_dir=inbox),
    )


def _vision_interface_and_agent(tmp_path, active_vision: bool = True):
    """Interface wired to a REAL Session-backed agent and a capturing LLM.

    Config view and agent share one SpctrConfig snapshot, so the
    interface's vision flag and the agent's model come from the same
    fixture config. The agent is the shipped ``Agent`` facade over the
    real ``Runtime``/``Session``/``SR2`` stack; the LLM handle alone is
    the fake — patched in at the documented seam (``LiveLLM``'s
    ``LiteLLMCallable``, test_reminders_reload.py:90) so the real handle
    is never constructed and no network exists. Downloads run for real
    into tmp_path; the caller scripts aiohttp.

    Call ``interface._stop_inplace_for_test()`` when done: it only
    unwinds the instance state this fixture leaves behind (a live agent
    holding the fake handle), touching no shared state.
    """
    source = SpctrConfigSource.static(
        _vision_spctr_config(str(tmp_path / "inbox"), active_vision)
    )
    llm = _VisionCapturingLLM()
    with patch("spctr.live_llm.LiteLLMCallable", return_value=llm):
        real_agent = _Agent(config=source.current, session_id="s22-discord")
    interface = DiscordInterface(config_source=DiscordConfigView(source))
    interface._agent = real_agent
    interface._adapter = _make_mock_adapter()

    def _stop_inplace() -> None:
        real_agent._session.close()

    interface._stop_inplace_for_test = _stop_inplace
    return interface, llm


_VISION_WIRE = _LiteLLM(model="openai/test-fixture")


def _vision_wire_parts(request: Any) -> list[tuple[str, list[Any]]]:
    """Wire roles + part lists of a captured request's rendering."""
    return [
        (
            m["role"],
            m["content"] if isinstance(m["content"], list) else [m["content"]],
        )
        for m in _VISION_WIRE._build_messages(_copy.deepcopy(request))
    ]


def _assert_no_base64_in_text(wire: list[tuple[str, list[Any]]], *images: bytes) -> None:
    for _role, parts in wire:
        for part in parts:
            if isinstance(part, dict) and part.get("type") == "text":
                for image in images:
                    assert _vdata(image) not in part["text"]


@pytest.mark.asyncio
async def test_vision_turn_request_carries_text_and_image_url_parts(
    tmp_path, scripted_session
) -> None:
    """AC7-r1: one PNG attachment → the request's final user message is a
    text part (the prompt block) plus an image_url part with the saved
    file's data URI."""
    interface, llm = _vision_interface_and_agent(tmp_path)
    url = _sentinel_urls(1)[0]
    scripted_session.bodies = {url: VIMG_1}

    await interface._process_message(
        _make_message_with_attachments("what is this?", [_image_attachment(url=url)])
    )

    assert len(llm.requests) == 1
    request = llm.requests[0]
    final = request.messages[-1]
    assert final.role == "user"
    assert [b.type for b in final.content] == ["text", "image"]
    assert final.content[1].data == _vdata(VIMG_1)

    # Wire form: text part + image_url data URI, and the base64 appears
    # in no text part anywhere on the wire.
    wire = _vision_wire_parts(request)
    assert wire[-1][0] == "user"
    assert wire[-1][1][0]["type"] == "text"
    assert wire[-1][1][1] == {"type": "image_url", "image_url": {"url": _vuri(VIMG_1)}}
    _assert_no_base64_in_text(wire, VIMG_1)


@pytest.mark.asyncio
async def test_two_image_attachments_produce_two_parts_in_order(
    tmp_path, scripted_session
) -> None:
    """AC7-r2: two image attachments → two image_url parts, one per saved
    file, in attachment order (first saved file first)."""
    interface, llm = _vision_interface_and_agent(tmp_path)
    url1, url2 = _sentinel_urls(2)
    scripted_session.bodies = {url1: VIMG_1, url2: VIMG_2}

    await interface._process_message(
        _make_message_with_attachments(
          "compare these",
          [
            _image_attachment(filename="one.png", url=url1),
            _image_attachment(filename="two.png", url=url2),
          ],
        )
    )

    assert len(llm.requests) == 1
    final = llm.requests[0].messages[-1]
    assert [b.type for b in final.content] == ["text", "image", "image"]
    assert final.content[1].data == _vdata(VIMG_1)
    assert final.content[2].data == _vdata(VIMG_2)

    wire = _vision_wire_parts(llm.requests[0])
    assert wire[-1][1][1]["image_url"]["url"] == _vuri(VIMG_1)
    assert wire[-1][1][2]["image_url"]["url"] == _vuri(VIMG_2)
    _assert_no_base64_in_text(wire, VIMG_1, VIMG_2)


@pytest.mark.asyncio
async def test_vision_claim_and_image_parts_arrive_together(
    tmp_path, scripted_session
) -> None:
    """AC9-r1: when injection succeeds, the prompt block carries the vision
    claim AND the same request carries the matching image_url part."""
    interface, llm = _vision_interface_and_agent(tmp_path)
    url = _sentinel_urls(1)[0]
    scripted_session.bodies = {url: VIMG_1}

    await interface._process_message(
        _make_message_with_attachments("look", [_image_attachment(url=url)])
    )

    assert len(llm.requests) == 1
    request = llm.requests[0]
    prompt = request.messages[-1].content[0].text
    assert "you can see the pixels" in prompt
    # Same request, matching part: exactly one image, and it is this file.
    images = [b for m in request.messages for b in m.content if b.type == "image"]
    assert len(images) == 1
    assert images[0].data == _vdata(VIMG_1)
    # The claim number equals the number of parts actually carried.
    assert "1 image attachment(s)" in prompt


@pytest.mark.asyncio
async def test_image_part_failure_falls_back_to_path_listing(
    tmp_path, scripted_session, monkeypatch
) -> None:
    """AC9-r2: image-part construction raising at request time → the turn
    proceeds, the attachments block is the increment-1 path listing, and
    no vision claim is emitted anywhere."""
    interface, llm = _vision_interface_and_agent(tmp_path)
    url = _sentinel_urls(1)[0]
    scripted_session.bodies = {url: VIMG_1}

    def _boom(_refs):
        raise OSError("file vanished between download and vision load")

    monkeypatch.setattr(
        "spctr.interfaces.discord.interface.image_blocks_for", _boom
    )

    await interface._process_message(
        _make_message_with_attachments("look", [_image_attachment(url=url)])
    )

    # The turn ran and completed (the FR 7 restore-failed notice may
    # precede the reply: the harness has no provenance store).
    assert len(llm.requests) == 1
    mock_adapter = interface._adapter
    assert mock_adapter.edit_message.call_args_list[-1].args[2].endswith("ok")
    prompt = llm.requests[0].messages[-1].content[0].text
    # No claim of any kind — neither "can see" nor the no-vision line.
    assert "you can see the pixels" not in prompt
    assert "cannot see their pixels" not in prompt
    # The increment-1 form: the block lists the saved path, with the
    # metadata line exactly (a leading "- " distinguishes it from the
    # vision line, which ends the same way).
    saved = tmp_path / "inbox" / "gui" / "pose0.85_00065_.png"
    assert str(saved) in prompt
    assert f"- {saved} | pose0.85_00065_.png | 141312 bytes | image/png" in prompt
    # And the request carries no image part the claim would refer to.
    assert not any(
        b.type == "image" for m in llm.requests[0].messages for b in m.content
    )


# ---------------------------------------------------------------------------
# Bare image-path upload in reply text (spc-1176)
# ---------------------------------------------------------------------------

def _image_upload_interface() -> DiscordInterface:
    """Interface with a mock adapter exposing send_image."""
    interface = DiscordInterface(config=DiscordConfig())
    mock_adapter = _make_mock_adapter()
    mock_adapter.send_image = AsyncMock()
    interface._adapter = mock_adapter
    return interface


@pytest.mark.asyncio
async def test_bare_image_path_with_hyphens_uploads(tmp_path) -> None:
    """spc-1176: a plain absolute path containing hyphens, underscores and
    digits is detected and uploaded, mid-sentence and before a period."""
    interface = _image_upload_interface()
    img = tmp_path / "concept-art" / "adventurer-01" / "adventurer-01_00001_.png"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"\x89PNG")
    text = f"I saved the sprite to {img}. Hope you like it!"

    result = await interface._upload_images_in_text(text, channel_id=12345)

    interface._adapter.send_image.assert_awaited_once_with(12345, Path(img))
    assert "📎 [image attached]" in result
    assert str(img) not in result


@pytest.mark.asyncio
async def test_bare_image_path_uploads_once_when_repeated(tmp_path) -> None:
    """A path mentioned twice in one reply uploads once; both mentions
    are replaced."""
    interface = _image_upload_interface()
    img = tmp_path / "art-01" / "pic_01.png"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"\x89PNG")
    text = f"See {img} for details; again, {img} is the file."

    result = await interface._upload_images_in_text(text, channel_id=12345)

    interface._adapter.send_image.assert_awaited_once_with(12345, Path(img))
    assert result.count("📎 [image attached]") == 2
    assert str(img) not in result


@pytest.mark.asyncio
async def test_url_and_relative_image_paths_not_uploaded(tmp_path) -> None:
    """URLs and relative paths that merely contain an image filename are
    not treated as local files."""
    interface = _image_upload_interface()
    text = "Check https://example.com/img/a.png or rel/dir/a.png instead."

    result = await interface._upload_images_in_text(text, channel_id=12345)

    interface._adapter.send_image.assert_not_awaited()
    assert result == text


@pytest.mark.asyncio
async def test_markdown_image_still_uploads(tmp_path) -> None:
    """Regression guard: pattern 1 ![alt](/path) keeps working."""
    interface = _image_upload_interface()
    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG")
    text = f"Here it is: ![alt]({img})"

    result = await interface._upload_images_in_text(text, channel_id=12345)

    interface._adapter.send_image.assert_awaited_once_with(12345, Path(img))
    assert "📎 [image attached]" in result
    assert str(img) not in result


@pytest.mark.asyncio
async def test_bare_image_path_missing_file_not_uploaded(tmp_path) -> None:
    """A bare path to a file that does not exist is left alone."""
    interface = _image_upload_interface()
    missing = tmp_path / "nope" / "gone.png"
    text = f"Saved to {missing} — check it out."

    result = await interface._upload_images_in_text(text, channel_id=12345)

    interface._adapter.send_image.assert_not_awaited()
    assert result == text


# ---------------------------------------------------------------------------
# spctr-45 — post-restart mention gate: archive-based "was active"
#
# session-resume FR 6 (Diego amendment 2026-12-13: the answered-turn
# memory leg is in scope). The gate used to read the in-process
# SessionMap alone, so after a restart a plain reply in a thread the bot
# was talking in was dropped silently. It now also accepts a thread
# whose session_id has archived turns in the provenance store — the same
# archive SR2 restores the turn's history from — and logs one INFO line
# per dropped message.
# ---------------------------------------------------------------------------

#: Distinctive texts the pre-restart turns archive, so a test can pin
#: them inside a captured LLM request rather than near it.
_S45_USER_TEXT = "S45PREUSER-canonical-delivery-window"
_S45_ASSISTANT_TEXT = "S45PREANSWER-nineteen-slips"


class _S45FakeLLM:
    """Records every request and replies with a canned turn (real-stack half)."""

    model = "test-model"

    def __init__(self) -> None:
        self.requests: list[Any] = []
        self.prefix = _S45_ASSISTANT_TEXT

    async def stream(self, request):
        from sr2.protocols.llm import StreamEvent

        self.requests.append(request)
        yield StreamEvent(type="text", text=f"{self.prefix}-{len(self.requests)}")
        yield StreamEvent(type="end")


class _S45FakeAdapter:
    """Minimal adapter for the real-stack resume tests (test_resume_discord shape)."""

    def __init__(self) -> None:
        self.messages: dict[int, str] = {}

    # The gate reads the bot's identity for its mention check; the fake
    # "channel" is a thread, and the pre-restart turn mentions this id.
    bot_id = 11111
    bot_mentions = ["<@11111>"]

    def is_thread_channel(self, channel_obj: Any) -> bool:
        return True

    def area_channel(self, channel_obj: Any) -> tuple:
        # These tests do not exercise areas (spc-48): "none".
        return (None, None)

    async def send_message(self, channel_id: int, content: str):
        message_id = len(self.messages) + 1
        self.messages[message_id] = content
        return SimpleNamespace(id=message_id)

    async def edit_message(self, channel_id: int, message_id: int, content: str) -> None:
        self.messages[message_id] = content

    @asynccontextmanager
    async def channel_typing(self, channel_id: int):
        yield


def _s45_message_texts(messages) -> list[str]:
    return [
        block.text
        for message in messages
        for block in message.content
        if isinstance(block, TextBlock)
    ]


def _s45_message_texts(messages) -> list[str]:
    return [
        block.text
        for message in messages
        for block in message.content
        if isinstance(block, TextBlock)
    ]


async def _s45_start(monkeypatch, provenance_path, mention_only: bool) -> tuple:
    """A fresh Agent + DiscordInterface over one real SQLite provenance store."""
    from spctr.agent import Agent
    from spctr.config import SpctrConfig

    llm = _S45FakeLLM()
    monkeypatch.setattr("spctr.live_llm.LiteLLMCallable", lambda **kw: llm)
    config = SpctrConfig(
        agent={"name": "edi"},
        models={"default": {"model": "test-model"}},
        pipeline={
            "history": {"restore": True},
            "layers": [
                {
                    "name": "conversation",
                    "target": "messages",
                    "resolvers": [{"type": "session"}, {"type": "input"}],
                }
            ],
        },
        memory_store_dsn="",
        provenance_store_path=str(provenance_path),
    )
    agent = Agent(config)
    await agent.initialize()
    interface = DiscordInterface(
        DiscordConfig(mention_only=mention_only, edit_stream_interval=0)
    )
    interface._agent = agent
    interface._adapter = _S45FakeAdapter()
    return agent, interface, llm


def _s45_thread_message(content: str, channel_id: int) -> MagicMock:
    """A message in a thread channel, carrying no bot mention."""
    message = _make_mock_message(content=content, channel_id=channel_id)
    message.channel.mentionable = False
    return message


@pytest.mark.asyncio
@pytest.mark.parametrize("mention_only", [True, False], ids=["AC1-r1", "AC1-r2"])
async def test_restart_archived_thread_answers_plain_reply_with_history(
    monkeypatch, tmp_path, mention_only
) -> None:
    """AC1: a plain reply in a pre-restart thread is answered, with its memory.

    Real stack (Agent + Runtime + SQLite provenance store + fake LLM and
    transport, the pattern test_resume_discord.py uses): two mentioned
    turns archive under the thread's session id; a FRESH interface —
    empty SessionMap, i.e. a restart — then receives an UNMENTIONED
    message in that same thread. It must be answered, and the LLM
    request for that answered turn must carry the archived user and
    assistant texts, which a stubbed history double could not show.
    """
    db = tmp_path / "provenance.db"
    thread_id = 900451

    first_agent, first_interface, first_llm = await _s45_start(
        monkeypatch, db, mention_only
    )
    try:
        await first_interface._process_message(
            _s45_thread_message(f"<@11111> {_S45_USER_TEXT}", thread_id)
        )
        await first_interface._process_message(
            _s45_thread_message("how many slips shipped?", thread_id)
        )
    finally:
        await first_agent.aclose()

    assert len(first_llm.requests) == 2, (
        "both pre-restart turns should have reached the LLM"
    )

    # Restart: fresh Agent (fresh Runtime, fresh store connection) and a
    # fresh interface — its SessionMap holds nothing.
    second_agent, second_interface, second_llm = await _s45_start(
        monkeypatch, db, mention_only
    )
    try:
        assert second_interface._session_map.active() == []
        plain = "and the deliveries after that?"
        await second_interface._process_message(
            _s45_thread_message(plain, thread_id)
        )
    finally:
        await second_agent.aclose()

    assert second_llm.requests, (
        "AC1: the unmentioned reply in the archived thread was dropped — "
        "the mention gate still decides 'was active' from the empty "
        "in-process SessionMap"
    )
    texts = _s45_message_texts(second_llm.requests[-1].messages)
    assert any(_S45_USER_TEXT in text for text in texts), (
        f"AC1 memory leg: archived user turn absent from the LLM request: {texts}"
    )
    assert any(_S45_ASSISTANT_TEXT in text for text in texts), (
        f"AC1 memory leg: archived assistant turn absent from the LLM "
        f"request: {texts}"
    )
    # The current input rides last, exactly once (no duplicated turn).
    assert texts[-1] == plain
    assert texts.count(plain) == 1

@pytest.mark.asyncio
async def test_mention_gate_drops_unarchived_thread_with_one_info_line(
    caplog, tmp_path
) -> None:
    """AC1-r3 + AC2-r1: no archive → dropped, and logged once at INFO.

    Fresh interface (empty SessionMap) over an empty store: an
    unmentioned thread message stays dropped, and the drop is visible —
    exactly one INFO line naming the channel and the reason, and never
    the message content.
    """
    thread_id = 900452
    secret_content = "quiet follow-up that must never be logged"
    interface = DiscordInterface(DiscordConfig(mention_only=True))
    agent = _make_mock_agent()
    agent.provenance_store = MagicMock()
    agent.provenance_store.get_session = AsyncMock(return_value=[])

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter(is_thread=True)
        MockAdapter.return_value = mock_adapter
        await interface.start(agent)

        with caplog.at_level(logging.INFO, logger="spctr.interfaces.discord.interface"):
            msg = _make_mock_message(content=secret_content, channel_id=thread_id)
            await interface._process_message(msg)

        assert not mock_adapter.send_message.called, (
            "AC1-r3: a thread with no archived turns must still require a mention"
        )
        drop_lines = [
            record
            for record in caplog.records
            if record.name == "spctr.interfaces.discord.interface"
            and "dropping unmentioned message" in record.getMessage()
        ]
        assert len(drop_lines) == 1, (
            f"AC2: expected exactly one INFO drop line, got {[r.getMessage() for r in drop_lines]}"
        )
        line = drop_lines[0]
        assert line.levelno == logging.INFO
        assert str(thread_id) in line.getMessage(), (
            f"AC2: drop line must name the channel: {line.getMessage()}"
        )
        assert secret_content not in line.getMessage(), (
            "AC2: the drop line must never carry content"
        )
        assert secret_content not in str(caplog.text)


@pytest.mark.asyncio
async def test_mention_gate_accepts_archived_thread_without_drop_line(
    caplog, tmp_path
) -> None:
    """AC2-r2: an accepted archived-thread message emits no drop line."""
    thread_id = 900453
    interface = DiscordInterface(DiscordConfig(mention_only=True))
    agent = _make_mock_agent([AgentTextDelta(text="Archived answer"), AgentDone()])
    agent.provenance_store = MagicMock()
    agent.provenance_store.get_session = AsyncMock(
        return_value=[SimpleNamespace(layer="turn_archive")]
    )

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter(is_thread=True)
        MockAdapter.return_value = mock_adapter
        await interface.start(agent)

        with caplog.at_level(logging.INFO, logger="spctr.interfaces.discord.interface"):
            msg = _make_mock_message(content="plain reply", channel_id=thread_id)
            await interface._process_message(msg)

        assert mock_adapter.send_message.called, (
            "AC2-r2: a thread with archived turns must pass the gate"
        )
        assert not [
            record
            for record in caplog.records
            if record.name == "spctr.interfaces.discord.interface"
            and "dropping unmentioned message" in record.getMessage()
        ], "AC2-r2: an accepted message must emit no drop line"        # And the gate read the archive under the thread's session id.
        session_id = agent.provenance_store.get_session.await_args.args[0]
        assert session_id == f"discord-{thread_id}"


@pytest.mark.asyncio
async def test_mention_gate_store_failure_treated_as_not_active(caplog) -> None:
    """A provenance read that raises leaves the gate closed (and logs once).

    FR 7's restore-failure notices stay SR2's job; the gate itself must
    not answer on a store it cannot read, and must say nothing about
    what it tried to read.
    """
    thread_id = 900454
    interface = DiscordInterface(DiscordConfig(mention_only=True))
    agent = _make_mock_agent()
    agent.provenance_store = MagicMock()
    agent.provenance_store.get_session = AsyncMock(side_effect=RuntimeError("db on fire"))

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter(is_thread=True)
        MockAdapter.return_value = mock_adapter
        await interface.start(agent)

        with caplog.at_level(logging.INFO, logger="spctr.interfaces.discord.interface"):
            msg = _make_mock_message(content="reply in unreadable archive", channel_id=thread_id)
            await interface._process_message(msg)

        assert not mock_adapter.send_message.called
        line = [
            r.getMessage()
            for r in caplog.records
            if "dropping unmentioned message" in r.getMessage()
        ]
        assert len(line) == 1
        assert "db on fire" not in str(caplog.text), (
            "the failure detail must not reach the drop line"
        )


@pytest.mark.asyncio
async def test_plain_reply_in_archived_thread_is_answered_with_no_drop_line(
    caplog,
) -> None:
    """AC2-r2 on the gate path: an accepted archived-thread turn logs nothing.

    The pairing of the drop-line test: same mention_only gate, same
    unmentioned thread message, archived turn present — the message is
    answered and no drop line appears for it.
    """
    thread_id = 900457
    interface = DiscordInterface(DiscordConfig(mention_only=True))
    agent = _make_mock_agent([AgentTextDelta(text="Context-aware answer"), AgentDone()])
    agent.provenance_store = MagicMock()
    agent.provenance_store.get_session = AsyncMock(
        return_value=[SimpleNamespace(layer="turn_archive")]
    )

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter(is_thread=True)
        MockAdapter.return_value = mock_adapter
        await interface.start(agent)

        with caplog.at_level(logging.INFO, logger="spctr.interfaces.discord.interface"):
            await interface._process_message(
                _make_mock_message(content="plain follow-up", channel_id=thread_id)
            )

        assert mock_adapter.send_message.called, (
            "AC1: the plain reply in the archived thread must be answered"
        )
        assert not [
            record
            for record in caplog.records
            if record.name == "spctr.interfaces.discord.interface"
            and "dropping unmentioned message" in record.getMessage()
        ], "AC2-r2: the accepted message must produce no drop line"


@pytest.mark.asyncio
async def test_was_active_positive_lookup_reads_the_store_once() -> None:
    """A was-active thread costs one store read for the process lifetime."""
    thread_id = 900455
    interface = DiscordInterface(DiscordConfig(mention_only=True))
    agent = _make_mock_agent([AgentTextDelta(text="OK"), AgentDone()])
    agent.provenance_store = MagicMock()
    agent.provenance_store.get_session = AsyncMock(
        return_value=[SimpleNamespace(layer="turn_archive")]
    )

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter(is_thread=True)
        MockAdapter.return_value = mock_adapter
        await interface.start(agent)

        msg = _make_mock_message(content="first plain reply", channel_id=thread_id)
        await interface._process_message(msg)
        msg = _make_mock_message(content="second plain reply", channel_id=thread_id)
        await interface._process_message(msg)

        assert agent.provenance_store.get_session.await_count == 1
        assert mock_adapter.send_message.call_count >= 2


@pytest.mark.asyncio
async def test_was_active_ignores_non_archive_layers_and_no_store() -> None:
    """Other layers are not 'was active', and neither is an unreadable store.

    An empty store is the normal case for a never-used thread: a session
    entry alone (or no store at all) must not open the gate.
    """
    thread_id = 900456
    interface = DiscordInterface(DiscordConfig(mention_only=True))
    agent = _make_mock_agent()
    agent.provenance_store = MagicMock()
    agent.provenance_store.get_session = AsyncMock(
        return_value=[SimpleNamespace(layer="session")]
    )

    with patch("spctr.interfaces.discord.interface.DiscordBotAdapter") as MockAdapter:
        mock_adapter = _make_mock_adapter(is_thread=True)
        MockAdapter.return_value = mock_adapter
        await interface.start(agent)

        await interface._process_message(
            _make_mock_message(content="no archive here", channel_id=thread_id)
        )
        assert not mock_adapter.send_message.called

        # No store at all (provenance disabled / agent not initialized).
        agent.provenance_store = None
        await interface._process_message(
            _make_mock_message(content="still nothing", channel_id=thread_id)
        )
        assert not mock_adapter.send_message.called
        await interface.stop()

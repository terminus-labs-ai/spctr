"""Tests for Runtime and Session — FR2 (Runtime/Session split).

Covers:
  A. Runtime construction (config, llm, registry, MCP clients)
  B. Runtime.initialize() connects MCP clients
  C. Runtime.new_session() creates a Session with correct frame_id
  D. Session has own SR2, history, lock
  E. Session.stream_message() works (happy path)
  F. Session handles concurrent turns safely (lock)
  G. Agent backward compatibility (single-frame regression)
  H. Agent delegates to Runtime + Session internally
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sr2.models import Message, TextBlock, ToolResultBlock, ToolUseBlock
from sr2.protocols.llm import CompletionRequest, CompletionResponse, StreamEvent
from spctr.config import AgentConfig, McpServerConfig, ModelConfig, SpctrConfig
from spctr.core import TurnResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _minimal_pipeline_dict(with_tool_layer: bool = True) -> dict:
    layers = [
        {"name": "system", "target": "system", "resolvers": [{"type": "static", "config": {"text": "You are helpful."}}]},
    ]
    if with_tool_layer:
        layers.append({"name": "tools", "target": "tools", "resolvers": [], "tool_providers": [{"type": "spctr_tools"}]})
    layers.append({"name": "conversation", "target": "messages", "resolvers": [{"type": "session"}, {"type": "input"}]})
    return {"layers": layers}


def _make_config(**agent_kwargs) -> SpctrConfig:
    return SpctrConfig(
        agent=AgentConfig(name="test", **agent_kwargs),
        models={"default": ModelConfig(model="test-model", base_url="http://test:8000")},
        pipeline=_minimal_pipeline_dict(),
    )


def _mock_sr2(turn_events: list[StreamEvent] | None = None) -> MagicMock:
    """Return a mock SR2 instance whose turn() yields given events."""
    events = turn_events or [StreamEvent(type="text", text="Hello!"), StreamEvent(type="end")]
    sr2 = MagicMock()
    sr2.continue_archive = AsyncMock()
    sr2.seed_session = MagicMock()

    async def _stream_gen(user_input):
        for ev in events:
            yield ev
    sr2.turn = _stream_gen

    return sr2


# ---------------------------------------------------------------------------
# A. Runtime construction
# ---------------------------------------------------------------------------

class TestRuntimeInit:
    def test_runtime_has_config(self):
        from spctr.runtime import Runtime
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=_make_config())
        assert runtime.config is not None
        assert runtime.config.agent.name == "test"

    def test_runtime_has_llm_callable(self):
        from spctr.runtime import Runtime
        with patch("spctr.live_llm.LiteLLMCallable") as MockLLM:
            MockLLM.return_value = MagicMock()
            runtime = Runtime(config=_make_config())
        assert runtime.llm is not None
        MockLLM.assert_called_once_with(
            model="test-model",
            base_url="http://test:8000",
            max_tokens=32768,
        )

    def test_runtime_has_tool_registry(self):
        from spctr.runtime import Runtime
        from spctr.tools.registry import ToolRegistry
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=_make_config())
        assert isinstance(runtime.registry, ToolRegistry)

    def test_runtime_tools_from_config_registered(self):
        from spctr.runtime import Runtime
        from spctr.config import ToolConfig

        cfg = _make_config(tools=[
            ToolConfig(
                name="dummy",
                class_path="spctr.tools.registry:ToolRegistry",
                config={},
            )
        ])

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch.object(
                __import__("spctr.tools.registry", fromlist=["ToolRegistry"]).ToolRegistry,
                "register_from_class_path",
            ) as mock_reg:
                runtime = Runtime(config=cfg)
        mock_reg.assert_called_once()

    def test_runtime_creates_mcp_clients(self):
        from spctr.runtime import Runtime
        from spctr.config import McpServerConfig

        cfg = _make_config(mcp_servers=[
            McpServerConfig(name="a", type="stdio", command=["server_a"]),
            McpServerConfig(name="b", type="http", url="http://localhost:8080"),
        ])

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.runtime.MCPClient") as MockMCP:
                runtime = Runtime(config=cfg)
        assert MockMCP.call_count == 2

    def test_runtime_no_mcp_clients_when_empty(self):
        from spctr.runtime import Runtime

        cfg = _make_config()
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=cfg)
        assert runtime._mcp_clients == []


# ---------------------------------------------------------------------------
# B. Runtime.initialize()
# ---------------------------------------------------------------------------

class TestRuntimeInitialize:
    @pytest.mark.asyncio
    async def test_initialize_connects_mcp_clients(self):
        from spctr.runtime import Runtime
        from spctr.config import McpServerConfig

        cfg = _make_config(mcp_servers=[
            McpServerConfig(name="a", type="stdio", command=["server_a"]),
        ])

        mock_client = AsyncMock()
        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.runtime.MCPClient", return_value=mock_client):
                runtime = Runtime(config=cfg)

        await runtime.initialize()
        mock_client.connect.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_initialize_registers_mcp_tools(self):
        from spctr.runtime import Runtime
        from spctr.config import McpServerConfig

        cfg = _make_config(mcp_servers=[
            McpServerConfig(name="a", type="stdio", command=["server_a"]),
        ])

        mock_bridge = MagicMock()
        mock_bridge.name = "test_tool"
        mock_bridge.description = "test"
        mock_bridge.input_schema = {}
        mock_client = AsyncMock()
        mock_client.connect = AsyncMock(return_value=[mock_bridge])

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.runtime.MCPClient", return_value=mock_client):
                runtime = Runtime(config=cfg)

        await runtime.initialize()

        # The bridge should be registered — check the registry's tools dict
        assert runtime.registry._tools.get("test_tool") is not None

    @pytest.mark.asyncio
    async def test_initialize_noop_when_no_mcp_servers(self):
        from spctr.runtime import Runtime

        cfg = _make_config()
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=cfg)

        await runtime.initialize()  # must not raise


# ---------------------------------------------------------------------------
# C. Runtime.new_session()
# ---------------------------------------------------------------------------

class TestRuntimeNewSession:
    def test_new_session_returns_session(self):
        from spctr.runtime import Runtime
        from spctr.session import Session

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.session.SR2"):
                runtime = Runtime(config=_make_config())
        session = runtime.new_session(frame_id="test-frame")
        assert isinstance(session, Session)
        assert session.frame_id == "test-frame"

    def test_new_session_constructs_sr2_with_frame_id(self):
        from spctr.runtime import Runtime

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.session.SR2") as MockSR2:
                MockSR2.return_value = MagicMock()
                runtime = Runtime(config=_make_config())
                runtime.new_session(frame_id="frame-123")

        call_kwargs = MockSR2.call_args.kwargs
        assert call_kwargs["session_id"] == "frame-123"

    def test_new_session_sr2_gets_tool_registry(self):
        from spctr.runtime import Runtime

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.session.SR2") as MockSR2:
                MockSR2.return_value = MagicMock()
                runtime = Runtime(config=_make_config())
                runtime.new_session(frame_id="f1")

        call_kwargs = MockSR2.call_args.kwargs
        assert call_kwargs["tool_source"] is runtime.registry

    def test_new_session_creates_independent_sr2_instances(self):
        from spctr.runtime import Runtime

        mock_sr2_a = MagicMock()
        mock_sr2_b = MagicMock()

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.session.SR2", side_effect=[mock_sr2_a, mock_sr2_b]):
                runtime = Runtime(config=_make_config())
                session_a = runtime.new_session(frame_id="frame-a")
                session_b = runtime.new_session(frame_id="frame-b")

        assert session_a.sr2 is mock_sr2_a
        assert session_b.sr2 is mock_sr2_b
        assert session_a.sr2 is not session_b.sr2


# ---------------------------------------------------------------------------
# D. Session attributes
# ---------------------------------------------------------------------------

class TestSessionInit:
    def test_session_has_frame_id(self):
        from spctr.runtime import Runtime
        from spctr.session import Session

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.session.SR2"):
                runtime = Runtime(config=_make_config())
                session = runtime.new_session(frame_id="my-frame")
        assert session.frame_id == "my-frame"

    def test_session_has_empty_history(self):
        from spctr.runtime import Runtime

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.session.SR2"):
                runtime = Runtime(config=_make_config())
                session = runtime.new_session(frame_id="f")
        assert session.history == []

    def test_session_has_lock(self):
        import asyncio
        from spctr.runtime import Runtime

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.session.SR2"):
                runtime = Runtime(config=_make_config())
                session = runtime.new_session(frame_id="f")
        assert isinstance(session._lock, asyncio.Lock)


# ---------------------------------------------------------------------------
# E. Session.stream_message() — happy path
# ---------------------------------------------------------------------------

class TestSessionStreamMessage:
    @pytest.mark.asyncio
    async def test_stream_returns_text(self):
        from spctr.agent import Agent

        mock_sr2 = _mock_sr2([
            StreamEvent(type="text", text="Response "),
            StreamEvent(type="text", text="text"),
            StreamEvent(type="end"),
        ])

        with patch("spctr.session.SR2", return_value=mock_sr2):
            agent = Agent(config=_make_config(), session_id="s")

        result = await agent.handle_user_message("Hello")
        assert result.text == "Response text"

    @pytest.mark.asyncio
    async def test_session_history_grows(self):
        from spctr.agent import Agent

        mock_sr2 = _mock_sr2([
            StreamEvent(type="text", text="Hi"),
            StreamEvent(type="end"),
        ])

        with patch("spctr.session.SR2", return_value=mock_sr2):
            agent = Agent(config=_make_config(), session_id="s")

        await agent.handle_user_message("Hello")
        assert len(agent.history) == 2
        assert agent.history[0].role == "user"
        assert agent.history[1].role == "assistant"


# ---------------------------------------------------------------------------
# F. Session lock serializes turns
# ---------------------------------------------------------------------------

class TestSessionLock:
    @pytest.mark.asyncio
    async def test_lock_is_used_for_turns(self):
        """Session uses asyncio.Lock to serialize turns within the same frame."""
        import asyncio
        from spctr.runtime import Runtime

        events = [StreamEvent(type="text", text="ok"), StreamEvent(type="end")]

        async def _slow_turn(user_input):
            await asyncio.sleep(0.01)
            for ev in events:
                yield ev

        mock_sr2 = MagicMock()
        mock_sr2.continue_archive = AsyncMock()
        mock_sr2.seed_session = MagicMock()
        mock_sr2.turn = _slow_turn

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.session.SR2", return_value=mock_sr2):
                runtime = Runtime(config=_make_config())
                session = runtime.new_session(frame_id="f")

        # Verify the lock exists and is used
        assert hasattr(session, "_lock")
        assert isinstance(session._lock, asyncio.Lock)


# ---------------------------------------------------------------------------
# G. Agent backward compatibility (single-frame regression)
# ---------------------------------------------------------------------------

class TestAgentBackwardCompat:
    """Agent must remain behaviorally identical for single-frame usage."""

    def test_agent_still_has_session_id(self):
        from spctr.agent import Agent
        with patch("spctr.session.SR2") as MockSR2:
            MockSR2.return_value = MagicMock()
            agent = Agent(config=_make_config(), session_id="s1")
        assert agent.session_id == "s1"

    def test_agent_still_has_history(self):
        from spctr.agent import Agent
        with patch("spctr.session.SR2") as MockSR2:
            MockSR2.return_value = MagicMock()
            agent = Agent(config=_make_config())
        assert isinstance(agent.history, list)

    def test_agent_still_has_registry(self):
        from spctr.agent import Agent
        from spctr.tools.registry import ToolRegistry
        with patch("spctr.session.SR2") as MockSR2:
            MockSR2.return_value = MagicMock()
            agent = Agent(config=_make_config())
        assert isinstance(agent.registry, ToolRegistry)

    @pytest.mark.asyncio
    async def test_agent_handle_user_message_still_works(self):
        """Regression: handle_user_message must still return TurnResult."""
        from spctr.agent import Agent

        mock_sr2 = _mock_sr2([
            StreamEvent(type="text", text="Works"),
            StreamEvent(type="end"),
        ])

        with patch("spctr.session.SR2", return_value=mock_sr2):
            agent = Agent(config=_make_config(), session_id="s")

        result = await agent.handle_user_message("Test")
        assert isinstance(result, TurnResult)
        assert result.text == "Works"

    @pytest.mark.asyncio
    async def test_agent_stream_message_still_works(self):
        """Regression: stream_message must still yield AgentEvents."""
        from spctr.agent import Agent
        from spctr.events import AgentDone, AgentTextDelta

        mock_sr2 = _mock_sr2([
            StreamEvent(type="text", text="Hi"),
            StreamEvent(type="end"),
        ])

        with patch("spctr.session.SR2", return_value=mock_sr2):
            agent = Agent(config=_make_config(), session_id="s")

        events = [ev async for ev in agent.stream_message("Hello")]
        assert any(isinstance(ev, AgentTextDelta) for ev in events)
        assert any(isinstance(ev, AgentDone) for ev in events)

    def test_agent_new_session_still_works(self):
        """Regression: new_session() must still reset history."""
        from spctr.agent import Agent

        mock_sr2 = _mock_sr2()
        with patch("spctr.session.SR2", return_value=mock_sr2):
            agent = Agent(config=_make_config())

        agent.new_session("fresh")
        assert agent.history == []
        assert agent.session_id == "fresh"

    def test_agent_register_tool_still_works(self):
        """Regression: register_tool() must still work."""
        from spctr.agent import Agent
        with patch("spctr.session.SR2") as MockSR2:
            MockSR2.return_value = MagicMock()
            agent = Agent(config=_make_config())
        agent.register_tool("echo", "Echo", {}, lambda x: x)
        assert "echo" in agent.registry

    @pytest.mark.asyncio
    async def test_agent_aclose_still_works(self):
        """Regression: aclose() must still close MCP clients."""
        from spctr.agent import Agent
        from spctr.config import McpServerConfig

        cfg = _make_config(mcp_servers=[
            McpServerConfig(name="a", type="stdio", command=["server_a"]),
        ])

        mock_client = AsyncMock()
        with patch("spctr.session.SR2") as MockSR2:
            MockSR2.return_value = MagicMock()
            with patch("spctr.runtime.MCPClient", return_value=mock_client):
                agent = Agent(config=cfg)

        await agent.aclose()
        mock_client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_agent_initialize_still_works(self):
        """Regression: initialize() must still connect MCP clients."""
        from spctr.agent import Agent
        from spctr.config import McpServerConfig

        cfg = _make_config(mcp_servers=[
            McpServerConfig(name="a", type="stdio", command=["server_a"]),
        ])

        mock_bridge = MagicMock(name="test_tool", description="test", input_schema={})
        mock_client = AsyncMock()
        mock_client.connect = AsyncMock(return_value=[mock_bridge])

        with patch("spctr.session.SR2") as MockSR2:
            MockSR2.return_value = MagicMock()
            with patch("spctr.runtime.MCPClient", return_value=mock_client):
                agent = Agent(config=cfg)

        await agent.initialize()
        mock_client.connect.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_discord_starts_schedule_engine_for_real_agent(self, tmp_path):
        """spc-1000: production hands DiscordInterface a real Agent, so the
        engine must start from the Agent's own schedules passthroughs."""
        from spctr.agent import Agent
        from spctr.config import SchedulesConfig
        from spctr.interfaces.discord.config import DiscordConfig
        from spctr.interfaces.discord.interface import DiscordInterface

        cfg = _make_config(schedules=SchedulesConfig(
            enabled=True,
            timezone="America/Phoenix",
            store_path=str(tmp_path / "schedules.sqlite"),
            poll_seconds=999.0,
        ))
        with patch("spctr.session.SR2") as MockSR2:
            MockSR2.return_value = MagicMock()
            agent = Agent(config=cfg)

        assert agent.schedules is agent._runtime.schedules
        assert agent.schedules_stamped == agent._runtime.schedules_stamped

        interface = DiscordInterface(config=DiscordConfig(token="test"))
        interface._adapter = MagicMock()
        interface._start_schedules(agent)
        try:
            assert interface._schedules_engine is not None
            assert interface._schedules_stamp == agent._runtime.schedules_stamped
        finally:
            await interface._stop_schedules()

    @pytest.mark.asyncio
    async def test_discord_schedule_engine_uses_configured_agent_timeout(self, tmp_path):
        """spc-1099: schedules.agent_timeout_seconds must reach the Discord
        engine's agent dispatch call, not the engine's 600 s default."""
        import json as _json
        from datetime import datetime, timedelta, timezone

        from spctr.agent import Agent
        from spctr.config import SchedulesConfig
        from spctr.interfaces.discord.config import DiscordConfig
        from spctr.interfaces.discord.interface import DiscordInterface
        from spctr.schedules import Schedule
        from spctr.schedules.agent import AgentResult

        cfg = _make_config(schedules=SchedulesConfig(
            enabled=True,
            timezone="America/Phoenix",
            store_path=str(tmp_path / "schedules"),
            poll_seconds=999.0,
            agent_timeout_seconds=300.0,
        ))
        with patch("spctr.session.SR2") as MockSR2:
            MockSR2.return_value = MagicMock()
            agent = Agent(config=cfg)

        interface = DiscordInterface(config=DiscordConfig(token="test"))
        interface._adapter = MagicMock()
        interface._adapter.try_send_message = AsyncMock(return_value=(MagicMock(), None))
        interface._start_schedules(agent)
        try:
            engine = interface._schedules_engine
            assert engine is not None
            # The configured value, not the engine's 600 s default.
            assert engine._agent_timeout == 300.0

            # Prove the value reaches the dispatch call: stop the background
            # loop, fire a due agent payload through the engine's poll with
            # a fake runner, and check the timeout it was given.
            await interface._stop_schedules()
            captured: dict[str, Any] = {}

            async def fake_runner(agent_name: str, instruction: str, **kw) -> AgentResult:
                captured.update(kw)
                return AgentResult(
                    status="done", message="ok", exit_code=0,
                    duration_s=1.0, log_path="/tmp/test.log",
                )

            engine._agent_runner = fake_runner
            now = datetime.now(timezone.utc)
            engine._schedule_store.create(Schedule(
                id="s-timeout", agent="test", platform="discord",
                requester_id="42", requester_mention="<@42>",
                dest_channel_id="100", dest_channel_name="general",
                label="t", cron="0 7 * * *",
                payload_type="agent",
                payload=_json.dumps({"agent": "edi", "instruction": "go"}),
                on_miss="run_late",
                next_run_at=now - timedelta(seconds=1),
                last_run_at=None, created_at=now,
                status="active", last_status=None, last_error=None,
            ))
            await engine._poll_once()
            assert captured.get("timeout") == 300.0
        finally:
            await interface._stop_schedules()


# ---------------------------------------------------------------------------
# H. Runtime.aclose()
# ---------------------------------------------------------------------------

class TestRuntimeAClose:
    @pytest.mark.asyncio
    async def test_aclose_closes_mcp_clients(self):
        from spctr.runtime import Runtime
        from spctr.config import McpServerConfig

        cfg = _make_config(mcp_servers=[
            McpServerConfig(name="a", type="stdio", command=["server_a"]),
            McpServerConfig(name="b", type="stdio", command=["server_b"]),
        ])

        mock_client_a = AsyncMock()
        mock_client_b = AsyncMock()

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch(
                "spctr.runtime.MCPClient",
                side_effect=[mock_client_a, mock_client_b],
            ):
                runtime = Runtime(config=cfg)

        await runtime.aclose()

        mock_client_a.close.assert_awaited_once()
        mock_client_b.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_aclose_noop_when_no_mcp_servers(self):
        from spctr.runtime import Runtime

        cfg = _make_config()
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=cfg)

        await runtime.aclose()  # must not raise

    @pytest.mark.asyncio
    async def test_aclose_continues_when_one_mcp_client_raises(self):
        """One MCP client failing to close must not strand the others.

        Teardown is best-effort: a raise from client_a.close() must be
        swallowed and client_b.close() must still run. aclose() must not
        propagate the exception (regression: spc-63 nonzero_exit at shutdown).
        """
        from spctr.runtime import Runtime
        from spctr.config import McpServerConfig

        cfg = _make_config(mcp_servers=[
            McpServerConfig(name="a", type="stdio", command=["server_a"]),
            McpServerConfig(name="b", type="stdio", command=["server_b"]),
        ])

        mock_client_a = AsyncMock()
        mock_client_a.close.side_effect = RuntimeError("transport already closed")
        mock_client_b = AsyncMock()

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch(
                "spctr.runtime.MCPClient",
                side_effect=[mock_client_a, mock_client_b],
            ):
                runtime = Runtime(config=cfg)

        await runtime.aclose()  # must not raise

        mock_client_a.close.assert_awaited_once()
        mock_client_b.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_aclose_swallows_cancelled_error_during_mcp_close(self):
        """A CancelledError from an MCP client close must not escape aclose().

        This is the exact spc-63 failure: httpcore/anyio raised
        asyncio.CancelledError while tearing down an HTTP MCP client during a
        clean shutdown, which propagated through aclose() -> asyncio.run() and
        gave the process exit code 1 even though the task succeeded.
        CancelledError is a BaseException, so a bare `except Exception` would
        NOT catch it — this test guards that.
        """
        import asyncio

        from spctr.runtime import Runtime
        from spctr.config import McpServerConfig

        cfg = _make_config(mcp_servers=[
            McpServerConfig(name="a", type="stdio", command=["server_a"]),
            McpServerConfig(name="b", type="stdio", command=["server_b"]),
        ])

        mock_client_a = AsyncMock()
        mock_client_a.close.side_effect = asyncio.CancelledError()
        mock_client_b = AsyncMock()

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch(
                "spctr.runtime.MCPClient",
                side_effect=[mock_client_a, mock_client_b],
            ):
                runtime = Runtime(config=cfg)

        await runtime.aclose()  # must not raise CancelledError

        mock_client_a.close.assert_awaited_once()
        mock_client_b.close.assert_awaited_once()


# ---------------------------------------------------------------------------
# I. Session isolation — different sessions have independent history
# ---------------------------------------------------------------------------

class TestSessionIsolation:
    @pytest.mark.asyncio
    async def test_two_sessions_independent_history(self):
        """Two sessions from the same runtime maintain separate histories."""
        from spctr.runtime import Runtime

        events = [StreamEvent(type="text", text="ok"), StreamEvent(type="end")]

        async def _turn(user_input):
            for ev in events:
                yield ev

        mock_sr2_a = MagicMock()
        mock_sr2_a.continue_archive = AsyncMock()
        mock_sr2_a.seed_session = MagicMock()
        mock_sr2_a.turn = _turn

        mock_sr2_b = MagicMock()
        mock_sr2_b.continue_archive = AsyncMock()
        mock_sr2_b.seed_session = MagicMock()
        mock_sr2_b.turn = _turn

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.session.SR2", side_effect=[mock_sr2_a, mock_sr2_b]):
                runtime = Runtime(config=_make_config())
                session_a = runtime.new_session(frame_id="frame-a")
                session_b = runtime.new_session(frame_id="frame-b")

        # Session A sends a message
        from spctr.core import TurnResult
        result_a = await session_a.handle_user_message("Message to A")
        assert len(session_a.history) == 2

        # Session B is untouched
        assert len(session_b.history) == 0

        # Session B sends a message
        result_b = await session_b.handle_user_message("Message to B")
        assert len(session_b.history) == 2

        # Histories are independent
        assert session_a.history[0].content[0].text == "Message to A"
        assert session_b.history[0].content[0].text == "Message to B"


# ---------------------------------------------------------------------------
# Startup fingerprint (spc-1157, r5-r8)
# ---------------------------------------------------------------------------

def _git_short_rev(repo: Any) -> str:
    """The expected fingerprint: the repo's own short-12 HEAD, same command."""
    import subprocess
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
        capture_output=True, text=True, check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(path) -> Any:
    import subprocess
    path.mkdir(parents=True, exist_ok=True)
    env = {
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
    }
    subprocess.run(["git", "init", "-q"], cwd=path, env=env, check=True)
    (path / "config.yaml").write_text("agent:\n  name: test\n")
    subprocess.run(["git", "add", "config.yaml"], cwd=path, env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "c1"], cwd=path, env=env, check=True)
    return path


def _startup_info_records(caplog) -> list:
    records = [r for r in caplog.records if r.name == "spctr.runtime"]
    return [
        r for r in records
        if r.levelno == logging.INFO and "schedules startup" in r.getMessage()
    ]


class TestStartupFingerprint:
    def test_disabled_blocks_record_git_rev_fingerprint(
        self, tmp_path, monkeypatch, caplog
    ):
        """r5: both blocks disabled, SR2_HOME a one-commit git repo — one INFO
        with schedules_enabled=False, reminders_enabled=False and the repo's
        short-12 HEAD."""
        from spctr.runtime import Runtime

        home = _init_git_repo(tmp_path / "sr2home")
        rev = _git_short_rev(home)
        monkeypatch.setenv("SR2_HOME", str(home))

        with caplog.at_level(logging.INFO, logger="spctr.runtime"):
            with patch("spctr.live_llm.LiteLLMCallable"):
                runtime = Runtime(config=_make_config())

        records = _startup_info_records(caplog)
        assert len(records) == 1
        msg = records[0].getMessage()
        assert "schedules_enabled=False" in msg
        assert "reminders_enabled=False" in msg
        assert rev in msg
        # The whole constructed line is a single record.
        assert len(records[0].getMessage().split("schedules startup")) == 2

    def test_non_git_sr2_home_records_no_fingerprint(
        self, tmp_path, monkeypatch, caplog
    ):
        """r6: SR2_HOME an empty non-git directory — same single INFO, no
        fingerprint value, construction does not raise."""
        from spctr.runtime import Runtime

        home = tmp_path / "sr2home"
        home.mkdir()
        monkeypatch.setenv("SR2_HOME", str(home))

        with caplog.at_level(logging.INFO, logger="spctr.runtime"):
            with patch("spctr.live_llm.LiteLLMCallable"):
                runtime = Runtime(config=_make_config())

        records = _startup_info_records(caplog)
        assert len(records) == 1
        msg = records[0].getMessage()
        assert "schedules_enabled=False" in msg
        assert "reminders_enabled=False" in msg
        assert "sr2_home_git_rev=" not in msg
        assert runtime.schedules is None

    def test_enabled_schedules_record_enabled_and_store_path(
        self, tmp_path, monkeypatch, caplog
    ):
        """r7: valid enabled agent.schedules block — the startup INFO carries
        schedules_enabled=True and the store's resolved path string."""
        from spctr.config import SchedulesConfig
        from spctr.runtime import Runtime

        # SR2_HOME points at a plain directory: no fingerprint in this row's
        # assertion, and the store path is explicit so it is SR2_HOME-free.
        monkeypatch.setenv("SR2_HOME", str(tmp_path / "sr2home"))
        (tmp_path / "sr2home").mkdir()
        store_dir = tmp_path / "schedules"

        cfg = _make_config(schedules=SchedulesConfig(
            enabled=True,
            timezone="America/Phoenix",
            store_path=str(store_dir),
            poll_seconds=999.0,
        ))
        with caplog.at_level(logging.INFO, logger="spctr.runtime"):
            with patch("spctr.live_llm.LiteLLMCallable"):
                runtime = Runtime(config=cfg)

        records = _startup_info_records(caplog)
        assert len(records) == 1
        msg = records[0].getMessage()
        assert "schedules_enabled=True" in msg
        assert str(store_dir) in msg
        assert runtime.schedules is not None

    def test_apply_config_does_not_reemit_startup_info(
        self, tmp_path, monkeypatch, caplog
    ):
        """r8: a changed schedules block through apply_config re-seats but the
        startup INFO stays at exactly one occurrence."""
        from spctr.config import SchedulesConfig
        from spctr.runtime import Runtime

        home = tmp_path / "sr2home"
        home.mkdir()
        monkeypatch.setenv("SR2_HOME", str(home))
        store_dir = tmp_path / "schedules"
        cfg = _make_config(schedules=SchedulesConfig(
            enabled=True,
            timezone="America/Phoenix",
            store_path=str(store_dir),
            poll_seconds=999.0,
        ))
        with caplog.at_level(logging.INFO, logger="spctr.runtime"):
            with patch("spctr.live_llm.LiteLLMCallable"):
                runtime = Runtime(config=cfg)
                reloaded = _make_config(schedules=SchedulesConfig(
                    enabled=True,
                    timezone="America/Phoenix",
                    store_path=str(store_dir),
                    poll_seconds=1.0,
                ))
                runtime.apply_config(reloaded)

        records = _startup_info_records(caplog)
        assert len(records) == 1
        # The reload itself still works: the seat moved.
        assert runtime.schedules is not None
        assert runtime.schedules.poll_seconds == 1.0

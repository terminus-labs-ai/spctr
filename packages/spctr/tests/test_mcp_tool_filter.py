"""Tests for per-server MCP tool filtering and prefixing.

Covers McpServerConfig.include_tools / exclude_tools / tool_prefix as applied
by Runtime.initialize(), plus the warnings for replaced tools and for include
patterns that match nothing.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from spctr.config import (
    AgentConfig,
    McpServerConfig,
    ModelConfig,
    SpctrConfig,
    ToolConfig,
)
from spctr.mcp.client import MCPConnectionError
from spctr.mcp.tool_bridge import MCPToolBridge
from spctr.runtime import Runtime


def _call_tool(reply: str = "ok") -> AsyncMock:
    return AsyncMock(
        return_value=SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)])
    )


def _client(*tool_names: str, call_tool: AsyncMock | None = None) -> MagicMock:
    """A connected client offering real bridges for ``tool_names``."""
    call_tool = call_tool or _call_tool()
    bridges = [
        MCPToolBridge(
            SimpleNamespace(name=name, description=name, inputSchema={"type": "object"}),
            call_tool,
        )
        for name in tool_names
    ]
    return MagicMock(connect=AsyncMock(return_value=bridges))


def _server(name: str = "srv", **kwargs: Any) -> McpServerConfig:
    return McpServerConfig(name=name, type="stdio", command=[name], **kwargs)


async def _initialized(
    servers: list[McpServerConfig],
    clients: list[MagicMock],
    tools: list[ToolConfig] | None = None,
) -> Runtime:
    config = SpctrConfig(
        agent=AgentConfig(
            name="test", default_skills=False, mcp_servers=servers, tools=tools or []
        ),
        models={"default": ModelConfig(model="test-model", base_url="http://test:8000")},
        pipeline={
            "layers": [
                {
                    "name": "conversation",
                    "target": "messages",
                    "resolvers": [{"type": "session"}, {"type": "input"}],
                }
            ]
        },
        provenance_store_path="",
    )
    with (
        patch("spctr.live_llm.LiteLLMCallable"),
        patch("spctr.runtime.MCPClient", side_effect=clients),
    ):
        runtime = Runtime(config=config)
    await runtime.initialize()
    return runtime


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "spctr.runtime" and r.levelno == logging.WARNING
    ]


async def test_defaults_register_every_tool_unchanged(caplog) -> None:
    runtime = await _initialized([_server()], [_client("search", "delete_repo")])

    assert runtime.registry.list_names() == ["search", "delete_repo"]
    assert _warnings(caplog) == []


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"include_tools": ["get_*", "search"]}, ["get_issue", "get_repo", "search"]),
        ({"exclude_tools": ["get_*"]}, ["search", "delete_repo"]),
        (
            {"include_tools": ["get_*"], "exclude_tools": ["*_repo"]},
            ["get_issue"],
        ),
        ({"include_tools": ["search"], "exclude_tools": ["search"]}, []),
        ({"exclude_tools": ["GET_*"]}, ["get_issue", "get_repo", "search", "delete_repo"]),
    ],
    ids=["include", "exclude", "both", "exclude-wins", "case-sensitive"],
)
async def test_filters_select_tools(filters, expected, caplog) -> None:
    runtime = await _initialized(
        [_server(**filters)], [_client("get_issue", "get_repo", "search", "delete_repo")]
    )

    assert runtime.registry.list_names() == expected
    # An include pattern whose matches were all excluded is not a typo.
    assert _warnings(caplog) == []


async def test_filters_apply_per_server() -> None:
    runtime = await _initialized(
        [_server("a", exclude_tools=["write"]), _server("b")],
        [_client("read", "write"), _client("write")],
    )

    assert runtime.registry.list_names() == ["read", "write"]


async def test_prefix_is_offered_but_server_gets_original_name() -> None:
    call_tool = _call_tool("found")
    runtime = await _initialized(
        [_server(tool_prefix="gh_")], [_client("search", call_tool=call_tool)]
    )

    assert [d.name for d in runtime.registry.to_sr2_definitions()] == ["gh_search"]
    assert await runtime.registry.execute("gh_search", {"q": "x"}) == "found"
    call_tool.assert_awaited_once_with("search", {"q": "x"})


async def test_filters_match_the_original_name_not_the_prefixed_one() -> None:
    runtime = await _initialized(
        [_server(tool_prefix="gh_", include_tools=["search"], exclude_tools=["gh_*"])],
        [_client("search", "delete_repo")],
    )

    assert runtime.registry.list_names() == ["gh_search"]


async def test_prefix_keeps_same_named_tools_apart(caplog) -> None:
    first, second = _call_tool("one"), _call_tool("two")
    runtime = await _initialized(
        [_server("a", tool_prefix="a_"), _server("b", tool_prefix="b_")],
        [_client("search", call_tool=first), _client("search", call_tool=second)],
    )

    assert await runtime.registry.execute("a_search", {}) == "one"
    assert await runtime.registry.execute("b_search", {}) == "two"
    assert _warnings(caplog) == []


async def test_collision_between_servers_warns_and_last_one_wins(caplog) -> None:
    runtime = await _initialized(
        [_server("a"), _server("b")],
        [
            _client("search", call_tool=_call_tool("one")),
            _client("search", call_tool=_call_tool("two")),
        ],
    )

    assert await runtime.registry.execute("search", {}) == "two"
    [warning] = _warnings(caplog)
    assert "'b'" in warning and "'search'" in warning


async def test_collision_with_configured_tool_warns_and_mcp_wins(caplog) -> None:
    runtime = await _initialized(
        [_server(tool_prefix="file_")],
        [_client("read", call_tool=_call_tool("from mcp"))],
        tools=[
            ToolConfig(
                name="file_read",
                class_path="spctr.tools.builtins.file_read.FileReadTool",
            )
        ],
    )

    assert await runtime.registry.execute("file_read", {}) == "from mcp"
    [warning] = _warnings(caplog)
    assert "'file_read'" in warning


async def test_unmatched_include_pattern_warns(caplog) -> None:
    runtime = await _initialized(
        [_server("github", include_tools=["search", "serach_*"])], [_client("search")]
    )

    assert runtime.registry.list_names() == ["search"]
    [warning] = _warnings(caplog)
    assert "'github'" in warning and "'serach_*'" in warning


async def test_failed_server_does_not_shift_filters_to_the_next(caplog) -> None:
    down = MagicMock(connect=AsyncMock(side_effect=MCPConnectionError("refused")))
    runtime = await _initialized(
        [_server("down", include_tools=["x"]), _server("up", tool_prefix="up_")],
        [down, _client("search")],
    )

    assert runtime.registry.list_names() == ["up_search"]
    assert _warnings(caplog) == ["MCP server failed to connect: refused"]

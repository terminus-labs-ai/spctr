"""AC5-era: generate_image's delivery-instruction suffix.

The success-path suffix (path + interface delivery instruction) is kept as
``GenerateImageTool._delivery_suffix``; slice 2 (spctr-201) re-lands it on
the render path. This file pins the suffix itself per interface.
"""

from __future__ import annotations

import pytest
from spctr.interfaces import interface_tools
from spctr.session_identity import current_interface
from spctr.tools.builtins.generate_image import GenerateImageTool


@pytest.fixture
def tool(tmp_path) -> GenerateImageTool:
    return GenerateImageTool(output_dir=str(tmp_path))


def _suffix(tool: GenerateImageTool, interface: str | None) -> str:
    token = current_interface.set(interface)
    try:
        return tool._delivery_suffix()
    finally:
        current_interface.reset(token)


@pytest.mark.parametrize(
    ("interface", "expected_instruction"),
    [
        pytest.param(
            "discord",
            "deliver via the `discord_send_file` tool, or place the absolute "
            "path in your final reply where the image should appear (the "
            "interface auto-attaches it)",
            id="ac5-r1-discord-registered-tool",
        ),
        pytest.param(
            "zulip",
            "deliver via `zulip_upload_file`, include the returned URL in your reply",
            id="ac5-r2-zulip-registered-tool",
        ),
        pytest.param(
            "repl", "tell the user the file path", id="ac5-r2-repl"
        ),
        pytest.param("tui", "tell the user the file path", id="ac5-r2-tui"),
        pytest.param(
            None,
            "state the absolute path in your reply",
            id="ac5-r2-unset-generic",
        ),
        pytest.param(
            "unknown",
            "state the absolute path in your reply",
            id="ac5-r2-unknown-generic",
        ),
    ],
)
def test_suffix_matches_interface_instruction(tool, interface, expected_instruction):
    """The suffix is the exact per-interface delivery instruction."""
    assert _suffix(tool, interface) == expected_instruction


def test_unregistered_tool_falls_back_to_generic_path_instruction(tool, monkeypatch):
    """AC5: a Discord turn without its registered contract names no tool."""
    monkeypatch.delitem(interface_tools._INTERFACE_TOOLS, "discord")

    assert _suffix(tool, "discord") == "state the absolute path in your reply"

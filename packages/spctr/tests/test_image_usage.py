"""Tests for the generate_image usage capture (FR6, AC5).

One JSONL line is appended per generate_image call — success and refusal
alike — carrying every FR6 field. A log-write failure only warns; the render
result is unaffected. The LLM is mocked at the LiteLLMCallable.complete
boundary and the ComfyUI client at its method boundary — all tests offline,
with the log written to tmp_path.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sr2.models import TokenUsage
from sr2.protocols.llm import CompletionResponse
from spctr.tools.builtins.generate_image import GenerateImageTool

GENERAL = "general"

FR6_FIELDS = [
    "timestamp",
    "agent",
    "theme",
    "scenario",
    "intent",
    "compiled_prompt",
    "rewriter",
    "model_files",
    "comfyui_url",
    "outcome",
    "error",
    "duration_s",
    "image_path",
]


def make_tool(**overrides) -> GenerateImageTool:
    params: dict = {
        "comfyui_url": "http://192.168.50.233:8188",
        "output_dir": "/tmp/test_images",
        "usage_log": "/tmp/spctr-usage-placeholder.jsonl",
    }
    params.update(overrides)
    return GenerateImageTool(**params)


def full_object_info() -> dict:
    """A /object_info catalogue containing everything the general theme needs."""
    return {
        "UNETLoader": {
            "input": {"required": {"unet_name": [["qwen_image_2.1_int8_convrot.safetensors"], {}]}}
        },
        "CLIPLoader": {
            "input": {"required": {"clip_name": [["qwen3vl_8b_int8_convrot.safetensors"], {}]}}
        },
        "VAELoader": {
            "input": {"required": {"vae_name": [["qwen_image_2.1_vae_bf16.safetensors"], {}]}}
        },
        "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {"forceInput": True}]}}},
        "KSampler": {"input": {"required": {"seed": ["INT", {}]}}},
        "EmptySD3LatentImage": {"input": {"required": {"width": ["INT", {}]}}},
    }


def mock_client(tool: GenerateImageTool, *, available: bool = True, object_info: dict | None = None) -> None:
    tool.client.is_available = AsyncMock(return_value=available)
    tool.client.object_info = AsyncMock(return_value=object_info if object_info is not None else full_object_info())
    tool.client.generate = AsyncMock(return_value=Path("/tmp/test_images/result.png"))


def tool_with_log(tmp_path: Path, **overrides) -> GenerateImageTool:
    overrides.setdefault("usage_log", tmp_path / "usage.jsonl")
    tool = make_tool(
        themes=[GENERAL],
        default_theme=GENERAL,
        **overrides,
    )
    mock_client(tool)
    return tool


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


# -- AC5-r1: a successful render appends exactly one complete line --

@pytest.mark.asyncio
async def test_successful_render_appends_one_line_with_all_fields(tmp_path):
    tool = tool_with_log(tmp_path)

    result = await tool(intent="Vexa on a rainy rooftop", theme=GENERAL)

    lines = read_lines(tmp_path / "usage.jsonl")
    assert len(lines) == 1
    line = lines[0]
    assert list(line.keys()) == FR6_FIELDS
    # Field values for the happy path
    assert line["agent"] == "unknown"  # no agent accessor in session_identity
    assert line["theme"] == GENERAL
    assert line["scenario"] == "square"  # the frame actually rendered
    assert line["intent"] == "Vexa on a rainy rooftop"
    assert line["compiled_prompt"] == "Vexa on a rainy rooftop"  # no rewriter → raw intent
    assert line["rewriter"] == "none"
    assert line["model_files"] == {
        "unet": "qwen_image_2.1_int8_convrot.safetensors",
        "text_encoder": "qwen3vl_8b_int8_convrot.safetensors",
        "vae": "qwen_image_2.1_vae_bf16.safetensors",
    }
    assert line["comfyui_url"] == "http://192.168.50.233:8188"
    assert line["outcome"] == "ok"
    assert line["error"] is None
    assert isinstance(line["duration_s"], float)
    assert line["duration_s"] >= 0.0
    assert line["image_path"] == "/tmp/test_images/result.png"
    assert result.startswith("/tmp/test_images/result.png")
    # timestamp is a parseable UTC ISO-8601 instant
    parsed = datetime.fromisoformat(line["timestamp"])
    assert parsed.tzinfo is not None


@pytest.mark.asyncio
async def test_successful_render_with_rewriter_records_fallback_marker(tmp_path):
    """An empty rewrite (no text blocks) degrades the marker, not the render."""
    tool = tool_with_log(tmp_path)
    tool._rewriter = SimpleNamespace(
        complete=AsyncMock(
            return_value=CompletionResponse(id="r1", content=[], usage=TokenUsage())
        )
    )

    await tool(intent="Vexa on a rainy rooftop", theme=GENERAL)

    line = read_lines(tmp_path / "usage.jsonl")[0]
    assert line["rewriter"] == "fallback"
    assert line["outcome"] == "ok"


@pytest.mark.asyncio
async def test_scenario_request_is_recorded_in_the_line(tmp_path):
    tool = tool_with_log(tmp_path)

    await tool(intent="a cat", theme=GENERAL, scenario="portrait")

    line = read_lines(tmp_path / "usage.jsonl")[0]
    assert line["scenario"] == "portrait"
    assert line["outcome"] == "ok"


# -- AC5-r2: a refusal still logs exactly one error line --

@pytest.mark.asyncio
async def test_validation_refusal_logs_one_error_line(tmp_path):
    """A refused render appends one line with the refusal in `error` —
    no partial or duplicate line."""
    tool = tool_with_log(tmp_path)
    info = full_object_info()
    info["VAELoader"]["input"]["required"]["vae_name"] = [["missing.safetensors"], {}]
    mock_client(tool, object_info=info)

    result = await tool(intent="a cat", theme=GENERAL)

    lines = read_lines(tmp_path / "usage.jsonl")
    assert len(lines) == 1
    line = lines[0]
    assert line["outcome"] == "error"
    assert line["error"] == result
    assert "qwen_image_2.1_vae_bf16.safetensors" in line["error"]
    assert line["image_path"] is None
    # What the call knew before the refusal is still recorded
    assert line["theme"] == GENERAL
    assert line["model_files"]["vae"] == "qwen_image_2.1_vae_bf16.safetensors"


@pytest.mark.asyncio
async def test_unknown_theme_refusal_logs_one_error_line(tmp_path):
    tool = tool_with_log(tmp_path)

    result = await tool(intent="a cat", theme="nope")

    lines = read_lines(tmp_path / "usage.jsonl")
    assert len(lines) == 1
    assert lines[0]["outcome"] == "error"
    assert lines[0]["error"] == result
    assert lines[0]["rewriter"] == "none"


# -- AC5-r3: a log-write failure warns and never fails the render --

@pytest.mark.asyncio
async def test_unwritable_usage_log_warns_but_render_succeeds(tmp_path, caplog):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a directory")
    tool = tool_with_log(tmp_path, usage_log=blocker / "usage.jsonl")

    with caplog.at_level("WARNING", logger="spctr.tools.builtins.generate_image"):
        result = await tool(intent="a cat", theme=GENERAL)

    assert result.startswith("/tmp/test_images/result.png")
    assert any("usage" in record.message.lower() for record in caplog.records)


@pytest.mark.asyncio
async def test_log_failure_after_success_keeps_result_intact(tmp_path, caplog):
    """The exact AC5-r3 shape: healthy render, poisoned log path."""
    tool = tool_with_log(tmp_path, usage_log="/proc/spctr-nonexistent/usage.jsonl")

    with caplog.at_level("WARNING", logger="spctr.tools.builtins.generate_image"):
        result = await tool(intent="a cat", theme=GENERAL)

    assert result == f"{Path('/tmp/test_images/result.png')}\n{tool._delivery_suffix()}"
    assert caplog.records  # the warning fired

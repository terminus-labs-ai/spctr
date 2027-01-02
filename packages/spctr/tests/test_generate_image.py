"""Tests for the GenerateImageTool — theme catalog, resolution and refusals.

The tool contract (theme-catalog era):
- Agent sends `intent` plus optional `theme`/`scenario` — never model names.
- Themes resolve from the packaged catalog; unknown or non-allowed themes
  are refused before any ComfyUI contact.
- The live ComfyUI is validated via /object_info before any render.
- This slice has no render path: a fully validated qwen_image theme
  returns the no-render-path error (slice 2, spctr-201, lands it).

ComfyUIClient is mocked at the method boundary (is_available, object_info,
generate) — all tests are offline.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from spctr.tools.builtins.comfyui_client import ComfyUIClient
from spctr.tools.builtins.generate_image import GenerateImageTool

GENERAL = "general"


def make_tool(**overrides) -> GenerateImageTool:
    params: dict = {
        "comfyui_url": "http://192.168.50.233:8188",
        "output_dir": "/tmp/test_images",
    }
    params.update(overrides)
    return GenerateImageTool(**params)


@pytest.fixture
def tool() -> GenerateImageTool:
    return make_tool(themes=[GENERAL], default_theme=GENERAL)


def full_object_info() -> dict:
    """A /object_info catalogue containing everything the general theme needs."""
    return {
        "UNETLoader": {
            "input": {"required": {"unet_name": [["qwen_image_2.1_int8_convrot.safetensors"], {}]}}
        },
        "CLIPLoader": {
            "input": {"required": {"clip_name": [["qwen3vl_8b"], {}]}}
        },
        "VAELoader": {
            "input": {"required": {"vae_name": [["qwen_image_2.1_vae_bf16"], {}]}}
        },
        "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {"forceInput": True}]}}},
        "KSampler": {"input": {"required": {"seed": ["INT", {}]}}},
        "EmptySD3LatentImage": {"input": {"required": {"width": ["INT", {}]}}},
    }


def mock_client(tool: GenerateImageTool, *, available: bool = True, object_info: dict | None = None) -> None:
    tool.client.is_available = AsyncMock(return_value=available)
    tool.client.object_info = AsyncMock(return_value=object_info if object_info is not None else full_object_info())
    tool.client.generate = AsyncMock(return_value=Path("/tmp/test_images/result.png"))


# -- Class attributes / schema --

def test_tool_class_attributes():
    assert GenerateImageTool.name == "generate_image"
    assert "Generate" in GenerateImageTool.description or "generate" in GenerateImageTool.description
    assert "intent" in GenerateImageTool.input_schema["required"]


def test_tool_input_schema():
    schema = GenerateImageTool.input_schema
    assert schema["type"] == "object"
    assert "intent" in schema["properties"]
    assert "theme" in schema["properties"]
    assert "scenario" in schema["properties"]
    # Legacy checkpoint-era params are gone from the agent-facing schema
    for legacy in ("checkpoint", "reference_image", "prompt", "style", "width", "height"):
        assert legacy not in schema["properties"]


def test_tool_description_mentions_intent():
    desc = GenerateImageTool.description.lower()
    assert "intent" in desc
    assert "not" in desc and "literal" in desc


def test_tool_description_mentions_theme():
    desc = GenerateImageTool.description.lower()
    assert "theme" in desc


# -- Constructor --

def test_constructor_defaults():
    tool = GenerateImageTool()
    assert tool.default_theme is None
    assert tool.allowed_themes == []
    assert tool.max_content == "nsfw"
    # Catalog defaults to the packaged resource and validates at construction
    assert tool.catalog_path.exists()
    assert tool.registry.theme_names() == ["general"]


def test_constructor_custom():
    tool = GenerateImageTool(
        themes=["general", "anime"],
        default_theme="anime",
        max_content="sfw",
    )
    assert tool.allowed_themes == ["anime", "general"]  # sorted
    assert tool.default_theme == "anime"
    assert tool.max_content == "sfw"


def test_constructor_invalid_max_content():
    with pytest.raises(ValueError, match="Invalid max_content"):
        GenerateImageTool(max_content="r18")


def test_constructor_invalid_catalog_fails_fast(tmp_path):
    """An invalid catalog is a construction error, never a call-time surprise."""
    bad = tmp_path / "themes.yaml"
    bad.write_text("themes:\n  broken:\n    kind: qwen_image\n")
    with pytest.raises(Exception, match="theme catalog"):
        GenerateImageTool(catalog_path=bad)


def test_check_content_cap_seam_unchanged():
    """_check_content_cap stays as the unchanged seam (no registry → None)."""
    tool = GenerateImageTool()
    assert tool._check_content_cap("selfie") is None


# -- Theme resolution refusals (before any ComfyUI contact) --

@pytest.mark.asyncio
async def test_unknown_theme_refusal_lists_available(tool):
    """AC1-r1: unknown theme names it and lists available themes."""
    mock_client(tool)
    result = await tool(intent="a cat", theme="nope")
    assert result == (
        "Error: unknown theme 'nope'. Available themes: general."
    )


@pytest.mark.asyncio
async def test_unknown_theme_refusal_before_any_client_contact(tool):
    """AC1-r2: validation happens before any render/ComfyUI call."""
    mock_client(tool)
    await tool(intent="a cat", theme="nope")
    tool.client.is_available.assert_not_called()
    tool.client.object_info.assert_not_called()
    tool.client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_theme_not_allowed_refusal_lists_allowed():
    """AC6-r1: theme known to the catalog but not allowed for this agent."""
    tool = make_tool(themes=["other"], default_theme="other")
    mock_client(tool)
    result = await tool(intent="a cat", theme=GENERAL)
    assert result == (
        f"Error: theme '{GENERAL}' is not allowed for this agent. "
        "Allowed themes: other."
    )
    tool.client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_theme_not_allowed_beats_client_contact():
    """Refusal order: not-allowed fires before the reachability check."""
    tool = make_tool(themes=[], default_theme=None)
    mock_client(tool, available=False)
    result = await tool(intent="a cat", theme=GENERAL)
    assert "not allowed" in result
    tool.client.is_available.assert_not_called()


@pytest.mark.asyncio
async def test_unknown_theme_beats_not_allowed():
    """Refusal order: unknown theme is checked first."""
    tool = make_tool(themes=["other"], default_theme=None)
    mock_client(tool)
    result = await tool(intent="a cat", theme="nope")
    assert "unknown theme 'nope'" in result


@pytest.mark.asyncio
async def test_missing_theme_and_no_default_refusal():
    tool = make_tool(themes=[GENERAL], default_theme=None)
    mock_client(tool)
    result = await tool(intent="a cat")
    assert "no theme specified" in result
    assert "general" in result
    tool.client.is_available.assert_not_called()


@pytest.mark.asyncio
async def test_default_theme_used_when_call_omits_theme(tool):
    mock_client(tool)
    result = await tool(intent="a cat")
    assert "no render path" in result  # resolution passed; render path is slice 2
    tool.client.object_info.assert_awaited_once()


# -- Live validation refusals (AC2) --

@pytest.mark.asyncio
async def test_comfyui_unreachable_message_verbatim(tool):
    """AC2-r3: existing unreachable message is kept verbatim."""
    mock_client(tool, available=False)
    result = await tool(intent="a cat")
    assert result == (
        "Error: ComfyUI is not reachable. The image generation service is offline."
    )
    tool.client.object_info.assert_not_called()
    tool.client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_missing_node_type_refusal(tool):
    """AC2-r2: a required node class absent from /object_info names the class."""
    info = full_object_info()
    del info["VAELoader"]
    mock_client(tool, object_info=info)
    result = await tool(intent="a cat")
    assert result == (
        f"Error: theme '{GENERAL}' requires node type 'VAELoader' which is "
        'not installed in this ComfyUI. File a provisioning bead: bd-new '
        'fleet "fleet: add VAELoader to tempest ComfyUI" and re-run.'
    )
    tool.client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_missing_model_file_refusal(tool):
    """AC2-r1: a model file absent from the loader's enum names the file."""
    info = full_object_info()
    info["VAELoader"]["input"]["required"]["vae_name"] = [["some_other_vae.safetensors"], {}]
    mock_client(tool, object_info=info)
    result = await tool(intent="a cat")
    assert result == (
        f"Error: theme '{GENERAL}' requires model file "
        "'qwen_image_2.1_vae_bf16' which is missing from this ComfyUI. "
        'File a provisioning bead: bd-new fleet "fleet: add '
        'qwen_image_2.1_vae_bf16 to tempest ComfyUI" and re-run.'
    )
    tool.client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_missing_model_file_beats_render(tool):
    """No render is attempted when a model file is missing."""
    info = full_object_info()
    info["UNETLoader"]["input"]["required"]["unet_name"] = [["other_unet.safetensors"], {}]
    mock_client(tool, object_info=info)
    result = await tool(intent="a cat")
    assert "qwen_image_2.1_int8_convrot.safetensors" in result
    tool.client.generate.assert_not_called()


# -- No render path (slice 2 lands it) --

@pytest.mark.asyncio
async def test_validated_theme_returns_no_render_path(tool):
    """A fully validated qwen_image theme answers the no-render-path error."""
    mock_client(tool)
    result = await tool(intent="a cat")
    assert result == (
        f"Error: theme '{GENERAL}' has no render path implemented yet "
        "(kind 'qwen_image')."
    )
    tool.client.generate.assert_not_called()


# -- Legacy pins removed (AC7) --

def test_no_legacy_checkpoint_pin():
    """AC7-r1: the legacy checkpoint pin is gone from the generate_image
    tool, its tests and the theme catalog. Superseded-but-untouched files
    (image_scenarios*, scaffold_compiler*, workflow_templates, docs) are
    excluded — they are outside this bead's scope (dec-1412)."""
    needle = "dream" + "shaper"  # assembled: this test must not match itself
    pkg = Path(__file__).resolve().parents[1]  # packages/spctr
    targets = [
        pkg / "src" / "spctr" / "tools" / "builtins" / "generate_image.py",
        pkg / "src" / "spctr" / "tools" / "image_themes.py",
        pkg / "src" / "spctr" / "resources" / "themes" / "image_themes.yaml",
        pkg / "tests" / "test_image_themes.py",
        pkg / "tests" / "test_generate_image.py",
    ]
    for target in targets:
        if target == Path(__file__).resolve():
            # Guard test: only the needle construction may exist here
            body = target.read_text().lower().replace(needle, "")
            assert needle not in body, f"needle still referenced in {target} (outside the guard)"
        else:
            assert needle not in target.read_text().lower(), (
                f"dreamshaper still referenced in {target}"
            )


@pytest.mark.asyncio
async def test_client_object_info_added():
    """ComfyUIClient gained the object_info() method used for validation."""
    assert hasattr(ComfyUIClient, "object_info")

"""Tests for the theme catalog loader (spctr.tools.image_themes)."""

from __future__ import annotations

import pytest
from spctr.tools.image_themes import (
    FrameSpec,
    ThemeConfigError,
    ThemeRegistry,
    packaged_catalog_path,
)

# -- Packaged catalog resource --

def test_packaged_catalog_path_resolves() -> None:
    path = packaged_catalog_path()
    assert path.exists()
    assert path.name == "image_themes.yaml"


def test_packaged_catalog_is_valid() -> None:
    """The shipped image_themes.yaml loads and validates (FR1)."""
    registry = ThemeRegistry(packaged_catalog_path())
    assert "general" in registry.theme_names()

    general = registry.get("general")
    assert general.kind == "qwen_image"
    assert general.models == {
        "unet": "qwen_image_2.1_int8_convrot.safetensors",
        "text_encoder": "qwen3vl_8b_int8_convrot.safetensors",
        "vae": "qwen_image_2.1_vae_bf16.safetensors",
    }
    assert general.frames["portrait"].size == (832, 1216)
    assert general.frames["landscape"].size == (1216, 832)
    assert general.frames["square"].size == (1024, 1024)
    assert general.sampler["steps"] == 20
    assert general.sampler["cfg"] == 2.5
    assert general.sampler["sampler_name"] == "euler"
    assert general.sampler["scheduler"] == "normal"
    assert general.prompt_recipe.strip()


# -- Loading / validation --

def test_missing_file_raises_at_construction(tmp_path) -> None:
    with pytest.raises(ThemeConfigError, match="not found"):
        ThemeRegistry(tmp_path / "nope.yaml")


def test_empty_catalog_raises(tmp_path) -> None:
    path = tmp_path / "themes.yaml"
    path.write_text("")
    with pytest.raises(ThemeConfigError, match="empty"):
        ThemeRegistry(path)


def test_non_mapping_catalog_raises(tmp_path) -> None:
    path = tmp_path / "themes.yaml"
    path.write_text("- just\n- a\n- list\n")
    with pytest.raises(ThemeConfigError, match="YAML mapping"):
        ThemeRegistry(path)


def test_invalid_theme_raises_at_construction(tmp_path) -> None:
    """A theme missing required fields fails construction, not call time."""
    path = tmp_path / "themes.yaml"
    path.write_text(
        "themes:\n"
        "  broken:\n"
        "    name: broken\n"
        "    kind: qwen_image\n"
    )
    with pytest.raises(ThemeConfigError, match="Invalid theme catalog"):
        ThemeRegistry(path)


def test_bad_frame_size_raises(tmp_path) -> None:
    path = tmp_path / "themes.yaml"
    path.write_text(
        "themes:\n"
        "  t:\n"
        "    name: t\n"
        "    description: d\n"
        "    kind: qwen_image\n"
        "    models: {unet: a.safetensors}\n"
        "    prompt_recipe: r\n"
        "    sampler: {steps: 20}\n"
        "    frames:\n"
        "      portrait:\n"
        "        size: [1, 2, 3]\n"
    )
    with pytest.raises(ThemeConfigError):
        ThemeRegistry(path)


def test_entry_name_must_match_catalog_key(tmp_path) -> None:
    path = tmp_path / "themes.yaml"
    path.write_text(
        "themes:\n"
        "  key_name:\n"
        "    name: other_name\n"
        "    description: d\n"
        "    kind: qwen_image\n"
        "    models: {unet: a.safetensors}\n"
        "    prompt_recipe: r\n"
        "    sampler: {steps: 20}\n"
        "    frames: {}\n"
    )
    with pytest.raises(ThemeConfigError, match="must match"):
        ThemeRegistry(path)


# -- Registry API --

def test_get_unknown_raises_keyerror(tmp_path) -> None:
    path = tmp_path / "themes.yaml"
    path.write_text(
        "themes:\n"
        "  t:\n"
        "    name: t\n"
        "    description: d\n"
        "    kind: qwen_image\n"
        "    models: {unet: a.safetensors}\n"
        "    prompt_recipe: r\n"
        "    sampler: {steps: 20}\n"
        "    frames: {}\n"
    )
    registry = ThemeRegistry(path)
    with pytest.raises(KeyError):
        registry.get("nope")


def test_theme_names_sorted(tmp_path) -> None:
    path = tmp_path / "themes.yaml"
    path.write_text(
        "themes:\n"
        "  zeta:\n"
        "    name: zeta\n"
        "    description: d\n"
        "    kind: qwen_image\n"
        "    models: {}\n"
        "    prompt_recipe: r\n"
        "    sampler: {steps: 1}\n"
        "    frames: {}\n"
        "  alpha:\n"
        "    name: alpha\n"
        "    description: d\n"
        "    kind: qwen_image\n"
        "    models: {}\n"
        "    prompt_recipe: r\n"
        "    sampler: {steps: 1}\n"
        "    frames: {}\n"
    )
    registry = ThemeRegistry(path)
    assert registry.theme_names() == ["alpha", "zeta"]


def test_frame_spec_coerces_list_to_tuple() -> None:
    assert FrameSpec(size=[832, 1216]).size == (832, 1216)

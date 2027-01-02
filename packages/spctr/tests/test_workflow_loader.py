"""Tests for the workflow template loader + structured patch-map."""

from __future__ import annotations

import pytest
from spctr.tools.builtins.workflow_loader import (
    PatchMap,
    apply_patches,
    build_workflow,
    load_template,
)

# -- load_template --

def test_load_txt2img_template():
    """Loading txt2img returns a valid workflow dict."""
    wf = load_template("txt2img")
    assert isinstance(wf, dict)
    # All expected nodes present
    for node_id in ("3", "4", "5", "6", "7", "8", "9"):
        assert node_id in wf, f"Node {node_id} missing from txt2img template"


def test_load_template_returns_deep_copy():
    """Two loads return independent dicts."""
    wf1 = load_template("txt2img")
    wf2 = load_template("txt2img")
    wf1["3"]["inputs"]["seed"] = 999
    assert wf2["3"]["inputs"]["seed"] != 999


def test_load_template_unknown_modality():
    with pytest.raises(ValueError, match="Unknown modality"):
        load_template("img2img")


def test_load_template_node_class_types():
    """Verify the template has correct ComfyUI node types."""
    wf = load_template("txt2img")
    expected = {
        "3": "KSampler",
        "4": "CheckpointLoaderSimple",
        "5": "EmptyLatentImage",
        "6": "CLIPTextEncode",
        "7": "CLIPTextEncode",
        "8": "VAEDecode",
        "9": "SaveImage",
    }
    for node_id, cls_type in expected.items():
        assert wf[node_id]["class_type"] == cls_type, (
            f"Node {node_id}: expected {cls_type}, got {wf[node_id]['class_type']}"
        )


# -- apply_patches --

def test_apply_patches_basic():
    """Patch a single input value."""
    wf = load_template("txt2img")
    patched = apply_patches(wf, {("3", "seed"): 42})
    assert patched["3"]["inputs"]["seed"] == 42
    # Original unchanged
    assert wf["3"]["inputs"]["seed"] == 0


def test_apply_patches_multiple():
    """Patch multiple inputs across nodes."""
    patches: PatchMap = {
        ("3", "seed"): 12345,
        ("3", "steps"): 20,
        ("6", "text"): "a cat",
        ("7", "text"): "blurry",
        ("5", "width"): 512,
    }
    patched = apply_patches(load_template("txt2img"), patches)

    assert patched["3"]["inputs"]["seed"] == 12345
    assert patched["3"]["inputs"]["steps"] == 20
    assert patched["6"]["inputs"]["text"] == "a cat"
    assert patched["7"]["inputs"]["text"] == "blurry"
    assert patched["5"]["inputs"]["width"] == 512


def test_apply_patches_does_not_mutate_original():
    """Original workflow is never mutated."""
    wf = load_template("txt2img")
    original_seed = wf["3"]["inputs"]["seed"]
    apply_patches(wf, {("3", "seed"): 999})
    assert wf["3"]["inputs"]["seed"] == original_seed


def test_apply_patches_empty():
    """Empty patch-map returns a deep copy."""
    wf = load_template("txt2img")
    patched = apply_patches(wf, {})
    assert patched == wf
    assert patched is not wf


def test_apply_patches_nonexistent_node():
    with pytest.raises(KeyError, match="doesn't exist in workflow"):
        apply_patches(load_template("txt2img"), {("999", "seed"): 1})


def test_apply_patches_nonexistent_input():
    with pytest.raises(KeyError, match="doesn't exist"):
        apply_patches(load_template("txt2img"), {("3", "nonexistent_key"): 1})


# -- build_workflow --

def test_build_workflow_no_patches():
    """build_workflow with no patches returns template."""
    wf = build_workflow("txt2img")
    assert wf["3"]["inputs"]["seed"] == 0


def test_build_workflow_with_patches():
    """build_workflow applies patches in one call."""
    wf = build_workflow("txt2img", {("3", "seed"): 777, ("6", "text"): "hello"})
    assert wf["3"]["inputs"]["seed"] == 777
    assert wf["6"]["inputs"]["text"] == "hello"


def test_build_workflow_unknown_modality():
    with pytest.raises(ValueError, match="Unknown modality"):
        build_workflow("img2img")



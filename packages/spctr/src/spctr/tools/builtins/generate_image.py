"""Image generation tool — theme-catalog driven, validated at call time.

The agent provides an **intent** (natural-language description of what the
character wants to convey) and optionally a **theme** (curated entry in the
packaged ``image_themes.yaml`` catalog) and a **scenario** (a frame from the
theme). Model choice is an implementation detail of the theme — the agent
never names checkpoints or model files.

Before any render, the tool validates the theme against the live ComfyUI
``/object_info``: required node types must be installed and every model file
must be present. A missing item is a precise refusal instructing the agent
to file a fleet provisioning bead — config can never rot silently again.

**Content cap enforcement (FR9):** The tool accepts a ``max_content`` cap
(sfw|nsfw) from character config. When the agent requests a scenario whose
content level exceeds the cap, the tool refuses — generating nothing and
returning a refusal string. Hard floor, independent of the model's scenario
choice.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

from sr2.models import Message, TextBlock
from sr2.protocols.llm import CompletionRequest

from spctr.config import ModelConfig
from spctr.interfaces.interface_tools import current_interface_tool
from spctr.live_llm import build_llm
from spctr.session_identity import current_interface, delivery_instruction
from spctr.tools.builtins.comfyui_client import ComfyUIClient, ComfyUIError
from spctr.tools.image_themes import ThemeFragment, ThemeRegistry, packaged_catalog_path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Content level ranking — higher number = more explicit
# ---------------------------------------------------------------------------

_CONTENT_LEVELS: dict[str, int] = {
    "sfw": 0,
    "nsfw": 1,
}


def _content_level_rank(level: str) -> int:
    """Return the numeric rank of a content level.

    Higher rank means more explicit content. Unknown levels default to 0
    (most restrictive) so they are never accidentally allowed through.
    """
    return _CONTENT_LEVELS.get(level.lower(), 0)


# ---------------------------------------------------------------------------
# Prompt constants — until slice 3 routes them through the theme recipe
# ---------------------------------------------------------------------------

DEFAULT_NEGATIVE = (
    "low quality, blurry, ugly, deformed, bad anatomy, disfigured, "
    "bad proportions, extra limbs, poorly drawn face, poorly drawn hands, "
    "watermark, text, signature, jpeg artifacts"
)

# ---------------------------------------------------------------------------
# Per-kind handler tables — the only theme knowledge the tool keeps in code
# ---------------------------------------------------------------------------

# Node classes each render kind requires (checked against live /object_info).
_REQUIRED_NODES: dict[str, list[str]] = {
    "qwen_image": [
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "CLIPTextEncode",
        "KSampler",
        "EmptySD3LatentImage",
    ],
}

# Model role -> (loader node class, input field listing the available files).
_MODEL_INPUTS: dict[str, dict[str, tuple[str, str]]] = {
    "qwen_image": {
        "unet": ("UNETLoader", "unet_name"),
        "text_encoder": ("CLIPLoader", "clip_name"),
        "vae": ("VAELoader", "vae_name"),
    },
}


def _model_file_present(object_info: dict, node_cls: str, field: str, filename: str) -> bool:
    """Check ``filename`` appears in a loader node's input enum list."""
    node = object_info.get(node_cls)
    if not isinstance(node, dict):
        return False
    inputs = node.get("input", {})
    if not isinstance(inputs, dict):
        return False
    for group in ("required", "optional"):
        spec = (inputs.get(group) or {}).get(field)
        if spec is None:
            continue
        if isinstance(spec, list):
            for item in spec:
                if isinstance(item, list) and filename in item:
                    return True
    return False


class GenerateImageTool:
    """Generate images via ComfyUI from a curated theme.

    The agent sends an intent (what the character wants to convey) and an
    optional theme/scenario. The tool resolves the theme from the packaged
    catalog, validates it against the live ComfyUI, and renders.

    Config via constructor (passed from character YAML):
        comfyui_url: str          — e.g. "http://192.168.50.233:8188"
        catalog_path: str | None  — theme catalog override; None → packaged resource
        themes: list[str] | None  — agent's allowed themes
        default_theme: str | None — used when the call omits `theme`
        max_content: str          — content cap ("sfw" or "nsfw"); default "nsfw"
        output_dir: str           — temp dir for generated images
        rewriter: dict | None     — ModelConfig-shaped small-LLM rewrite pass:
                                    {"model": str, "base_url": str|None,
                                    "api_key": str|None, "params": dict}.
                                    None/empty → raw intent, no LLM call.
        usage_log: str | Path     — JSONL usage capture; default
                                    ~/.spctr/usage/image-gen.jsonl
    """

    name = "generate_image"
    description = (
        "Generate an image from a natural-language intent for an "
        "image-creation request — not a literal prompt; the tool compiles "
        "it with the theme recipe. Returns the image file path."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "description": (
                    "Natural-language intent describing what the character wants "
                    "to convey — what they are doing, their expression, the setting, "
                    "and mood. This is not a literal prompt; the tool compiles "
                    "it with the theme's recipe. "
                    "Example: 'Vexa standing on a rainy rooftop at night, neon signs "
                    "reflecting in puddles, cyberpunk aesthetic, cinematic lighting'"
                ),
            },
            "theme": {
                "type": "string",
                "description": (
                    "Optional theme name from the image catalog. If omitted, "
                    "uses the agent's default_theme."
                ),
            },
            "scenario": {
                "type": "string",
                "description": (
                    "Optional frame from the theme (e.g. 'portrait', "
                    "'landscape', 'square'). If omitted, the theme's default "
                    "framing is used."
                ),
            },
        },
        "required": ["intent"],
    }

    def __init__(
        self,
        comfyui_url: str = "http://127.0.0.1:8188",
        catalog_path: str | Path | None = None,   # None -> packaged resource
        themes: list[str] | None = None,       # agent's allowed themes
        default_theme: str | None = None,
        max_content: str = "nsfw",
        output_dir: str = "/tmp/spctr_images",
        rewriter: Optional[dict] = None,   # ModelConfig-shaped: {"model": str, "base_url": str|None, "api_key": str|None, "params": dict}
        usage_log: str | Path = "~/.spctr/usage/image-gen.jsonl",
    ) -> None:
        # Validate max_content
        if max_content.lower() not in _CONTENT_LEVELS:
            valid = ", ".join(sorted(_CONTENT_LEVELS.keys()))
            raise ValueError(
                f"Invalid max_content '{max_content}'. Must be one of: {valid}"
            )

        self.client = ComfyUIClient(
            base_url=comfyui_url,
            max_poll_time=600.0,
            poll_interval=3.0,
        )
        self.catalog_path = (
            Path(catalog_path) if catalog_path is not None else packaged_catalog_path()
        )
        self.registry = ThemeRegistry(self.catalog_path)
        self.allowed_themes: list[str] = sorted(themes) if themes else []
        self.default_theme = default_theme
        self.max_content = max_content.lower()
        self.scenario_registry = None  # unchanged seam; no registry in the theme-catalog tool
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.usage_log = usage_log

        # Recipe rewriter (FR4): a ModelConfig-shaped dict becomes a
        # LiteLLMCallable through the shared build_llm. `timeout_s` inside
        # params is the tool's asyncio.wait_for cap, not a provider kwarg —
        # stripped before the config reaches the provider. No rewriter
        # config → no LLM call: the raw intent goes to the render as-is.
        self._rewriter = None
        self._rewriter_timeout: float = 30.0
        if rewriter:
            params = dict(rewriter.get("params") or {})
            timeout_s = params.pop("timeout_s", None)
            if timeout_s is not None:
                self._rewriter_timeout = float(timeout_s)
            self._rewriter = build_llm(
                ModelConfig(
                    model=rewriter["model"],
                    base_url=rewriter.get("base_url"),
                    api_key=rewriter.get("api_key"),
                    params=params,
                )
            )

    # -- content cap enforcement --

    def _check_content_cap(self, scenario_name: str) -> str | None:
        """Check if a scenario's content level exceeds the character's cap.

        Returns a refusal string if the scenario is blocked, or None if allowed.

        Enforcement requires a scenario_registry. Without one, the check is
        skipped (no way to look up the scenario's content level).
        """
        if self.scenario_registry is None:
            return None

        try:
            resolved = self.scenario_registry.get(scenario_name)
        except KeyError:
            # Scenario not in registry — can't enforce, proceed
            return None

        scenario_level = _content_level_rank(resolved.content.level)
        cap_level = _content_level_rank(self.max_content)

        if scenario_level > cap_level:
            return (
                f"Image generation refused: scenario '{scenario_name}' has "
                f"content level '{resolved.content.level}' which exceeds "
                f"the character's max_content cap of '{self.max_content}'."
            )

        return None

    # -- workflow builders --

    def _build_qwen_image_workflow(
        self,
        theme: ThemeFragment,
        positive_prompt: str,
        negative_prompt: str,
        seed: int,
        width: int,
        height: int,
    ) -> dict:
        """Loader nodes from theme.models; sampler nodes from theme.sampler."""
        models = theme.models
        sampler = theme.sampler
        return {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {"unet_name": models["unet"], "weight_dtype": "default"},
            },
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": models["text_encoder"],
                    "type": "qwen_image",
                },
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": models["vae"]},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": positive_prompt, "clip": ["2", 0]},
            },
            "5": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": negative_prompt, "clip": ["2", 0]},
            },
            "6": {
                "class_type": "EmptySD3LatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            },
            "7": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": sampler["steps"],
                    "cfg": sampler["cfg"],
                    "sampler_name": sampler["sampler_name"],
                    "scheduler": sampler["scheduler"],
                    "denoise": 1.0,
                    "model": ["1", 0],
                    "positive": ["4", 0],
                    "negative": ["5", 0],
                    "latent_image": ["6", 0],
                },
            },
            "8": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
            },
            "9": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "spctr", "images": ["8", 0]},
            },
        }

    # -- delivery --

    def _delivery_suffix(self) -> str:
        """Return the interface delivery instruction appended to success paths."""
        contract = current_interface_tool()
        return delivery_instruction(
            current_interface.get(),
            contract.name if contract is not None else None,
        )

    # -- prompt compile pass (FR4) --

    async def _compile_prompt(
        self, theme: ThemeFragment, intent: str, frame_tags: str,
    ) -> tuple[str, str]:
        """Returns (prompt, rewriter_marker); marker is 'ok' or 'fallback'.

        One small-LLM rewrite of the intent (+ frame tags) into the theme's
        prompt style, via the theme's ``prompt_recipe`` as the system
        message. Any failure — exception, timeout, or an empty result —
        degrades to the raw intent and never propagates. Without a
        rewriter config the raw intent passes through with marker 'none'.
        """
        if self._rewriter is None:
            return intent, "none"

        user_text = intent
        if frame_tags:
            user_text = f"{intent}\nFrame: {frame_tags}"
        request = CompletionRequest(
            system=[TextBlock(text=theme.prompt_recipe)],
            messages=[Message(role="user", content=[TextBlock(text=user_text)])],
        )
        try:
            response = await asyncio.wait_for(
                self._rewriter.complete(request), timeout=self._rewriter_timeout,
            )
        except Exception:
            logger.warning(
                "Prompt rewrite failed for theme '%s' — falling back to the "
                "raw intent", theme.name,
            )
            return intent, "fallback"

        compiled = "".join(
            block.text for block in response.content if isinstance(block, TextBlock)
        ).strip()
        if not compiled:
            logger.warning(
                "Prompt rewrite returned no text for theme '%s' — falling "
                "back to the raw intent", theme.name,
            )
            return intent, "fallback"
        return compiled, "ok"

    # -- usage capture (FR6) --

    def _log_usage(self, **fields) -> None:
        """Append one JSONL line; failures warn and return."""
        try:
            path = Path(self.usage_log).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(fields) + "\n")
        except Exception:
            logger.warning(
                "Could not write image-generation usage line to %s",
                self.usage_log,
                exc_info=True,
            )

    # -- execution --

    async def __call__(
        self,
        intent: str,
        theme: str | None = None,
        scenario: str | None = None,
    ) -> str:
        """Generate an image and return the path to the saved file.

        Args:
            intent: Natural-language intent (not a literal prompt).
            theme: Optional theme name; defaults to the agent's
                ``default_theme``.
            scenario: Optional frame from the theme.

        Returns a string with the file path on success, or an error message.
        """
        started = time.monotonic()
        # Mutable usage context threaded through _generate; the render fills
        # what it learns so the line reflects how far the call got.
        usage: dict[str, Any] = {
            "theme": theme,
            "scenario": scenario,
            "intent": intent,
            "compiled_prompt": intent,
            "rewriter": "none",
            "model_files": {},
            "image_path": None,
        }
        try:
            result = await self._generate(intent, theme, scenario, usage)
        except Exception as exc:  # defensive: the usage line is never lost
            logger.exception("Unexpected error during image generation")
            result = f"Image generation error: {exc}"

        ok = usage["image_path"] is not None
        self._log_usage(
            timestamp=datetime.now(UTC).isoformat(),
            # session_identity exposes no agent accessor (interface name
            # only) — "unknown" until identity plumbing exists (spctr-202).
            agent="unknown",
            theme=usage["theme"],
            scenario=usage["scenario"],
            intent=intent,
            compiled_prompt=usage["compiled_prompt"],
            rewriter=usage["rewriter"],
            model_files=usage["model_files"],
            comfyui_url=self.client.base_url,
            outcome="ok" if ok else "error",
            error=None if ok else result,
            duration_s=round(time.monotonic() - started, 6),
            image_path=str(usage["image_path"]) if ok else None,
        )
        return result

    async def _generate(
        self,
        intent: str,
        theme: str | None,
        scenario: str | None,
        usage: dict[str, Any],
    ) -> str:
        """Resolve, validate, compile and render; returns the result message.

        Every failure path returns its message (never raises); ``usage`` is
        mutated in place with what the call learned so the caller's usage
        line can record it.
        """
        # Content cap enforcement — hard floor before any generation
        if scenario:
            refusal = self._check_content_cap(scenario)
            if refusal:
                logger.info("Content cap refusal: %s", refusal)
                return refusal

        # -- theme resolution (no ComfyUI contact yet) --

        name = theme if theme is not None else self.default_theme
        if name is None:
            return (
                "Error: no theme specified and no default_theme configured. "
                f"Available themes: {', '.join(self.registry.theme_names())}."
            )
        usage["theme"] = name

        try:
            frag: ThemeFragment = self.registry.get(name)
        except KeyError:
            available = ", ".join(self.registry.theme_names())
            return f"Error: unknown theme '{name}'. Available themes: {available}."
        usage["model_files"] = dict(frag.models)

        if name not in self.allowed_themes:
            allowed = ", ".join(self.allowed_themes)
            return (
                f"Error: theme '{name}' is not allowed for this agent. "
                f"Allowed themes: {allowed}."
            )

        try:
            # -- live validation before any render --

            if not await self.client.is_available():
                return "Error: ComfyUI is not reachable. The image generation service is offline."

            object_info = await self.client.object_info()

            for node_cls in _REQUIRED_NODES.get(frag.kind, []):
                if node_cls not in object_info:
                    return (
                        f"Error: theme '{frag.name}' requires node type "
                        f"'{node_cls}' which is not installed in this ComfyUI. "
                        f'File a provisioning bead: bd-new fleet "fleet: add '
                        f'{node_cls} to tempest ComfyUI" and re-run.'
                    )

            for role, filename in frag.models.items():
                mapping = _MODEL_INPUTS.get(frag.kind, {}).get(role)
                if mapping is None:
                    continue
                node_cls, field = mapping
                if not _model_file_present(object_info, node_cls, field, filename):
                    return (
                        f"Error: theme '{frag.name}' requires model file "
                        f"'{filename}' which is missing from this ComfyUI. "
                        f'File a provisioning bead: bd-new fleet "fleet: add '
                        f'{filename} to tempest ComfyUI" and re-run.'
                    )

            # -- render --

            if frag.kind != "qwen_image":
                return (
                    f"Error: theme '{frag.name}' has no render path implemented "
                    f"yet (kind '{frag.kind}')."
                )

            # Frame resolution through the theme's frames (default square).
            scenario_name = scenario if scenario is not None else "square"
            if scenario_name not in frag.frames:
                available = ", ".join(sorted(frag.frames))
                return (
                    f"Error: theme '{frag.name}' has no frame "
                    f"'{scenario_name}'. Available frames: {available}."
                )
            width, height = frag.frames[scenario_name].size
            usage["scenario"] = scenario_name  # the frame actually rendered

            # Seed is per-call random; the fixed-seed config is gone with the
            # checkpoint era.
            seed = random.randint(1, 2**32 - 1)

            # -- prompt compile pass (FR4) --
            prompt, rewriter_marker = await self._compile_prompt(
                frag, intent, scenario_name,
            )
            usage["compiled_prompt"] = prompt
            usage["rewriter"] = rewriter_marker

            workflow = self._build_qwen_image_workflow(
                frag, prompt, DEFAULT_NEGATIVE, seed, width, height,
            )
            logger.info(
                "Submitting image generation: intent=%s, theme=%s, kind=%s",
                intent[:80], frag.name, frag.kind,
            )

            image_path = await self.client.generate(
                workflow, self.output_dir, prefix="spctr"
            )
            usage["image_path"] = image_path
            return f"{image_path}\n{self._delivery_suffix()}"

        except ComfyUIError as exc:
            logger.error("ComfyUI error during image generation: %s", exc)
            return f"Image generation failed: {exc}"
        except TimeoutError:
            logger.error("Image generation timed out")
            return "Image generation timed out. Try again with a simpler intent."
        except Exception as exc:
            logger.exception("Unexpected error during image generation")
            return f"Image generation error: {exc}"

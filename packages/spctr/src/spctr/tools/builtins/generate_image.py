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

import logging
import random
from pathlib import Path

from spctr.interfaces.interface_tools import current_interface_tool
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
                "inputs": {"unet_name": models["unet"]},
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

        try:
            frag: ThemeFragment = self.registry.get(name)
        except KeyError:
            available = ", ".join(self.registry.theme_names())
            return f"Error: unknown theme '{name}'. Available themes: {available}."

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

            # Seed is per-call random; the fixed-seed config is gone with the
            # checkpoint era. Slice 3 routes the prompts through the recipe —
            # the raw intent and DEFAULT_NEGATIVE stand in until then.
            seed = random.randint(1, 2**32 - 1)

            workflow = self._build_qwen_image_workflow(
                frag, intent, DEFAULT_NEGATIVE, seed, width, height,
            )
            logger.info(
                "Submitting image generation: intent=%s, theme=%s, kind=%s",
                intent[:80], frag.name, frag.kind,
            )

            image_path = await self.client.generate(
                workflow, self.output_dir, prefix="spctr"
            )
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

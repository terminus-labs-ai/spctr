"""Theme catalog loader + validation.

Loads an image_themes.yaml defining curated image-generation themes.
Each theme declares its kind, concrete model files, prompt recipe,
sampler defaults and frames (scenario → size). Validated at load
time; an invalid catalog is a construction error — never a call-time
surprise.
"""

from __future__ import annotations

from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

# ---------------------------------------------------------------------------
# Catalog models
# ---------------------------------------------------------------------------

class FrameSpec(BaseModel):
    size: tuple[int, int]


class ThemeFragment(BaseModel):
    name: str
    description: str
    kind: str  # v1: "qwen_image"
    models: dict[str, str]  # {"unet": "...", "text_encoder": "...", "vae": "..."}
    prompt_recipe: str  # rewrite instructions for the dialect
    sampler: dict[str, Any]  # {"steps": int, "cfg": float, "sampler_name": str, "scheduler": str}
    frames: dict[str, FrameSpec]  # scenario name -> size; empty dict = frameless


class ThemeCatalog(BaseModel):
    themes: dict[str, ThemeFragment]


# ---------------------------------------------------------------------------
# Validation error
# ---------------------------------------------------------------------------

class ThemeConfigError(Exception):
    """Raised when image_themes.yaml fails validation."""


# ---------------------------------------------------------------------------
# Registry — loads and validates
# ---------------------------------------------------------------------------

class ThemeRegistry:
    """Loads and validates the theme catalog.

    Validates at construction; an invalid catalog raises
    :class:`ThemeConfigError` instead of failing at call time.

    Usage:
        registry = ThemeRegistry(path_to_yaml)
        theme = registry.get("general")   # KeyError if unknown
        names = registry.theme_names()    # sorted list[str]
    """

    def __init__(self, config_path: str | Path) -> None:
        raw = self._load_yaml(config_path)
        catalog = self._parse_and_validate(raw)
        self._themes: dict[str, ThemeFragment] = catalog.themes
        self._validate_names()

    @staticmethod
    def _load_yaml(config_path: str | Path) -> dict[str, Any]:
        path = Path(config_path)
        if not path.exists():
            raise ThemeConfigError(f"Theme catalog not found: {path}")

        text = path.read_text()
        raw = yaml.safe_load(text)
        if raw is None:
            raise ThemeConfigError(f"Theme catalog is empty: {path}")
        if not isinstance(raw, dict):
            raise ThemeConfigError(
                f"Theme catalog must be a YAML mapping, got {type(raw).__name__}: {path}"
            )
        return raw

    @staticmethod
    def _parse_and_validate(raw: dict[str, Any]) -> ThemeCatalog:
        try:
            return ThemeCatalog(**raw)
        except ValidationError as exc:
            errors = "; ".join(str(e) for e in exc.errors())
            raise ThemeConfigError(f"Invalid theme catalog: {errors}") from exc

    def _validate_names(self) -> None:
        mismatched = [
            key for key, theme in self._themes.items() if theme.name != key
        ]
        if mismatched:
            raise ThemeConfigError(
                "Theme catalog validation failed: entry name must match its "
                f"catalog key. Mismatched: {sorted(mismatched)}"
            )

    # -- Public API --

    def get(self, name: str) -> ThemeFragment:
        """Get a theme by name.

        Raises:
            KeyError: If the theme name doesn't exist (the caller converts
                this to a refusal).
        """
        if name not in self._themes:
            raise KeyError(name)
        return self._themes[name]

    def theme_names(self) -> list[str]:
        """Return sorted list of theme names."""
        return sorted(self._themes.keys())


# ---------------------------------------------------------------------------
# Packaged default
# ---------------------------------------------------------------------------

def packaged_catalog_path() -> Path:
    """Resolve the packaged ``spctr/resources/themes/image_themes.yaml``.

    Returns a real filesystem path (valid for normal installs; the
    ``as_file`` context keeps it correct for zip-imported wheels too).
    """
    with as_file(files("spctr.resources.themes").joinpath("image_themes.yaml")) as path:
        return path

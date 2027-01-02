"""Tests for per-character content cap config (spc-71) — theme-catalog era.

The GenerateImageTool accepts a max_content cap (sfw|nsfw) from character
config. The cap seam (_check_content_cap / _CONTENT_LEVELS) is unchanged
(dec-1412): without a scenario registry the enforcement check is skipped,
and the theme-catalog tool ships no registry — the seam is inert until a
registry mechanism returns.

This is a hard floor, independent of the model's scenario choice.
"""

from __future__ import annotations

import pytest
from spctr.tools.builtins.generate_image import (
    _CONTENT_LEVELS,
    GenerateImageTool,
    _content_level_rank,
)

# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------

class TestContentCapConstructor:
    def test_default_max_content_is_nsfw(self):
        """Default cap is nsfw (most permissive)."""
        tool = GenerateImageTool()
        assert tool.max_content == "nsfw"

    def test_sfw_cap_accepted(self):
        tool = GenerateImageTool(max_content="sfw")
        assert tool.max_content == "sfw"

    def test_nsfw_cap_accepted(self):
        tool = GenerateImageTool(max_content="nsfw")
        assert tool.max_content == "nsfw"

    def test_invalid_cap_raises(self):
        """Unknown content level raises ValueError."""
        with pytest.raises(ValueError, match="max_content"):
            GenerateImageTool(max_content="ecchi")

    def test_cap_is_lowercased(self):
        tool = GenerateImageTool(max_content="SFW")
        assert tool.max_content == "sfw"


# ---------------------------------------------------------------------------
# Unchanged seam — no registry in the theme-catalog tool
# ---------------------------------------------------------------------------

class TestContentCapSeamUnchanged:
    def test_no_registry_skips_enforcement(self):
        """Without a registry, cap enforcement is skipped (no scenario lookup)."""
        tool = GenerateImageTool(max_content="sfw")
        assert tool.scenario_registry is None
        assert tool._check_content_cap("boudoir") is None

    def test_seam_never_refuses_any_scenario(self):
        """The seam stays inert for any scenario name while no registry exists."""
        tool = GenerateImageTool(max_content="sfw")
        for scenario in ("boudoir", "selfie", "unknown_preset", ""):
            assert tool._check_content_cap(scenario) is None


# ---------------------------------------------------------------------------
# Content level comparison
# ---------------------------------------------------------------------------

class TestContentLevelComparison:
    def test_sfw_below_nsfw(self):
        """sfw level is below nsfw level."""
        assert _content_level_rank("sfw") < _content_level_rank("nsfw")

    def test_same_level_allowed(self):
        """Same level is allowed (cap == scenario level)."""
        assert _content_level_rank("sfw") <= _content_level_rank("sfw")
        assert _content_level_rank("nsfw") <= _content_level_rank("nsfw")

    def test_unknown_level_is_most_restrictive(self):
        assert _content_level_rank("ecchi") == 0

    def test_content_levels_table(self):
        assert _CONTENT_LEVELS == {"sfw": 0, "nsfw": 1}

"""Tests for builtin-skill override logging (spctr-19, AC1).

The vault ``skills/solid-review/SKILL.md`` deliberately overrides the
``builtin.DEFAULT_SKILLS`` solid-review skill — later-wins is the designed
tiering. ``SkillRegistry.register`` must log that collision at INFO, while
non-builtin collisions keep logging at WARNING.  The severity switch rides
on a new ``Skill.is_builtin`` flag (default ``False``) that only
``skills/builtin.py`` sets.
"""
from __future__ import annotations

import logging

import pytest

from spctr.skills.core import Skill, SkillRegistry


class TestBuiltinOverrideLogging:
    def test_overwriting_registered_builtin_logs_info_not_warning(self, caplog):
        """AC1-r1: builtin collision logs INFO, never WARNING, and overwrites."""
        builtin_skill = Skill(
            name="solid-review",
            description="Builtin solid-review skill.",
            is_builtin=True,
        )
        vault_override = Skill(
            name="solid-review",
            description="Vault override of solid-review.",
        )

        registry = SkillRegistry()
        registry.register(builtin_skill)
        with caplog.at_level(logging.INFO, logger="spctr.skills.core"):
            registry.register(vault_override)

        overwrite_records = [
            r
            for r in caplog.records
            if "already registered" in r.getMessage() and "solid-review" in r.getMessage()
        ]
        assert len(overwrite_records) == 1
        record = overwrite_records[0]
        assert record.levelno == logging.INFO
        # No WARNING record for the same collision.
        assert not any(
            r.levelno >= logging.WARNING
            and "already registered" in r.getMessage()
            and "solid-review" in r.getMessage()
            for r in caplog.records
        )
        # The overwrite happened: later-wins.
        assert registry.get("solid-review") is vault_override

    def test_overwriting_non_builtin_still_logs_warning(self, caplog):
        """AC1-r2: non-builtin collision keeps WARNING and last registration wins."""
        skill_a = Skill(name="dup-skill", description="First registration.")
        skill_a2 = Skill(name="dup-skill", description="Second registration.")

        registry = SkillRegistry()
        registry.register(skill_a)
        with caplog.at_level(logging.WARNING, logger="spctr.skills.core"):
            registry.register(skill_a2)

        overwrite_records = [
            r
            for r in caplog.records
            if "already registered" in r.getMessage() and "dup-skill" in r.getMessage()
        ]
        assert len(overwrite_records) == 1
        assert overwrite_records[0].levelno == logging.WARNING
        # The overwrite happened: last registration wins.
        assert registry.get("dup-skill") is skill_a2

    def test_is_builtin_defaults_to_false(self):
        """The flag exists with default False so existing constructors are unaffected."""
        skill = Skill(name="plain", description="A plain skill.")
        assert skill.is_builtin is False

    def test_builtin_module_skills_carry_the_flag(self):
        """The shipped builtins are the only skills expected to raise INFO."""
        from spctr.skills.builtin import DEFAULT_SKILLS

        assert len(DEFAULT_SKILLS) >= 2
        for skill in DEFAULT_SKILLS:
            assert skill.is_builtin is True

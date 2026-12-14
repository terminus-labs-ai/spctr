"""Docs pinning: every ``SpctrConfig`` top-level field stays documented.

The top-level ``SpctrConfig`` surface had no pin, so ``hooks`` (spc-1180)
shipped undocumented in ``docs/CONFIG-REFERENCE.md`` and
``config.example.yaml`` (the spc-1180 acceptance finding, spc-1183). This
pins the top-level surface the way
``test_zulip_config_docs.py`` pins the ``ZulipConfig`` field table: parse
the real documents, one check per ``model_fields`` key.

A key counts as top-level-documented in ``docs/CONFIG-REFERENCE.md`` iff
either (1) a top-level ``## `` heading is named after it (case-insensitive,
ignoring the trailing words "section"/"interface"), or (2) a ``### ``
sub-heading carries a dotted path whose first component equals the key.
Everything else must appear in ``ALLOWLIST`` naming where the field is
actually referenced instead (or "not yet documented"). The allowlist is
non-empty by design: ``active_model`` and ``continuity`` have no section,
and the ``repl_handoff_*`` / store-path fields are referenced in prose or
tables rather than a top-level section.

Red on base ``ec37234`` for the right reason: at base the only
``model_fields`` key without a section, a dotted sub-heading or an
allowlist entry is ``hooks``, and the test names it.
"""
from __future__ import annotations

from pathlib import Path

from spctr.config import SpctrConfig

# Key -> where it is referenced instead of a top-level section / dotted
# sub-heading in docs/CONFIG-REFERENCE.md.
ALLOWLIST: dict[str, str] = {
    "active_model": "not yet documented",
    "continuity": "not yet documented",
    "repl_handoff_start": "REPL handoff messages table (Agent section)",
    "repl_handoff_end": "REPL handoff messages table (Agent section)",
    "repl_handoff_stop": "REPL handoff messages table (Agent section)",
    "provenance_store_path": "Live reload > What needs a restart table; agent.resume prose",
    "memory_store_dsn": "Live reload > What needs a restart table",
}


def _top_level_documented_keys(reference: str) -> set[str]:
    """Keys documented by a top-level section or a dotted sub-heading.

    (1) A ``## `` heading named after the key: strip a trailing "section"
    or "interface" word and compare case-insensitively (``## Agent section``
    -> agent, ``## Discord Interface`` -> discord, ``## Hooks`` -> hooks).
    (2) A ``### `` sub-heading whose first dotted component equals the key
    (``### agent.name`` -> agent, ``### pipeline.token_budget`` -> pipeline).
    """
    keys: set[str] = set()
    for line in reference.splitlines():
        if line.startswith("## "):
            name = line[3:].strip().lower()
            for tail in ("section", "interface"):
                if name.endswith(" " + tail):
                    name = name[: -(len(tail) + 1)].strip()
            if name:
                keys.add(name)
        elif line.startswith("### "):
            first = line[4:].strip().split(" ")[0]
            if "." in first:
                keys.add(first.split(".", 1)[0])
    return keys


def test_spctr_top_level_fields_documented():
    """Every SpctrConfig top-level field has a section, dotted sub-heading,
    or an allowlist entry in docs/CONFIG-REFERENCE.md."""
    root = Path(__file__).resolve().parents[1]
    reference = (root / "docs" / "CONFIG-REFERENCE.md").read_text()
    documented = _top_level_documented_keys(reference)
    model_fields = set(SpctrConfig.model_fields)
    missing = sorted(
        key for key in model_fields
        if key not in documented and key not in ALLOWLIST
    )
    assert not missing, (
        "SpctrConfig top-level fields with no top-level section in "
        "docs/CONFIG-REFERENCE.md, no dotted sub-heading, and no allowlist "
        f"entry: {missing}. Add a `## <Key>` section (or a `### "
        "<key>.<field>` sub-heading) or an ALLOWLIST entry naming where "
        "the field is documented instead."
    )


def test_spctr_top_level_fields_in_example_yaml():
    """Every SpctrConfig top-level field is named in config.example.yaml."""
    root = Path(__file__).resolve().parents[1]
    example = (root / "config.example.yaml").read_text()
    lines = example.splitlines()
    model_fields = set(SpctrConfig.model_fields)
    missing = sorted(
        key for key in model_fields
        if not any(
            line.split(":", 1)[0].strip() == key
            or line.lstrip().startswith(f"# {key}:")
            or line.lstrip().startswith(f"#  {key}:")
            for line in lines
        )
        and key not in ALLOWLIST
    )
    assert not missing, (
        "SpctrConfig top-level fields absent from config.example.yaml: "
        f"{missing}. Name each in an (optionally commented) example block "
        "or add an ALLOWLIST entry naming where the field is documented "
        "instead."
    )

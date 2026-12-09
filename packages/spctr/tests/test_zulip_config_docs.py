"""Docs pinning (spctr-16): every ``ZulipConfig`` field stays documented.

The Zulip field table in ``docs/CONFIG-REFERENCE.md`` had no test, so
``owner_window``/``history_restore_limit`` shipped undocumented (spctr-14)
and ``idle_ttl``/``wake_anchor``/``wake_catch_up_limit`` sat half-documented
as "CLI flags that need no YAML key". This pins the table the way
``test_resume_zulip.py::test_resume_defaults_and_documentation`` pins the
``agent.resume`` table: parse the real documents, one row per
``model_fields`` key.

Each key must either own a row ``| `field` | type | `default` | prose |``
in the Zulip field table (rows start at a bare backticked field name; the
ephemeral-flag table rows start with ```--flag` `` and the restart table's
``| Config | Why |`` rows start with ``zulip.``-prefixed names, so neither
is mistaken for a field row) or appear in ``ALLOWLIST`` mapping the key to
where it is documented instead. The allowlist is empty: at the head of
spctr-16 every field has a row.

Red on base ``b92c351`` for the right reason: at base the only
``model_fields`` keys without a table row are exactly ``idle_ttl``,
``wake_anchor`` and ``wake_catch_up_limit``, and the test names them.
"""
from __future__ import annotations

from pathlib import Path

from spctr.interfaces.zulip.config import ZulipConfig

# Key -> where it is documented instead of the Zulip field table.
# Empty: every ZulipConfig field owns a row in the field table.
ALLOWLIST: dict[str, str] = {}


def _field_table_rows(text: str) -> set[str]:
    """Field names owning a row in the Zulip field table.

    A field row is a table line whose first cell is a backticked name that
    does not start with ``-`` (ephemeral-flag rows are ```--flag` ``) and is
    not a dotted section path (restart-table rows are ``zulip.foo``).
    """
    fields = set()
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not cells:
            continue
        first = cells[0]
        if not (first.startswith("`") and first.endswith("`") and len(first) > 2):
            continue
        name = first[1:-1]
        if name.startswith("-") or "." in name:
            continue
        fields.add(name)
    return fields


def test_zulip_field_table_covers_every_model_field():
    """Every ZulipConfig field has a field-table row or an allowlist entry."""
    root = Path(__file__).resolve().parents[1]
    reference = (root / "docs" / "CONFIG-REFERENCE.md").read_text()
    # Scope to the Zulip Interface section: rows elsewhere (e.g. Discord)
    # must not count as Zulip documentation.
    start = reference.index("## Zulip Interface")
    end = reference.index("## Reminders")
    section = reference[start:end]
    fields = _field_table_rows(section)
    model_fields = set(ZulipConfig.model_fields)
    missing = sorted(
        key for key in model_fields
        if key not in fields and key not in ALLOWLIST
    )
    assert not missing, (
        "ZulipConfig fields with no row in the Zulip field table and no "
        f"allowlist entry: {missing}. Add a `| `<field>` | ... |` row "
        "(type, default, behavior, mode scoping) or an ALLOWLIST entry "
        "naming where the field is documented instead."
    )


def test_zulip_fields_documented_in_example_yaml():
    """The example stream-mode block names every ZulipConfig field."""
    root = Path(__file__).resolve().parents[1]
    example = (root / "config.example.yaml").read_text()
    model_fields = set(ZulipConfig.model_fields)
    # The commented example block lists every field as ``#   field: ...``;
    # a field absent from it is undocumented for the reader copying it.
    missing = sorted(
        key for key in model_fields
        if not any(
            line.lstrip().startswith(f"#   {key}:") or line.lstrip().startswith(f"#  {key}:")
            for line in example.splitlines()
        )
        and key not in ALLOWLIST
    )
    assert not missing, (
        "ZulipConfig fields absent from the stream-mode example block in "
        f"config.example.yaml: {missing}. Add them to the block or an "
        "ALLOWLIST entry naming where the field is documented instead."
    )

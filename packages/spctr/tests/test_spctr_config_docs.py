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
    "repl_handoff_indicator": "REPL handoff messages table (Agent section)",
    "repl_waiting_indicator": "REPL waiting message indicator table (Agent section)",
    "repl_queue_enabled": "REPL message queue table (Agent section)",
    "repl_queue_preview_len": "REPL message queue table (Agent section)",
    "repl_queue_notice": "REPL message queue table (Agent section)",
    "repl_queue_unavailable": "REPL message queue table (Agent section)",
    "repl_queue_status": "REPL message queue table (Agent section)",
    "repl_queue_list_header": "REPL message queue table (Agent section)",
    "repl_queue_list_item": "REPL message queue table (Agent section)",
    "repl_queue_cleared": "REPL message queue table (Agent section)",
    "repl_queue_empty": "REPL message queue table (Agent section)",
    "repl_queue_disabled": "REPL message queue table (Agent section)",
    "repl_queue_help": "REPL message queue table (Agent section)",
    "repl_queue_clear_help": "REPL message queue table (Agent section)",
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


# Payload keys the two emission sites in src/spctr/session.py send: the
# three every event carries, plus the extras of each emitted event. Checked
# against the `## Hooks` payload passage below (spctr-25, the spc-1183
# acceptance finding). A new payload key at a call site must be documented
# there too.
BASE_PAYLOAD_KEYS = ("session_id", "hook_event_name", "interface")
EVENT_PAYLOAD_KEYS = (
    ("UserPromptSubmit", ("input",)),  # top of Session.stream_message
    ("Stop", ("last_assistant_message", "background_tasks")),  # turn.complete
)

PAYLOAD_LEAD = "The payload is Claude-compatible:"


def _payload_passage(section: str) -> str:
    """The whitespace-collapsed payload passage of a section.

    Starts at the line beginning ``PAYLOAD_LEAD`` and runs to the next
    heading, so a table or prose block added further down cannot satisfy the
    pin by mentioning the keys out of context.
    """
    lines = section.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.startswith(PAYLOAD_LEAD)),
        None,
    )
    if start is None:
        return ""
    body: list[str] = []
    for line in lines[start:]:
        if line.startswith("#"):
            break
        body.append(line)
    return " ".join(" ".join(body).split())


def test_hooks_payload_keys_documented():
    """Every hook payload key an emission site sends is enumerated in the
    ``## Hooks`` payload passage, attributed to the event that carries it.

    Pins the drift the spc-1183 acceptance found: the passage listed the
    three base keys and ``Stop``'s extras but omitted ``input``, which the
    ``UserPromptSubmit`` call site at the top of ``Session.stream_message``
    sends. Requiring the event name in the same sentence as its extra keys is
    what keeps a bare dump of key names from satisfying the pin.
    """
    root = Path(__file__).resolve().parents[1]
    reference = (root / "docs" / "CONFIG-REFERENCE.md").read_text()
    _, separator, hooks = reference.partition("\n## Hooks\n")
    assert separator, "docs/CONFIG-REFERENCE.md has no `## Hooks` section"
    passage = _payload_passage(hooks.split("\n## ", 1)[0])
    assert passage, (
        f"the `## Hooks` section has no line starting {PAYLOAD_LEAD!r}"
    )

    for key in BASE_PAYLOAD_KEYS:
        assert f'"{key}"' in passage, (
            f"payload key {key!r}, carried by every hook event, is missing "
            "from the `## Hooks` payload passage."
        )

    sentences = passage.split(". ")
    for event, extras in EVENT_PAYLOAD_KEYS:
        owned = [s for s in sentences if f"`{event}`" in s]
        assert owned, (
            f"the `## Hooks` payload passage never mentions the `{event}` "
            "event, so its extra payload keys cannot be attributed."
        )
        for key in extras:
            assert any(f'"{key}"' in s for s in owned), (
                f"payload key {key!r} sent by the `{event}` emission site is "
                f"not enumerated in a `{event}` sentence of the `## Hooks` "
                "payload passage."
            )

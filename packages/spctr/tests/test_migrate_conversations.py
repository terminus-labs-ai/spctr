"""spctr-51 — migrate-conversations detects multi-agent topics (refusal).

The ``spctr migrate-conversations`` command (added in spctr-47, removed from
the delivered increment-1 build) maps legacy per-agent Zulip archive ids to
the agent-agnostic frame id. Its copy step is idempotent-per-target, so when
two agents hold a legacy archive for the same topic only the first is copied
and the second is dropped with a bare "0 entries copied" line — its turns
never reach the shared conversation. This bead pins the refusal behavior:
before ANY copy, the command detects every target with two or more distinct
legacy sources, prints one named warning per conflicted target and exits
non-zero without migrating anything. The pre-migration check demanded before
spctr-48 (confirm no topic has legacy archives from more than one agent)
IS a run of this command over the database — no separate script.

Transcribed rows (case table R1-R5, unit layer only):

- ``test_r1_two_agents_one_topic_refused_with_named_warning`` -> R1 (AC1+AC2)
- ``test_r2_single_agent_topic_copies_cleanly``                -> R2 (AC4)
- ``test_r3_re_run_after_clean_run_is_idempotent``             -> R3 (AC3)
- ``test_r4_conflicted_run_copies_nothing_anywhere``           -> R4 (AC5)
- ``test_r5_three_agents_one_warning_naming_all_sources``      -> R5 (AC2)

Every row drives the REAL ``spctr.cli._migrate_conversations`` entry point
against a REAL ``SQLiteProvenanceStore`` in a temp file, seeded through the
real store API with ``turn_archive`` entries. The store and the CLI are not
faked; only the LLM is absent (no LLM is called by the migration).

Red on base 97ccbe5 for the right reason: the entry point
``spctr.cli._migrate_conversations`` (and the ``migrate-conversations``
subcommand) does not exist on main yet — ``from spctr.cli import
_migrate_conversations`` raises ImportError, so every row fails before any
assertion runs.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sr2.models import Message, TextBlock
from sr2.pipeline.provenance import Entry, EntryOrigin
from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore


# ---------------------------------------------------------------------------
# Seeding helpers
# ---------------------------------------------------------------------------


def _legacy_entry(entry_id: str, session_id: str, turn: int, seq: int) -> Entry:
    """One turn_archive entry, shape as the spctr-47 AC21 test used."""
    return Entry(
        id=entry_id,
        content=Message(role="user", content=[TextBlock(text=entry_id)]),
        sources=(),
        origin=EntryOrigin(kind="resolver", name="turn_archivist"),
        layer="turn_archive",
        session_id=session_id,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        meta={"turn_seq": turn, "seq": seq},
    )


async def _seed(db: Path, entries: list[Entry]) -> None:
    store = SQLiteProvenanceStore(db_path=db)
    await store.connect()
    for entry in entries:
        await store.write(entry)
    await store.close()


async def _session_texts(db: Path, session_id: str) -> list[str]:
    """The turn_archive texts of a session, in append order ([] when absent)."""
    store = SQLiteProvenanceStore(db_path=db)
    await store.connect()
    try:
        entries = await store.get_session(session_id, layer="turn_archive")
        return [e.content.content[0].text for e in entries]
    finally:
        await store.close()


async def _run_migrate(db: Path, agents: set[str], capsys: Any) -> int:
    """Run the real entry point, capturing its printed output."""
    from spctr.cli import _migrate_conversations

    capsys.readouterr()  # drop any output from earlier phases of the test
    rc = await _migrate_conversations(str(db), agents)
    return rc


def _warning_lines(out: str) -> list[str]:
    return [line for line in out.splitlines() if "multiple_legacy_sources" in line]


ALPHA_TARGET = "zulip:http://x#42#Alpha"
ALPHA_MIRANDA = "zulip:miranda:http://x#42#Alpha"
ALPHA_EDI = "zulip:edi:http://x#42#Alpha"
ALPHA_VEXA = "zulip:vexa:http://x#42#Alpha"
BETA_TARGET = "zulip:http://x#42#Beta"
BETA_MIRANDA = "zulip:miranda:http://x#42#Beta"


# ---------------------------------------------------------------------------
# R1 (AC1 + AC2) — two agents, one topic: refuse, name everything, copy nothing
# ---------------------------------------------------------------------------


async def test_r1_two_agents_one_topic_refused_with_named_warning(tmp_path, capsys):
    """R1: two agents' legacy archives for one topic are detected; the run
    exits non-zero, prints a named warning naming BOTH source session ids and
    the target, copies nothing, and is deterministic across runs."""
    await _seed(
        tmp_path / "prov.db",
        [
            _legacy_entry("m0", ALPHA_MIRANDA, 0, 0),
            _legacy_entry("m1", ALPHA_MIRANDA, 0, 1),
            _legacy_entry("e0", ALPHA_EDI, 0, 0),
        ],
    )

    rc1 = await _run_migrate(tmp_path / "prov.db", {"miranda", "edi"}, capsys)
    out1 = capsys.readouterr().out
    rc2 = await _run_migrate(tmp_path / "prov.db", {"miranda", "edi"}, capsys)
    out2 = capsys.readouterr().out

    # AC1: refused, nothing landed in the target, originals intact.
    assert rc1 != 0
    assert rc1 == 1
    assert await _session_texts(tmp_path / "prov.db", ALPHA_TARGET) == []
    assert await _session_texts(tmp_path / "prov.db", ALPHA_MIRANDA) == ["m0", "m1"]
    assert await _session_texts(tmp_path / "prov.db", ALPHA_EDI) == ["e0"]

    # AC2: named, machine-greppable warning naming both sources and target.
    warnings = _warning_lines(out1)
    assert len(warnings) == 1
    line = warnings[0]
    assert "multiple_legacy_sources" in line
    assert ALPHA_TARGET in line
    assert ALPHA_MIRANDA in line
    assert ALPHA_EDI in line

    # Determinism: identical inputs => identical output and exit code.
    assert rc2 == rc1
    assert out1 == out2


# ---------------------------------------------------------------------------
# R2 (AC4) — single-agent topic: the existing clean copy path keeps working
# ---------------------------------------------------------------------------


async def test_r2_single_agent_topic_copies_cleanly(tmp_path, capsys):
    """R2: one agent's legacy archive for one topic is copied to the target
    in archive order under fresh ids, with the per-source line, no warning,
    exit 0, and the legacy original left intact."""
    await _seed(
        tmp_path / "prov.db",
        [
            _legacy_entry("b0", BETA_MIRANDA, 0, 0),
            _legacy_entry("b1", BETA_MIRANDA, 0, 1),
        ],
    )

    rc = await _run_migrate(tmp_path / "prov.db", {"miranda"}, capsys)
    out = capsys.readouterr().out

    assert rc == 0
    # Target holds exactly the N texts in archive order (fresh ids minted).
    assert await _session_texts(tmp_path / "prov.db", BETA_TARGET) == ["b0", "b1"]
    # Per-source copy line present; no warning anywhere.
    assert f"{BETA_MIRANDA} -> {BETA_TARGET}: 2 entries copied" in out
    assert "multiple_legacy_sources" not in out
    # The legacy session stays intact.
    assert await _session_texts(tmp_path / "prov.db", BETA_MIRANDA) == ["b0", "b1"]


# ---------------------------------------------------------------------------
# R3 (AC3) — re-run after a clean run: idempotent, 0 new entries, no warning
# ---------------------------------------------------------------------------


async def test_r3_re_run_after_clean_run_is_idempotent(tmp_path, capsys):
    """R3: re-running the migration on the same database after a successful
    copy copies 0 new entries, prints no warning, and exits 0."""
    await _seed(
        tmp_path / "prov.db",
        [
            _legacy_entry("b0", BETA_MIRANDA, 0, 0),
            _legacy_entry("b1", BETA_MIRANDA, 0, 1),
        ],
    )

    rc1 = await _run_migrate(tmp_path / "prov.db", {"miranda"}, capsys)
    assert rc1 == 0

    rc2 = await _run_migrate(tmp_path / "prov.db", {"miranda"}, capsys)
    out2 = capsys.readouterr().out

    assert rc2 == 0
    # 0 new entries: the target still holds exactly the N original copies.
    assert await _session_texts(tmp_path / "prov.db", BETA_TARGET) == ["b0", "b1"]
    # No duplicate warning on the re-run.
    assert "multiple_legacy_sources" not in out2


# ---------------------------------------------------------------------------
# R4 (AC5) — whole-run refusal: detection happens before ANY copy
# ---------------------------------------------------------------------------


async def test_r4_conflicted_run_copies_nothing_anywhere(tmp_path, capsys):
    """R4: a database holding a conflicted (two-agent) topic AND a clean
    single-agent topic is refused as a whole — the Alpha warning is printed
    and the clean Beta target receives nothing: no partial migration."""
    await _seed(
        tmp_path / "prov.db",
        [
            _legacy_entry("m0", ALPHA_MIRANDA, 0, 0),
            _legacy_entry("m1", ALPHA_MIRANDA, 0, 1),
            _legacy_entry("e0", ALPHA_EDI, 0, 0),
            _legacy_entry("b0", BETA_MIRANDA, 0, 0),
            _legacy_entry("b1", BETA_MIRANDA, 0, 1),
        ],
    )

    rc = await _run_migrate(tmp_path / "prov.db", {"miranda", "edi"}, capsys)
    out = capsys.readouterr().out

    # The conflicted run exits non-zero and reports the Alpha topic...
    assert rc != 0
    warnings = _warning_lines(out)
    assert len(warnings) == 1
    assert ALPHA_TARGET in warnings[0]
    assert ALPHA_MIRANDA in warnings[0]
    assert ALPHA_EDI in warnings[0]
    # ...and the clean Beta topic was NOT migrated (detection before any copy).
    assert await _session_texts(tmp_path / "prov.db", BETA_TARGET) == []
    assert await _session_texts(tmp_path / "prov.db", ALPHA_TARGET) == []


# ---------------------------------------------------------------------------
# R5 (AC2) — one warning per target naming ALL sources; foreign ids ignored
# ---------------------------------------------------------------------------


async def test_r5_three_agents_one_warning_naming_all_sources(tmp_path, capsys):
    """R5: three agents' archives for one topic yield ONE warning line for
    the target naming all three source session ids (per target, not per
    pair), exit non-zero, nothing copied. A non-zulip session id in the DB
    is ignored without error and never appears in a warning."""
    foreign_id = "discord:chan#X"
    await _seed(
        tmp_path / "prov.db",
        [
            _legacy_entry("m0", ALPHA_MIRANDA, 0, 0),
            _legacy_entry("e0", ALPHA_EDI, 0, 0),
            _legacy_entry("v0", ALPHA_VEXA, 0, 0),
            _legacy_entry("f0", foreign_id, 0, 0),
        ],
    )

    rc = await _run_migrate(
        tmp_path / "prov.db", {"miranda", "edi", "vexa"}, capsys
    )
    out = capsys.readouterr().out

    # Exactly ONE warning for the target, naming all three sources.
    warnings = _warning_lines(out)
    assert len(warnings) == 1
    line = warnings[0]
    assert "multiple_legacy_sources" in line
    assert ALPHA_TARGET in line
    assert ALPHA_MIRANDA in line
    assert ALPHA_EDI in line
    assert ALPHA_VEXA in line

    # Refused, nothing copied; the non-zulip session is untouched and never
    # mentioned in any warning.
    assert rc != 0
    assert await _session_texts(tmp_path / "prov.db", ALPHA_TARGET) == []
    assert foreign_id not in out
    assert await _session_texts(tmp_path / "prov.db", foreign_id) == ["f0"]


# ---------------------------------------------------------------------------
# sr2-198: busy timeout threading through migrate-conversations (AC2)
# ---------------------------------------------------------------------------


class TestMigrateBusyTimeout:
    """The config-resolved migration path passes the pipeline's
    provenance_busy_timeout_ms to the store; an explicit --db invocation
    without a resolvable config keeps the 5000 ms default."""

    def _capture_store_kwargs(self, monkeypatch):
        import sr2.pipeline.stores.sqlite as sqlite_mod

        recorded: list[dict] = []
        Real = sqlite_mod.SQLiteProvenanceStore

        class Spy(Real):
            def __init__(self, *args, **kwargs):
                recorded.append(kwargs)
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(sqlite_mod, "SQLiteProvenanceStore", Spy)
        return recorded

    async def test_explicit_db_keeps_default_5000(self, tmp_path, capsys, monkeypatch):
        recorded = self._capture_store_kwargs(monkeypatch)
        db = tmp_path / "prov.db"
        await _seed(db, [])
        recorded.clear()
        from spctr.cli import _migrate_conversations

        rc = await _migrate_conversations(str(db), {"miranda"})
        assert rc == 0
        # Direct async entry defaults to 5000 (no config in play).
        assert recorded and recorded[0].get("busy_timeout_ms", 5000) == 5000

    def test_cli_explicit_db_bypasses_config_and_keeps_default(
        self, tmp_path, capsys, monkeypatch
    ):
        recorded = self._capture_store_kwargs(monkeypatch)
        db = tmp_path / "prov.db"
        asyncio.run(_seed(db, []))
        recorded.clear()

        def _boom(*args, **kwargs):
            raise AssertionError("resolve_config must not run for --db")

        monkeypatch.setattr("spctr.cli.resolve_config", _boom)
        from spctr.cli import _run_migrate_conversations

        rc = _run_migrate_conversations(["--db", str(db)])
        assert rc == 0
        assert recorded and recorded[0].get("busy_timeout_ms", 5000) == 5000

    def test_cli_config_resolved_path_passes_configured_value(
        self, tmp_path, capsys, monkeypatch
    ):
        recorded = self._capture_store_kwargs(monkeypatch)
        db = tmp_path / "prov.db"
        asyncio.run(_seed(db, []))
        recorded.clear()

        class _FakePipeline:
            provenance_busy_timeout_ms = 1234

        class _FakeConfig:
            pipeline = _FakePipeline()
            provenance_store_path = ""

        monkeypatch.setattr("spctr.cli.resolve_config", lambda *a, **k: _FakeConfig())
        monkeypatch.setattr(
            "spctr.runtime.Runtime._resolve_provenance_path",
            staticmethod(lambda config: str(db)),
        )
        from spctr.cli import _run_migrate_conversations

        rc = _run_migrate_conversations(["fake-config.yaml"])
        assert rc == 0
        assert recorded, "the store was never constructed"
        assert recorded[0]["busy_timeout_ms"] == 1234

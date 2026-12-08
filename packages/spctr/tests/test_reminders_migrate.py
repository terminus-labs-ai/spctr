"""AC20 (FR 39, spctr): the existing sqlite reminder store migrates once.

Case-table row (harbinger-increment-2-cases.md, section "AC20 — spctr
reminders as files"):

- AC20-3 an existing sqlite store with rows on first start → rows
  migrated to files once; the sqlite file renamed, not deleted; a second
  start migrates nothing.

(FR 39: "existing rows migrate once on first start"; AC20: "an existing
sqlite store migrates once on start and is left in place renamed.")

The fixture sqlite file is built with the current spctr reminder schema
(the 17-column set, pinned verbatim from the spc-139..spc-157 line so the
fixture never derives its shape from the code under test) and seeded
through the same schema. "Start" is exercised by constructing the store
over the home's ``reminders/<agent>/`` layout — the construction is what
must migrate; no network, no real waiting, no ``~/.sr2`` live state.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from spctr.reminders import ReminderStore

UTC = timezone.utc

NOW = datetime(2026, 10, 15, 22, 0, 0, tzinfo=UTC)

# The current spctr reminder table, pinned verbatim (the spc-139 columns
# plus spc-157's retry column) so the fixture is independent of the code
# under test: a schema drift in store.py cannot silently reshape it.
_DDL = """
CREATE TABLE IF NOT EXISTS reminders (
  id TEXT PRIMARY KEY,
  agent TEXT NOT NULL,
  platform TEXT NOT NULL,
  requester_id TEXT NOT NULL,
  requester_mention TEXT NOT NULL,
  origin_channel_id TEXT NOT NULL,
  dest_channel_id TEXT NOT NULL,
  dest_channel_name TEXT NOT NULL,
  dest_topic TEXT NOT NULL,
  text TEXT NOT NULL,
  due_at TEXT NOT NULL,
  created_at TEXT NOT NULL,
  delivered_at TEXT NULL,
  status TEXT NOT NULL CHECK (status IN ('pending', 'sending', 'delivered', 'failed', 'cancelled')),
  attempts INTEGER NOT NULL DEFAULT 0,
  last_error TEXT NULL,
  next_attempt_at TEXT NULL
);
"""

_COLUMNS = (
    "id",
    "agent",
    "platform",
    "requester_id",
    "requester_mention",
    "origin_channel_id",
    "dest_channel_id",
    "dest_channel_name",
    "dest_topic",
    "text",
    "due_at",
    "created_at",
    "delivered_at",
    "status",
    "attempts",
    "last_error",
    "next_attempt_at",
)


def _seed_row(
    conn: sqlite3.Connection,
    reminder_id: str,
    text: str,
    due_at: datetime,
    status: str = "pending",
) -> None:
    conn.execute(
        f"INSERT INTO reminders ({', '.join(_COLUMNS)}) VALUES "
        f"({', '.join('?' * len(_COLUMNS))})",
        (
            reminder_id,
            "miranda",
            "zulip",
            "8",
            "@8",
            "42",
            "42",
            "spctr",
            "reminders",
            text,
            due_at.astimezone(UTC).isoformat(),
            (due_at - timedelta(minutes=10)).astimezone(UTC).isoformat(),
            None,
            status,
            0,
            None,
            None,
        ),
    )


def _sqlite_store_with_rows(
    tmp_path: Path,
    db_name: str = "reminders.sqlite",
) -> Path:
    """A pre-migration sqlite reminder store with one pending row.

    ``<tmp>/state/miranda/<db_name>`` — the home layout the pre-spc-1138
    config resolved to — with ``r1`` (pending, due after NOW) and ``r2``
    (pending, already due) inside it.
    """
    state_dir = tmp_path / "state" / "miranda"
    state_dir.mkdir(parents=True, exist_ok=True)
    db = state_dir / db_name
    conn = sqlite3.connect(str(db))
    conn.executescript(_DDL)
    _seed_row(conn, "r1", "first note", NOW + timedelta(minutes=60))
    _seed_row(conn, "r2", "second note", NOW - timedelta(minutes=5))
    conn.commit()
    conn.close()
    return db


class TestAC203MigrateOnce:
    def test_first_start_migrates_rows_to_files_and_renames_the_sqlite_file(
        self, tmp_path: Path
    ):
        """AC20-3 (first start): every row lands in a
        ``reminders/<agent>/<id>.md`` file with the FR 39 frontmatter
        shape and its text as body; the sqlite file is renamed in place
        (not deleted, not touched) and the original name is gone."""
        db = _sqlite_store_with_rows(tmp_path)
        db_bytes_before = db.read_bytes()

        # First start: the store is constructed over the home's
        # reminders/<agent>/ directory.
        store = ReminderStore(tmp_path / "reminders" / "miranda")

        # Both rows are present as files, parseable through the store's
        # own public read, with their stored values.
        for rid, text, due in (
            ("r1", "first note", NOW + timedelta(minutes=60)),
            ("r2", "second note", NOW - timedelta(minutes=5)),
        ):
            path = tmp_path / "reminders" / "miranda" / f"{rid}.md"
            assert path.is_file(), f"missing migrated file for {rid}"
            content = path.read_text(encoding="utf-8")
            assert content.startswith("---\n"), f"{rid}.md lacks frontmatter"
            assert text in content, f"{rid}.md body lacks the stored text"
            row = store.get(rid)
            assert row is not None, f"store cannot read back {rid}"
            assert row.text == text
            assert row.status == "pending"
            assert row.due_at == due

        # The sqlite file is renamed, not deleted: the original name is
        # gone and exactly one file in the same directory holds the exact
        # original bytes under a name derived from the original.
        assert not db.exists(), "the original sqlite name must be gone"
        siblings = [p for p in db.parent.iterdir() if p.is_file()]
        assert len(siblings) == 1, (
            f"the renamed sqlite file must be the only file left beside "
            f"it: {siblings}"
        )
        renamed = siblings[0]
        assert renamed.name != db.name
        assert renamed.name.startswith(db.name), (
            f"the rename must keep the original name: {renamed.name}"
        )
        assert renamed.read_bytes() == db_bytes_before, (
            "the renamed file must be the untouched original store"
        )

    def test_second_start_migrates_nothing(self, tmp_path: Path):
        """AC20-3 (second start): with no sqlite file left, a fresh
        process's store migrates nothing — the directory keeps exactly
        the files the first start wrote, and the renamed file is
        untouched."""
        db = _sqlite_store_with_rows(tmp_path)
        ReminderStore(tmp_path / "reminders" / "miranda")  # first start
        renamed = next(p for p in db.parent.iterdir() if p.is_file())
        renamed_bytes_before = renamed.read_bytes()
        files_after_first = sorted(
            (p.name, p.read_text(encoding="utf-8"))
            for p in (tmp_path / "reminders" / "miranda").iterdir()
            if p.is_file()
        )

        # Second start: a new store over the same directory (nothing
        # held in-process survives a process restart).
        store2 = ReminderStore(tmp_path / "reminders" / "miranda")

        files_after_second = sorted(
            (p.name, p.read_text(encoding="utf-8"))
            for p in (tmp_path / "reminders" / "miranda").iterdir()
            if p.is_file()
        )
        assert files_after_second == files_after_first, (
            "a second start must migrate nothing"
        )
        # The rows are still readable and the renamed file is untouched.
        assert store2.get("r1") is not None
        assert store2.get("r2") is not None
        assert renamed.read_bytes() == renamed_bytes_before

    def test_rows_remain_deliverable_after_migration(self, tmp_path: Path):
        """AC20-3 (consequence of "rows migrated to files"): a migrated
        row is due through the store's public API at its stored due time,
        so the engine (AC20-2) can fire it from the file."""
        db = _sqlite_store_with_rows(tmp_path)
        store = ReminderStore(tmp_path / "reminders" / "miranda")
        due = store.due(now=NOW)
        assert [r.id for r in due] == ["r2"], (
            "the already-due migrated row is due now; the other is not"
        )
        assert store.due(now=NOW + timedelta(minutes=61))
        assert [r.id for r in store.due(now=NOW + timedelta(minutes=61))] == [
            "r2",
            "r1",
        ]

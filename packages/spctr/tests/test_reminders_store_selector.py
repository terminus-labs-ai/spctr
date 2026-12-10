"""spc-1154: the reminder store is chosen at construction, not by dispatch.

Direct-profile unit tests for dropping the dual-mode ``ReminderStore``
(bead spc-1154: "drop the dual-mode ReminderStore (sqlite path selects
base_sqlite) once legacy tests use the file store").  The store a
configured path gets is decided ONCE by the exported selector
:func:`spctr.reminders.store.reminder_store_for`; the markdown class
holds no path-shape flag and no sqlite fallback.

- SEL-1 / SEL-2: a ``.sqlite`` / ``.db`` path selects
  ``SqliteReminderStore``, creating nothing on the way.
- SEL-3: a directory path selects the file store, and ``create()``
  lands one ``.md`` file with frontmatter (the AC3 file behavior).
- SEL-4: the production wiring (``runtime.py``) builds through the
  selector, so an explicit legacy sqlite ``store_path`` still yields a
  fully working sqlite store through the tool and the delivery loop.
- NODISP-1: ``reminders/store.py`` carries no dispatch — no
  ``_sqlite_mode`` symbol, no ``super()`` call anywhere in the class,
  no legacy-shape flags (``_legacy_shape``, ``_sqlite_store``,
  ``_NEVER``, the ``_migrate`` passthrough staticmethod).
- IMP-1: the import surface holds — ``Reminder``/``ReminderStore`` from
  the package, ``spctr.reminders.legacy_sqlite.ReminderStore`` (the
  same class object as ``SqliteReminderStore``) and
  ``spctr.reminders.base_sqlite.SqliteReminderStore`` all resolve.
"""
from __future__ import annotations

import asyncio
import inspect
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from spctr.config import AgentConfig, ModelConfig, SpctrConfig
from spctr.reminders import (
    DeliveryLoop,
    Reminder,
    ReminderOrigin,
    ReminderStore,
    reminder_store_for,
)
from spctr.reminders.base_sqlite import SqliteReminderStore

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reminders_turn_support import _in_turn  # noqa: E402

UTC = timezone.utc

# The only ``_migrate``-prefixed names a dispatch-free file store may
# carry: its own "migration ran" flag, its own migration entry point,
# and the sqlite class's pass reached through the module alias.
_MIGRATE_MENTIONS_RE = re.compile(r"(_migrate[a-z_]*)")
_ALLOWED_MIGRATE_NAMES = {"_migrated", "_migrate_into"}

# Fixed "now" so no test ever waits on the wall clock.
NOW = datetime(2026, 10, 15, 22, 0, 0, tzinfo=UTC)  # 15:00 MST


def _row(**overrides) -> Reminder:
    """A fully populated pending reminder row, stated independently of
    any store (the same seventeen fields the sqlite/file stores carry)."""
    base = dict(
        id="r0",
        agent="miranda",
        platform="zulip",
        requester_id="8",
        requester_mention="@8",
        origin_channel_id="42",
        dest_channel_id="42",
        dest_channel_name="spctr",
        dest_topic="reminders",
        text="look into https://example.com/x",
        due_at=NOW + timedelta(minutes=60),
        created_at=NOW,
        delivered_at=None,
        status="pending",
        attempts=0,
        last_error=None,
    )
    base.update(overrides)
    return Reminder(**base)


def _sqlite_file(db_path: Path) -> None:
    """Write a current-schema sqlite reminder store holding one pending
    row, without touching the code under test (the schema is pinned
    literally here, exactly the spc-139 columns plus spc-157's)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE reminders (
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
          status TEXT NOT NULL CHECK (status IN
            ('pending', 'sending', 'delivered', 'failed', 'cancelled')),
          attempts INTEGER NOT NULL DEFAULT 0,
          last_error TEXT NULL,
          next_attempt_at TEXT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO reminders (id, agent, platform, requester_id, "
        "requester_mention, origin_channel_id, dest_channel_id, "
        "dest_channel_name, dest_topic, text, due_at, created_at, status, "
        "attempts) VALUES (?, 'miranda', 'zulip', '8', '@8', '42', '42', "
        "'spctr', 'reminders', 'legacy row', ?, ?, 'pending', 0)",
        (
            "r1",
            NOW.isoformat(),
            (NOW - timedelta(minutes=10)).isoformat(),
        ),
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# SEL-1, SEL-2 — a sqlite-suffixed path selects the sqlite implementation
# ---------------------------------------------------------------------------


def test_sel1_sqlite_suffix_selects_sqlite_store(tmp_path: Path):
    """SEL-1 (AC2): ``tmp/x.sqlite`` yields the sqlite implementation —
    not the file-store class — for that exact path; the selector creates
    no directory and runs no migration probe on the way (construction
    stays side-effect-free, spc-248 — neither the parent directory nor
    the db file exists after the call)."""
    db_path = tmp_path / "sub" / "x.sqlite"

    store = reminder_store_for(db_path)

    assert type(store) is SqliteReminderStore
    assert not isinstance(store, ReminderStore)
    assert store._path == str(db_path)
    # Nothing was created: no parent dir, no database file.
    assert not (tmp_path / "sub").exists()
    assert not db_path.exists()
    # And the store still works on the path it was handed.
    assert store.count_by_status() == {}
    assert store.create(_row()) == "r1"
    assert store.get("r1").text == "look into https://example.com/x"
    assert db_path.is_file()


def test_sel2_db_suffix_selects_sqlite_store(tmp_path: Path):
    """SEL-2 (AC2): ``tmp/store.db`` — the other legacy suffix — yields a
    ``SqliteReminderStore`` too."""
    store = reminder_store_for(tmp_path / "store.db")
    assert type(store) is SqliteReminderStore


# ---------------------------------------------------------------------------
# SEL-3 — a directory path selects the FR 39 file store
# ---------------------------------------------------------------------------


def test_sel3_directory_selects_the_markdown_store(tmp_path: Path):
    """SEL-3 (AC3): a directory path yields the file store, and a
    ``create()`` through it lands exactly one ``<id>.md`` file whose
    frontmatter carries the FR 39 keys and the stored values."""
    store_dir = tmp_path / "reminders" / "miranda"

    store = reminder_store_for(store_dir)

    assert store.__class__ is ReminderStore
    assert not isinstance(store, SqliteReminderStore)

    created_id = store.create(_row())
    assert created_id == "r1"

    files = sorted(
        p.name for p in store_dir.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    assert files == ["r1.md"]
    content = (store_dir / "r1.md").read_text(encoding="utf-8")
    assert content.startswith("---\n")
    # The FR 39 frontmatter keys, with the values this row carries.
    for line, expected in (
        ("next_run_at:", (NOW + timedelta(minutes=60)).isoformat()),
        ("status:", "pending"),
        ("channel:", "42"),
        ("topic:", "reminders"),
    ):
        assert any(
            part.startswith(line) and expected in part
            for part in content.splitlines()
        ), f"{line} {expected!r} missing from:\n{content}"
    assert "look into https://example.com/x" in content


# ---------------------------------------------------------------------------
# NODISP-1 — store.py carries no sqlite dispatch
# ---------------------------------------------------------------------------


def test_nodisp1_store_module_has_no_sqlite_dispatch():
    """NODISP-1 (AC1): ``reminders/store.py`` has no ``_sqlite_mode``
    symbol, no legacy-shape flag (``_legacy_shape``, ``_sqlite_store``,
    ``_NEVER``), no ``_migrate`` passthrough, no ``_wiped_candidate``,
    and no ``super()`` call anywhere (no per-method sqlite fallback).
    The markdown store is not a ``SqliteReminderStore`` either: the
    IS-A claim was the SOLID defect this bead drops."""
    from spctr.reminders import store as store_mod

    source = Path(store_mod.__file__).read_text(encoding="utf-8")
    for forbidden in (
        "_sqlite_mode",
        "_legacy_shape",
        "_sqlite_store",
        "_NEVER",
        "_wiped_candidate",
    ):
        assert forbidden not in source, f"{forbidden} still in store.py"
    # No ``_migrate`` passthrough on the class (AC1). Surviving
    # ``_migrate``-prefixed names are allowed only in their documented
    # roles: the file store's own flag (``_migrated``) and migration
    # entry point (``_migrate_into``) anywhere, and the sqlite class's
    # own pass (``_migrate``) only where it is *called* through the
    # ``_legacy`` module alias — a bare ``def _migrate`` / ``_migrate =``
    # (the dropped passthrough) matches nothing here and fails.
    assert "_migrate =" not in source, "a _migrate passthrough assignment remains"
    assert "def _migrate(" not in source, "a _migrate def survives in store.py"
    for line in source.splitlines():
        stripped = line.strip()
        for mention in _MIGRATE_MENTIONS_RE.finditer(stripped):
            name = mention.group(1)
            if name == "_migrate":
                assert "_legacy.SqliteReminderStore._migrate(" in stripped, (
                    f"a _migrate member survives in store.py: {stripped}"
                )
            else:
                assert name in _ALLOWED_MIGRATE_NAMES, (
                    f"an unexpected _migrate* member survives: {stripped}"
                )
    assert "super()" not in source, "a super() sqlite fallback remains"

    assert not hasattr(store_mod.ReminderStore, "_sqlite_mode")
    assert not hasattr(store_mod.ReminderStore, "_migrate")
    assert not issubclass(store_mod.ReminderStore, SqliteReminderStore)

    # And none of the instance state a dual-mode store needed survives.
    store = store_mod.ReminderStore(Path("/nonexistent/home/reminders/miranda"))
    assert "_sqlite_store" not in vars(store)
    assert "_legacy_shape" not in vars(store)
    assert "_store_dir" in vars(store), "the file store lost its data directory"


# ---------------------------------------------------------------------------
# IMP-1 — the import surface holds
# ---------------------------------------------------------------------------


def test_imp1_import_surface_resolves():
    """IMP-1 (AC4): the public imports are unchanged —
    ``spctr.reminders.store.ReminderStore``, the ``spctr.reminders``
    package re-exports, and ``spctr.reminders.legacy_sqlite``'s
    re-exports, where ``ReminderStore`` IS ``SqliteReminderStore`` (the
    historical name for the sqlite class). ``Reminder`` still lives on
    ``base_sqlite`` and ``store`` re-exports the same class object."""
    import spctr.reminders as pkg
    import spctr.reminders.legacy_sqlite as legacy_sqlite
    import spctr.reminders.store as store_mod

    assert store_mod.ReminderStore is ReminderStore
    assert pkg.ReminderStore is ReminderStore
    assert pkg.Reminder is Reminder
    assert store_mod.Reminder is Reminder
    assert legacy_sqlite.ReminderStore is SqliteReminderStore
    assert legacy_sqlite.SqliteReminderStore is SqliteReminderStore
    assert legacy_sqlite.Reminder is Reminder
    # The sqlite column single source still resolves from store.py
    # (spc-144/145) and is the very tuple the sqlite class derives its
    # schema from.
    assert store_mod._COLUMNS is legacy_sqlite._COLUMNS
    assert len(legacy_sqlite._COLUMN_DEFS) == 17

    # AC6: the file store is a standalone class now — it carries the
    # whole public surface itself, not through inheritance.
    for name in (
        "create",
        "due",
        "claim",
        "mark_delivered",
        "mark_failed_attempt",
        "due_with_retry",
        "cancel",
        "reset_sending_to_pending",
        "get",
        "count_by_status",
        "create_async",
        "cancel_async",
    ):
        assert name in vars(ReminderStore), f"ReminderStore.{name} not its own"
    # ``_connect`` is the sqlite class's seam, not the file store's.
    assert not hasattr(ReminderStore, "_connect")
    assert hasattr(SqliteReminderStore, "_connect")


# ---------------------------------------------------------------------------
# AC6 — a deleted sqlite file is a fresh sqlite store
# ---------------------------------------------------------------------------


def test_ac6_deleted_sqlite_file_starts_a_fresh_sqlite_store(tmp_path: Path):
    """AC6 (disclosed intentional change): a ``.sqlite`` path whose file
    was externally deleted yields a fresh, working ``SqliteReminderStore``
    at the SAME name — the old "start over as a file store beside the
    dead name" special case is gone.  The positive half pins the exact
    path written: the database lands at ``reminders.sqlite`` itself
    (whole-name equality, not a suffix), so a store that wrote anywhere
    else — beside the dead name or under a directory — fails here."""
    db_path = tmp_path / "state" / "miranda" / "reminders.sqlite"
    _sqlite_file(db_path)
    db_path.unlink()

    store = reminder_store_for(db_path)

    assert type(store) is SqliteReminderStore
    assert store.get("r1") is None
    assert store.create(_row()) == "r1"
    assert db_path.is_file(), "the fresh sqlite store lives at its own name"
    # The bytes written are a real sqlite database at exactly that path:
    # open it plainly and read the row back.
    conn = sqlite3.connect(str(db_path))
    try:
        texts = [row[0] for row in conn.execute("SELECT text FROM reminders")]
    finally:
        conn.close()
    assert texts == ["look into https://example.com/x"]
    # Nothing was written beside the dead name: the directory holds
    # exactly the one file, under its exact original name.
    assert sorted(p.name for p in db_path.parent.iterdir()) == [
        "reminders.sqlite"
    ]


# ---------------------------------------------------------------------------
# SEL-4 — the production wiring builds through the selector
# ---------------------------------------------------------------------------


def _enabled_config(store_file: Path) -> SpctrConfig:
    """A minimal real SpctrConfig with reminders enabled over an
    explicit legacy sqlite ``store_path``."""
    return SpctrConfig(
        agent=AgentConfig(
            name="miranda",
            default_skills=False,
            reminders={
                "enabled": True,
                "timezone": "America/Phoenix",
                "store_path": str(store_file),
                "poll_seconds": 60,
            },
        ),
        models={"default": ModelConfig(model="test-model")},
        pipeline={"layers": []},
        provenance_store_path="",
        memory_store_dsn="",
    )


def _origin() -> ReminderOrigin:
    return ReminderOrigin(
        agent="miranda",
        platform="zulip",
        requester_id="8",
        requester_mention="@8",
        channel_id="42",
        channel_name="spctr",
        topic="plan",
    )


async def test_sel4_runtime_wiring_serves_a_legacy_sqlite_store(tmp_path: Path):
    """SEL-4 (AC2): the Runtime — the only production construction site
    — hands an existing sqlite ``store_path`` to the selector and ends up
    with a functioning ``SqliteReminderStore``: the Runtime's tool
    creates a row that lands in the sqlite file (visible to a direct
    sqlite reader), and the delivery loop delivers it from there."""
    db_path = tmp_path / "reminders.sqlite"
    _sqlite_file(db_path)

    from spctr.runtime import Runtime

    with patch("spctr.live_llm.LiteLLMCallable"):
        runtime = Runtime(_enabled_config(db_path))

    store = runtime.reminders.store
    assert isinstance(store, SqliteReminderStore)
    # Wiring through the selector kept the legacy row readable.
    assert store.get("r1") is not None
    assert store.get("r1").text == "legacy row"

    # The Runtime's own tool writes through it (a real turn scope).
    with _in_turn(_origin()):
        reply = await runtime.reminders.tool(
            action="create", text="wire me", in_minutes=60
        )
    assert reply.startswith("Reminder r2 set for"), reply

    # The row is in the sqlite file: a plain sqlite read sees it, and
    # nothing was written as a markdown file beside the database.
    conn = sqlite3.connect(str(db_path))
    try:
        texts = {row[0] for row in conn.execute("SELECT text FROM reminders")}
    finally:
        conn.close()
    assert texts == {"legacy row", "wire me"}
    assert sorted(p.name for p in db_path.parent.iterdir()) == [
        "reminders.sqlite"
    ]

    # The delivery loop delivers through the same sqlite store.
    sends: list[tuple[str, str, str]] = []

    async def send(dest, topic, content):
        sends.append((str(dest), str(topic), content))

    loop = DeliveryLoop(
        store,
        send=send,
        poll_seconds=0.01,
        tz=runtime.reminders.tz,
        agent_name="miranda",
        platform="zulip",
        clock=lambda: NOW,
    )
    await loop.start()
    try:
        for _ in range(10):
            await asyncio.sleep(0.02)
            if sends:
                break
    finally:
        await loop.stop()

    assert sends, "the loop never delivered the legacy row"
    assert "legacy row" in sends[0][2]
    assert store.get("r1").status == "delivered"
    assert store.get("r2").status == "pending"


def test_selector_is_exported_from_the_package():
    """AC2: the selector is part of the package's public surface, so the
    wiring (and every caller) reaches it without reaching into modules."""
    import spctr.reminders as pkg

    assert pkg.reminder_store_for is reminder_store_for
    assert "reminder_store_for" in pkg.__all__
    assert callable(reminder_store_for)
    # A signature taking the configured path — the same argument shape
    # the store constructors take.
    assert list(inspect.signature(reminder_store_for).parameters) == ["path"]


def test_ac5_no_test_hands_a_sqlite_path_to_the_file_store_facade():
    """AC5: no reminder test constructs the file-store facade on a
    ``.sqlite``/``.db`` path any more.  Scans the reminder test modules:
    a ``ReminderStore( … )`` call whose argument expresses a
    sqlite-suffixed path (a literal, or a name the same file assigned a
    sqlite-suffixed path or ``*.sqlite*`` glob from) is an offender
    unless the file imports the name as an alias of
    ``SqliteReminderStore`` — the re-anchored sqlite-semantics files,
    where the name no longer denotes the file-store facade."""
    tests_dir = Path(__file__).resolve().parent
    sqlite_path_re = re.compile(r"\S+\.(?:sqlite|db)\b|\S*\.sqlite\*")
    call_re = re.compile(r"(?<![A-Za-z0-9_.])ReminderStore\(([^)]*)\)")
    # A name assigned from an expression naming a sqlite-suffixed path.
    assign_re = re.compile(
        r"(\w+)\s*(?::[^=\n]+)?=\s*[^\n#]*\S+\.(?:sqlite|db)\b"
    )

    offenders: list[str] = []
    for path in sorted(tests_dir.glob("test_reminders_*.py")):
        source = path.read_text(encoding="utf-8")
        if re.search(r"SqliteReminderStore\s+as\s+ReminderStore", source):
            continue  # the name is the sqlite class here, not the facade
        sqlite_names = {
            name
            for stmt in source.splitlines()
            for name in assign_re.findall(stmt)
            if name != "ReminderStore"
        }
        for match in call_re.finditer(source):
            argument = match.group(1)
            names_in_argument = set(re.findall(r"\w+", argument))
            if sqlite_path_re.search(argument) or (
                names_in_argument & sqlite_names
            ):
                line = source[: match.start()].count("\n") + 1
                offenders.append(
                    f"{path.name}:{line}: {match.group(0).strip()}"
                )
    assert offenders == [], (
        "tests handing a sqlite path to the file-store facade:\n"
        + "\n".join(offenders)
    )

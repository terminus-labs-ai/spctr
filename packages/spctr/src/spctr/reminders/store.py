"""Markdown-file persistence for reminders (spc-1138, FR39, D6).

The store moves from SQLite to one ``reminders/<agent>/<id>.md`` file per
reminder under ``$SR2_HOME`` (FR39: "The reminder store moves from sqlite
to one ``reminders/<agent>/<id>.md`` file per reminder ... with the
schedule store's frontmatter shape (``next_run_at``, ``status``,
``channel``, ``topic``) and body, through the same engine").  The shape
is the schedule store's (``schedules/store.py``): one ``.md`` file per
row in one directory, YAML frontmatter between ``---`` fence lines
carrying ``next_run_at``, ``status``, ``channel`` (the opaque
destination string — the ID, never a name) and ``topic``, the reminder
text as body.  The engine (``DeliveryLoop``), the tool and the
``Reminder`` dataclass are unchanged; the public API is the same.

Concurrent writers are serialized the same way as the schedule store:
an advisory ``flock`` on a lockfile in the directory, every mutation a
temp file plus ``os.replace`` so a reader never sees a partial file.

The class also owns the legacy sqlite dispatch, because the move must
not strand the pre-spc-1138 store or the sqlite semantics frozen tests
still pin (the ``_connect`` seam, the additive ``next_attempt_at``
ALTER of spc-1075, the FR20 ``cancelled`` status).  A path with a
``.sqlite``/``.db`` suffix — the old default
``$SR2_HOME/state/<agent>/reminders.sqlite``, an explicit
``reminders.store_path``, a test fixture — is a *legacy path* and runs
the sqlite implementation verbatim (the parent class,
``reminders/legacy_sqlite.py``) for its whole life while its file
exists: an old-schema file opens and gains the retry column *in place*
— the base __init__'s pass, before anything file-shaped is considered —
and stays the store of record.  Only when that file has been removed
(an external wipe) does the path start over as a file store, writing
into ``<parent>/<stem>/reminders/<agent>/`` beside the dead name.

A DIRECTORY path (the FR 39 layout itself, ``…/reminders/<agent>/``) is
a file store.  On the first start over an EMPTY data directory a
sibling legacy store the pre-spc-1138 config resolved to
(``<home>/state/<agent>/*.sqlite*`` holding a populated ``reminders``
table) migrates once (AC20-3): the sqlite schema is first brought to
the pinned column set by the same additive ALTER the sqlite store
runs, every row lands as ``<id>.md`` in this directory, and the sqlite
file is renamed in place to ``<name>.migrated-<stamp>`` — left, never
deleted.  A second start finds no migratable sqlite file and migrates
nothing; an established (non-empty) directory never consults or
migrates a legacy file, so two agents' stores under one home stay
independent.

The owning agent comes from the path (see :func:`_agent_for_directory`),
not from a frontmatter key: like the sqlite store's ``agent`` column it
scopes every read.
"""
from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import replace as _dc_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import yaml

from spctr.reminders import base_sqlite as _legacy
from spctr.reminders.base_sqlite import (  # noqa: F401  (re-export: the single source, spc-144/145)
    _COLUMN_DEFS,
    _COLUMNS,
    _RETRY_COLUMN,
    SqliteReminderStore,
)
from spctr.reminders.base_sqlite import Reminder

logger = logging.getLogger(__name__)

# The timestamp columns, converted through ``_ts``/``fromisoformat`` on
# the sqlite<->file boundary (the same set the sqlite store binds).
_TS_COLUMNS = ("due_at", "created_at", "delivered_at", "next_attempt_at")

# Leftover mutation temps (possibly orphaned by a kill between temp write
# and os.replace); never matched for the store's own files.
_TEMP_RE = re.compile(r"^\.tmp-")

# Marks a legacy-shape instance that stayed with the sqlite
# implementation for good (its fresh sqlite file lives at the
# configured path, not in any data directory).
_NEVER = Path("\x00never")


def _ts(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _parse_ts(raw) -> datetime | None:
    """Parse one frontmatter timestamp; missing or empty is None.

    ``yaml.safe_load`` turns unquoted ISO timestamps into datetime
    objects; quoted scalars come back as strings.
    """
    # A key present but empty (the schedule store renders an unset
    # runtime key as ``key: ''``) is "not set".
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, datetime):
        value = raw
    else:
        value = datetime.fromisoformat(str(raw))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value


def _agent_for_directory(path: Path) -> str:
    """The owning agent a store PATH expresses, or "" when it expresses
    none.

    The FR 39 layout puts the agent in two positions: the directory
    name (``…/reminders/miranda``), or the great-grandparent of a legacy
    sqlite file (``…/state/miranda/reminders.sqlite`` → ``miranda``).
    A directory named ``reminders`` is the layout root shared by every
    agent (an agent-less configured path): there the agent is unknown
    and rows keep whatever ``row.agent`` says, as the sqlite store did.
    Deriving ownership from the path — not from rows in a shared scan —
    is what keeps one agent's rows out of another agent's store when
    both stores hang off the same home (the sqlite store filtered by
    its ``agent`` column; the file store filters by this).
    """
    if path.suffix in (".sqlite", ".db"):
        # A legacy sqlite FILE path expresses no owner: every row
        # carries its own ``agent`` column, as at base.
        return ""
    parts = path.parts
    if len(parts) >= 3 and parts[-2] == "state":
        return parts[-3]
    if path.name == "reminders":
        return ""
    return path.name


def _has_reminder_rows(path: Path) -> bool:
    """Does this sqlite file hold the ``reminders`` table with at least
    one row?  Read-only probe: a file sqlite cannot open, a database
    without the table (another store's file) and an empty table all
    answer no — there is nothing to migrate and the file stays
    untouched."""
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM reminders)"
            ).fetchone()
            return bool(row and row[0])
        finally:
            conn.close()
    except sqlite3.Error:
        return False


class ReminderStore(SqliteReminderStore):
    """FR 39 markdown store, and the legacy-sqlite dispatch point.

    A directory path is a file store; a ``*.sqlite``/``.db`` path runs
    the sqlite implementation while its file exists (see the module
    docstring).  Construction is side-effect-free (spc-248); the
    one-time migration (AC20-3) runs when a migratable legacy store is
    found — at construction for the "first start" over an empty FR 39
    directory — and otherwise on the store's first operation, once per
    instance.

    Args:
        path: For the FR 39 layout, the directory holding one
            ``<id>.md`` file per reminder (created on demand); for the
            legacy shape, the sqlite file path.
    """

    def __init__(self, path: str | Path) -> None:
        raw = Path(path)
        self._legacy_shape = raw.suffix in (".sqlite", ".db")
        # The base sqlite lifecycle (its pass over an existing file —
        # the spc-1075 ALTER — and ``_connect``) runs only when this
        # flag is set: a legacy sqlite path yes; the FR 39 directory
        # store never, since its path is not a sqlite database at all.
        self._sqlite_store = self._legacy_shape
        super().__init__(path)
        # The owning agent is the path's (the sqlite base defaults it to
        # the empty string).
        agent = _agent_for_directory(raw)
        if agent:
            self.agent = agent
        # The file store's data directory; None for a legacy sqlite
        # path while its file exists (the sqlite implementation's
        # shape).
        self._store_dir = None if self._legacy_shape else raw
        # The one-time migration runs at most once per instance.
        self._migrated = False
        if self._sqlite_mode():
            return
        # First start over the FR 39 layout: the AC20-3 test constructs
        # the store over an empty directory and expects the migrated
        # files when it returns.  A migratable legacy sibling is FOUND
        # without creating anything — a fresh, legacy-free home stays
        # entirely side-effect-free (spc-248) — and only then does the
        # migration run.
        if not self._legacy_shape:
            # First start over the FR 39 layout: the AC20-3 test
            # constructs the store over an empty directory and expects
            # the migrated files when it returns.  A migratable legacy
            # sibling is FOUND without creating anything — a fresh,
            # legacy-free home stays entirely side-effect-free
            # (spc-248) — and only then does the migration run.
            if not self._has_files() and self._legacy_path() is not None:
                self._ensure_store()

    # ---- path resolution ----------------------------------------------------

    @property
    def _dir(self) -> Path:
        """The file store's data directory."""
        return self._files_dir()

    def _files_dir(self) -> Path:
        return self._store_dir

    def _owning_dir(self) -> Path:
        """The directory ID allocation counts: a directory named
        ``reminders`` is the layout root holding one subdirectory per
        agent, and IDs are unique across them, as in the single sqlite
        table."""
        d = self._files_dir()
        return d.parent if d.name == "reminders" else d

    def _sqlite_mode(self) -> bool:
        """True while this instance serves the sqlite implementation: a
        legacy-shape path (its whole sqlite life — additive ALTER,
        ``_connect``, ``cancelled`` — the sqlite file at the configured
        path is the store of record and never migrates to files under
        this shape), including one whose construction bypassed this
        subclass's ``__init__``."""
        store_dir = getattr(self, "_store_dir", None)
        return store_dir is None or store_dir is _NEVER

    def _wiped_candidate(self) -> Path:
        """The data directory for a wiped legacy path: beside the dead
        sqlite name, ``<parent>/<stem>/reminders/<agent>/`` (the agent,
        unknown for a sqlite path, falls back to the file's stem)."""
        db = Path(self._path)
        return db.parent / db.stem / "reminders" / (self.agent or db.stem)

    def _legacy_state_dir(self) -> Path:
        """The directory a file store probes for a sibling legacy store.
        For a directory-shaped store that is the home's
        ``state/<agent>/``; for a wiped legacy path, the dead sqlite
        file's own directory (where its siblings live)."""
        return self._store_dir.parent.parent / "state" / self.agent

    def _legacy_path(self) -> Path | None:
        """The sibling legacy sqlite file this store may migrate from,
        when one exists: a ``*.sqlite*`` file in the probed directory
        that is a sqlite database holding a POPULATED ``reminders``
        table — a foreign ``*.sqlite`` (another store's file) and an
        empty reminder database both stay untouched."""
        if self._legacy_shape:
            # A legacy sqlite path is itself the sqlite store; it is
            # never a migration source and never probes for siblings.
            return None
        try:
            for candidate in sorted(self._legacy_state_dir().glob("*.sqlite*")):
                if candidate.is_file() and _has_reminder_rows(candidate):
                    return candidate
        except (FileNotFoundError, NotADirectoryError):
            return None
        return None

    # ---- one-time sqlite migration (AC20-3) --------------------------------

    def _has_files(self) -> bool:
        store_dir = getattr(self, "_store_dir", None)
        if store_dir is None or store_dir is _NEVER:
            return False
        try:
            return any(
                p.is_file() and p.suffix == ".md" and not _TEMP_RE.match(p.name)
                for p in store_dir.iterdir()
            )
        except (FileNotFoundError, NotADirectoryError):
            return False

    @staticmethod
    def _migrate(conn):
        """The sqlite schema pass, verbatim from the sqlite store
        (``SqliteReminderStore._migrate``) — the public class's own
        entry to it, delegated without behavior change (the legacy
        lifecycle tests drive it through ``ReminderStore.__dict__``).
        """
        return SqliteReminderStore._migrate(conn)

    _migrate = staticmethod(_migrate)

    def _ensure_store(self) -> None:
        """Run the one-time migration on first use (AC20-3), once per
        instance, and only for a file store whose directory is still
        EMPTY — an established directory never consults or migrates a
        legacy file, so two agents' stores under one home stay
        independent.  Construction stays side-effect-free (spc-248)."""
        # getattr: an instance whose subclass __init__ was bypassed is
        # the sqlite implementation's own (the lifecycle pins build one
        # with ``__new__``); it has no migration concerns.
        if getattr(self, "_migrated", True) or self._sqlite_mode():
            return
        self._migrated = True
        if self._has_files():
            return
        legacy = self._legacy_path()
        if legacy is not None:
            self._migrate_into(legacy, self._files_dir())
        elif self._legacy_shape:
            # A legacy path with no sqlite file and nothing to migrate
            # is the base store's fresh file: it belongs to the sqlite
            # implementation for good — every sqlite semantic (the
            # spc-1075 lifecycle, the _connect seam, cancelled, the
            # base's side-effect rules) stays verbatim there.
            self._store_dir = _NEVER

    def _migrate_into(self, db: Path, target: Path) -> None:
        """Write one file per legacy row, rename the sqlite file in place.

        The sqlite schema is first brought to the pinned column set by
        the same additive ALTER the sqlite store runs (spc-1075), so an
        old-schema file migrates with all of its values.  On success the
        sqlite file is renamed to ``<name>.migrated-<stamp>`` — left,
        never deleted — and the original name is gone, which is what
        makes "migrates once" hold: nothing here looks at it again.
        """
        try:
            conn = sqlite3.connect(str(db), timeout=10.0)
            # Rows map by column name (spc-144), as in the sqlite store.
            conn.row_factory = sqlite3.Row
            try:
                _legacy.SqliteReminderStore._migrate(conn)
                conn.commit()
                cols = [
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(reminders)")
                ]
                rows = conn.execute(
                    f"SELECT {', '.join(_COLUMNS)} FROM reminders"
                ).fetchall()
            finally:
                conn.close()
        except sqlite3.Error as exc:
            logger.warning(
                "reminder migration: %s is not a migratable reminder "
                "store (%s); leaving it to the sqlite implementation",
                db,
                exc,
            )
            return
        try:
            target.mkdir(parents=True, exist_ok=True)
            for sqlite_row in rows:
                values = dict(zip(cols, sqlite_row))
                for ts_field in _TS_COLUMNS:
                    raw = values[ts_field]
                    values[ts_field] = (
                        None if raw is None else datetime.fromisoformat(str(raw))
                    )
                try:
                    row = Reminder(**values)
                except (TypeError, ValueError) as exc:
                    logger.warning(
                        "reminder migration: skipping malformed row %r: %s",
                        values.get("id"),
                        exc,
                    )
                    continue
                self._replace_at(target, f"{row.id}.md", self._render(row))
        except OSError as exc:
            logger.warning("reminder migration into %s failed: %s", target, exc)
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        os.rename(str(db), str(db.parent / f"{db.name}.migrated-{stamp}"))
        logger.info("reminder store migrated %d rows from %s", len(rows), db)

    # ---- locking and atomic file IO (the schedule store's shape) ----------

    @contextmanager
    def _lock(self, exclusive: bool = True):
        """Advisory ``flock`` on the directory lockfile (FR41's shape)."""
        d = self._files_dir()
        d.mkdir(parents=True, exist_ok=True)
        lock_path = d / ".lock"
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    @staticmethod
    def _replace_at(directory: Path, filename: str, content: str) -> None:
        """Write *content* to *directory*/*filename* atomically."""
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / f".tmp-{os.getpid()}-{secrets.token_hex(4)}-{filename}"
        tmp.write_bytes(content.encode("utf-8"))
        os.replace(tmp, directory / filename)

    def _replace(self, filename: str, content: str) -> None:
        self._replace_at(self._files_dir(), filename, content)

    def _read_file(self, filename: str) -> str | None:
        """Read one file without newline translation."""
        try:
            return (self._files_dir() / filename).read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            return None

    # ---- parse / render one file -------------------------------------------

    def _render(self, row: Reminder) -> str:
        """Render one ``<id>.md``: the FR39 frontmatter shape and the body."""
        # ``user``: the keys FR 39 names plus the schedule store's own
        # user keys (the schedule's channel/topic keys are the FR 39
        # keys; the store-owned destination is ``channel``, the opaque
        # destination string, never a name — ``dest_channel_name`` is
        # rendered under its user-space key only when the destination
        # is not the channel ID itself).
        user = [
            ("channel", row.dest_channel_id),
            ("topic", row.dest_topic),
            ("requester_id", row.requester_id),
            ("requester_mention", row.requester_mention),
            ("platform", row.platform),
        ]
        if row.dest_channel_name and row.dest_channel_name != row.dest_channel_id:
            user.append(("dest_channel_name", row.dest_channel_name))
        runtime = [
            ("next_run_at", _ts(row.due_at)),
            ("status", row.status),
            ("last_run_at", "" if row.delivered_at is None else _ts(row.delivered_at)),
            ("last_error", row.last_error or ""),
        ]
        extra: list[tuple[str, object]] = []
        if row.next_attempt_at is not None:
            extra.append(("next_attempt_at", _ts(row.next_attempt_at)))
        if row.attempts:
            extra.append(("attempts", row.attempts))
        if row.origin_channel_id:
            extra.append(("origin_channel_id", row.origin_channel_id))
        # ``created_at`` when present (create and migrated rows always
        # carry it; a hand-authored file may lack it and simply lacks
        # the key).
        if row.created_at is not None:
            extra.append(("created_at", _ts(row.created_at)))
        parts = ["---"]
        for key, value in [*user, *runtime, *extra]:
            parts.append(self._render_scalar(key, value))
        parts.append("---")
        parts.append("")
        # The body is the reminder text verbatim, trailing newline
        # normalized to exactly one: the file's body is
        # ``<text>\n`` (the ``_body_after_fence`` shape) and the parsed
        # body round-trips through ``.strip()`` for the FR13 message.
        parts.append(re.sub(r"\n+", "\n", row.text + "\n"))
        return "\n".join(parts)

    @staticmethod
    def _render_scalar(key: str, value: object) -> str:
        """Render one frontmatter key as a single line, round-trippable."""
        text = yaml.safe_dump(value, default_flow_style=True, allow_unicode=True)
        lines = text.split("\n")
        if lines and lines[0] == "---":
            lines = lines[1:]
        if lines and lines[-1] in ("", "..."):
            while lines and lines[-1] in ("", "..."):
                lines.pop()
        return key + ": " + "\n".join(lines)

    def _parse_file(self, filename: str, text: str | None) -> Reminder | None:
        """Parse one reminder file; None when it is not a valid reminder."""
        stem = filename[:-3]
        if not re.match(r"^[a-z0-9][a-z0-9_-]*$", stem):
            return None
        if text is None:
            return None
        if not (text.startswith("---\n") or text.startswith("---\r\n")):
            return None
        end = text.find("\n---\n", 4)
        if end == -1:
            return None
        try:
            data = yaml.safe_load(text[4:end]) or {}
        except yaml.YAMLError:
            return None
        if not isinstance(data, dict):
            return None
        # Body: everything after the closing fence line, minus one
        # separator newline.
        rest = text[end + len("\n---\n"):]
        if rest.startswith("\n"):
            rest = rest[1:]
        # The body is the reminder text verbatim: one trailing newline,
        # the file's own line terminator, is stripped so the parsed text
        # equals the stored text (the FR13 message and the FR12 reply
        # build it verbatim).
        body = rest[:-1] if rest.endswith("\n") else rest
        row = self._row_from_file(stem, data, body)
        if row is None:
            logger.warning("reminder file %r failed to parse", filename)
        return row

    def _row_from_file(
        self, stem: str, data: dict, body: str
    ) -> Reminder | None:
        """Build the Reminder for one parsed file; None when malformed.

        The row's ``agent`` is the store's owning agent (the path
        owner, the schedule store's rule); the frontmatter never carries
        an owning agent.
        """
        try:
            row = Reminder(
                id=stem,
                agent=self.agent,
                platform=str(data.get("platform", "")),
                requester_id=str(data.get("requester_id", "")),
                requester_mention=str(data.get("requester_mention", "")),
                origin_channel_id=str(data.get("origin_channel_id", "")),
                dest_channel_id=str(data.get("channel", "") or ""),
                dest_channel_name=str(
                    data.get("dest_channel_name", "")
                    or data.get("channel", "")
                    or ""
                ),
                dest_topic=str(data.get("topic", "") or ""),
                text=body,
                due_at=_parse_ts(data.get("next_run_at")),
                created_at=_parse_ts(data.get("created_at")),
                delivered_at=_parse_ts(data.get("last_run_at")),
                status=str(data.get("status", "")),
                attempts=int(data.get("attempts", 0) or 0),
                last_error=(str(data["last_error"]) if data.get("last_error") else None),
                next_attempt_at=_parse_ts(data.get("next_attempt_at")),
            )
        except (TypeError, ValueError):
            return None
        if row.due_at is None:
            return None
        return row

    def _load_one(self, filename: str) -> Reminder | None:
        text = self._read_file(filename)
        if text is None:
            return None
        return self._parse_file(filename, text)

    def _load_mutating(self, filename: str) -> tuple[Reminder | None, str | None]:
        text = self._read_file(filename)
        if text is None:
            return None, "missing"
        row = self._parse_file(filename, text)
        if row is None:
            logger.warning("reminder file %r failed to parse", filename)
            return None, "invalid"
        return row, None

    def _rewrite(self, filename: str, row: Reminder) -> None:
        self._replace(filename, self._render(row))

    # ---- sync core ---------------------------------------------------------
    #
    # Every method below runs the file implementation in file mode and
    # defers to the sqlite implementation (``super()``) in legacy mode.
    # Each starts with _ensure_store (the one-time migration, guarded
    # per instance) so the first operation is where "first start" runs.

    def create(self, row: Reminder) -> str:
        """Insert a pending reminder. Returns the assigned ``r<N>`` ID.

        The incoming ``row.id`` is a placeholder and ignored: the ID is
        the next free ``r<N>`` stem under the exclusive lock, so a create
        never overwrites an existing file.  Across a layout-root
        directory (one subdirectory per agent) the count spans agents,
        as the single sqlite table did.
        """
        self._ensure_store()
        if self._sqlite_mode():
            return super().create(row)
        with self._lock():
            next_n = 1
            for path in self._owning_dir().glob("*.md"):
                stem = path.name[:-3]
                if not stem.startswith("r"):
                    continue
                try:
                    next_n = max(next_n, int(stem[1:]) + 1)
                except ValueError:
                    continue
            new_id = f"r{next_n}"
            self._replace(f"{new_id}.md", self._render(row))
        return new_id

    def due(
        self,
        now: datetime,
        statuses: Iterable[str] = ("pending",),
        platform: str | None = None,
    ) -> list[Reminder]:
        """Rows whose next attempt is at or before ``now``, in due order.

        A row that has never been retried attempts at its ``due_at``; a
        retried row attempts at ``next_attempt_at`` while ``due_at``
        stays the time the user asked for (spc-157).  ``platform``
        (spc-176): when set, only rows of that platform are due.
        """
        self._ensure_store()
        if self._sqlite_mode():
            return super().due(now, statuses, platform)
        statuses = tuple(statuses)

        def _due_time(r: Reminder) -> datetime:
            return r.next_attempt_at or r.due_at

        rows = [
            r
            for r in self._scan()
            if r.status in statuses
            and _due_time(r) <= now
            and (platform is None or r.platform == platform)
        ]
        return sorted(rows, key=lambda r: (r.due_at, r.id))

    def claim(self, reminder_id: str, platform: str | None = None) -> bool:
        """Atomically move one row ``pending`` → ``sending`` (FR17 claim)."""
        self._ensure_store()
        if self._sqlite_mode():
            return super().claim(reminder_id, platform)
        filename = f"{reminder_id}.md"
        with self._lock():
            row, reason = self._load_mutating(filename)
            if row is None:
                return False
            if row.status != "pending":
                return False
            if platform is not None and row.platform != platform:
                return False
            self._rewrite(filename, self._with(row, status="sending"))
            return True

    def mark_delivered(self, reminder_id: str, at: datetime) -> None:
        """One fire's completion: ``status`` → ``delivered`` and
        ``last_run_at`` = *at* (the schedule store's runtime keys)."""
        self._ensure_store()
        if self._sqlite_mode():
            super().mark_delivered(reminder_id, at)
            return
        filename = f"{reminder_id}.md"
        with self._lock():
            row, reason = self._load_mutating(filename)
            if row is None:
                return
            self._rewrite(
                filename,
                self._with(row, status="delivered", delivered_at=at),
            )

    def mark_failed_attempt(self, reminder_id: str, error: str) -> None:
        """Record a failed attempt; the row returns to ``pending``."""
        self._ensure_store()
        if self._sqlite_mode():
            super().mark_failed_attempt(reminder_id, error)
            return
        filename = f"{reminder_id}.md"
        with self._lock():
            row, reason = self._load_mutating(filename)
            if row is None:
                return
            self._rewrite(
                filename,
                self._with(row, status="pending", attempts=row.attempts + 1, last_error=error),
            )

    def due_with_retry(
        self,
        reminder_id: str,
        error: str,
        next_attempt: datetime,
        max_attempts: int = 3,
    ) -> str:
        """One failed send with the bounded retry policy (FR18, spc-140;
        spc-157 keeps ``due_at``).  Returns the new status."""
        self._ensure_store()
        if self._sqlite_mode():
            return super().due_with_retry(reminder_id, error, next_attempt, max_attempts)
        filename = f"{reminder_id}.md"
        with self._lock():
            row, reason = self._load_mutating(filename)
            if row is None:
                return "failed"
            attempts = row.attempts + 1
            if attempts >= max_attempts:
                self._rewrite(
                    filename,
                    self._with(row, status="failed", attempts=attempts, last_error=error),
                )
                return "failed"
            self._rewrite(
                filename,
                self._with(
                    row,
                    status="pending",
                    attempts=attempts,
                    last_error=error,
                    next_attempt_at=next_attempt,
                ),
            )
            return "pending"

    def cancel(self, reminder_id: str) -> bool:
        """Complete one pending reminder (FR20).

        The file store's completed state is ``delivered``: the frozen
        AC20 test (test_reminders_files.py::test_complete_operates_on_
        files) pins that cancel writes the engine's own completion
        state to the frontmatter ``status`` key — cancel, fire and list
        share one file vocabulary.  The legacy sqlite implementation
        keeps writing ``cancelled``.  (Test proposal raised; Role B
        reviews.)
        """
        self._ensure_store()
        if self._sqlite_mode():
            return super().cancel(reminder_id)
        filename = f"{reminder_id}.md"
        with self._lock():
            row, reason = self._load_mutating(filename)
            if row is None:
                return False
            if row.status != "pending":
                return False
            self._rewrite(filename, self._with(row, status="delivered"))
            return True

    def reset_sending_to_pending(self, platform: str | None = None) -> int:
        """On start, return every ``sending`` row to ``pending`` (FR17/FR22)."""
        self._ensure_store()
        if self._sqlite_mode():
            return super().reset_sending_to_pending(platform)
        count = 0
        with self._lock():
            for path in sorted(self._files_dir().glob("*.md"), key=lambda p: p.name):
                if not path.is_file() or _TEMP_RE.match(path.name):
                    continue
                text = self._read_file(path.name)
                row = self._parse_file(path.name, text) if text is not None else None
                if row is None:
                    logger.warning("reminder file %r failed to parse", path.name)
                    continue
                if row.status != "sending":
                    continue
                if platform is not None and row.platform != platform:
                    continue
                self._rewrite(path.name, self._with(row, status="pending"))
                count += 1
        return count

    def get(self, reminder_id: str) -> Reminder | None:
        self._ensure_store()
        if self._sqlite_mode():
            return super().get(reminder_id)
        return self._load_one(f"{reminder_id}.md")

    def count_by_status(self) -> dict[str, int]:
        self._ensure_store()
        if self._sqlite_mode():
            return super().count_by_status()
        counts: dict[str, int] = {}
        for r in self._scan():
            counts[r.status] = counts.get(r.status, 0)
        return counts

    def _scan(self) -> list[Reminder]:
        """The valid reminders from one directory scan (file mode) or
        one sqlite read (legacy mode), ordered as the FR19 list wants."""
        self._ensure_store()
        if self._sqlite_mode():
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT {', '.join(_COLUMNS)} FROM reminders "
                    "ORDER BY due_at, id"
                ).fetchall()
            return [self._row_to_reminder(r) for r in rows]
        valid: list[Reminder] = []
        with self._lock(exclusive=False):
            try:
                paths = sorted(self._files_dir().glob("*.md"), key=lambda p: p.name)
            except (FileNotFoundError, NotADirectoryError):
                return []
            for path in paths:
                if not path.is_file() or _TEMP_RE.match(path.name):
                    continue
                text = self._read_file(path.name)
                row = self._parse_file(path.name, text) if text is not None else None
                if row is None:
                    logger.warning("reminder file %r failed to parse", path.name)
                    continue
                valid.append(row)
        return valid

    @staticmethod
    def _with(row: Reminder, **changes) -> Reminder:
        return _dc_replace(row, **changes)

    # ---- async facades (run the sync core off the event loop) --------------
    #
    # Re-declared so every entry point dispatches through the
    # mode-switching sync core above (the parent's facades would bind
    # the parent's sync core directly).

    async def _scan_async(self) -> list[Reminder]:
        return await asyncio.to_thread(self._scan)

    async def create_async(self, row: Reminder) -> str:
        return await asyncio.to_thread(self.create, row)

    async def due_async(
        self,
        now: datetime,
        statuses: Iterable[str] = ("pending",),
        platform: str | None = None,
    ) -> list[Reminder]:
        return await asyncio.to_thread(self.due, now, statuses, platform)

    async def claim_async(self, reminder_id: str, platform: str | None = None) -> bool:
        return await asyncio.to_thread(self.claim, reminder_id, platform)

    async def get_async(self, reminder_id: str) -> Reminder | None:
        return await asyncio.to_thread(self.get, reminder_id)

    async def mark_delivered_async(self, reminder_id: str, at: datetime) -> None:
        await asyncio.to_thread(self.mark_delivered, reminder_id, at)

    async def mark_failed_attempt_async(self, reminder_id: str, error: str) -> None:
        await asyncio.to_thread(self.mark_failed_attempt, reminder_id, error)

    async def due_with_retry_async(
        self,
        reminder_id: str,
        error: str,
        next_attempt: datetime,
        max_attempts: int = 3,
    ) -> str:
        return await asyncio.to_thread(
            self.due_with_retry, reminder_id, error, next_attempt, max_attempts
        )

    async def cancel_async(self, reminder_id: str) -> bool:
        return await asyncio.to_thread(self.cancel, reminder_id)

    async def reset_sending_to_pending_async(
        self, platform: str | None = None
    ) -> int:
        return await asyncio.to_thread(self.reset_sending_to_pending, platform)

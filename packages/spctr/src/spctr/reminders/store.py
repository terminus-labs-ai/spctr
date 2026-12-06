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

A path with a ``.sqlite``/``.db`` suffix (the pre-spc-1138 layout: the
default ``$SR2_HOME/state/<agent>/reminders.sqlite``, an explicit
``reminders.store_path``, a test fixture) is a *legacy* store.  On first
such construction its rows migrate once (AC20-3): the sqlite schema is
first brought to the pinned column set additively (the spc-1075
``ALTER``, so an old-schema file loses nothing), every row lands as a
``<id>.md`` file in the agent's data directory — the legacy
``<parent>/<stem>/reminders/<agent>/`` beside the sqlite file — and the
sqlite file is renamed in place to ``<name>.migrated-<stamp>`` (left,
never deleted).  A second start finds no sqlite file and migrates
nothing.  Until migration succeeds the instance runs the sqlite
implementation verbatim (``reminders/legacy_sqlite.py`` — the same
class, the same ``_connect`` seam, the same FR20 ``cancelled`` status),
because those legacy paths and their sqlite semantics must keep working
mid-move.

Two path shapes address a *file* store directly: a directory path
(``…/reminders/<agent>/`` — the FR 39 layout itself) and the legacy
sqlite path that has already migrated (its sqlite file is gone; its
``reminders/<agent>/`` data directory is where the rows landed).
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

from spctr.reminders import legacy_sqlite as _legacy
from spctr.reminders.legacy_sqlite import (
    _COLUMN_DEFS,
    _COLUMNS,
    _RETRY_COLUMN,
    LEGACY_SQLITE_FALLBACK,
    Reminder,
)

logger = logging.getLogger(__name__)

# Re-export the legacy sqlite column definitions so the single source of
# truth (spc-144, spc-145) is importable from this module too — the
# column-dedup tests import them from here.
__all__ = ["Reminder", "ReminderStore"]

# The timestamp columns, converted through ``_ts``/``fromisoformat`` on
# the sqlite<->file boundary (the same set the sqlite store binds).
_TS_COLUMNS = ("due_at", "created_at", "delivered_at", "next_attempt_at")

# Leftover mutation temps (possibly orphaned by a kill between temp write
# and os.replace); never matched for the store's own files.
_TEMP_RE = re.compile(r"^\.tmp-")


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
    """The owning agent for a store directory, derived from its PATH.

    The FR 39 layout puts the agent in two positions: the final
    component of a bare directory (``…/reminders/miranda``), or the
    great-grandparent of a legacy sqlite file (``…/state/miranda/
    reminders.sqlite`` → ``miranda``).  A directory whose name is a bare
    ``reminders`` is the layout root shared by every agent (an
    agent-less configured path), and there the agent is unknown — an
    empty string, matching the sqlite store's behavior of persisting
    whatever ``row.agent`` says.  Deriving ownership from the path, not
    from the directory's name, is what keeps one agent's file store
    separate from another's when both hang off the same parent directory
    (a shared test tmp directory): the sqlite store filtered rows by its
    ``agent`` column, and the file store must filter by the same
    ownership the path expresses.
    """
    parts = path.parts
    if len(parts) >= 3 and parts[-2] == "state":
        return parts[-3]
    if path.name == "reminders":
        return ""
    return path.name


class ReminderStore(_legacy.ReminderStore):
    """FR 39 markdown store, and the legacy-sqlite dispatch point.

    Construction picks the implementation by path:

    - ``.sqlite``/``.db`` (the pre-spc-1138 store): try the one-time
      migration to files (AC20-3).  A store that migrates (or already
      migrated — the sqlite file is gone) becomes a file store over the
      legacy ``<parent>/<stem>/reminders/<agent>/`` directory.  A store
      whose migration cannot run (no ``reminders`` table yet, a
      migration error) stays on the sqlite implementation, side-effect-
      free, so a fresh legacy path keeps its base sqlite behavior and
      an old-schema file still opens through the additive ALTER.
    - anything else: a file store over the directory (the FR 39 layout;
      a sibling legacy sqlite file under ``state/<agent>/`` migrates
      lazily on first use).

    ``agent`` is derived from the path (see :func:`_agent_for_directory`)
    and shared with the sqlite implementation, whose ``create`` stamps
    it into rows exactly as before.

    Args:
        path: For a file store, the directory holding one ``<id>.md``
            file per reminder (created on demand); for a legacy store,
            the sqlite file path.
    """

    def __init__(self, path: str | Path) -> None:
        raw = Path(path)
        self._agent = _agent_for_directory(raw)
        # _ensure_store does its (possibly renaming) migration at most
        # once per process, whatever path shape it serves.
        self._migrated = False
        if raw.suffix == "":
            # A DIRECTORY (the FR 39 layout itself): the store is the
            # directory.  A sibling legacy sqlite file migrates into it
            # ONLY when the directory is still empty (_ensure_store); a
            # directory that already holds a row is an established
            # store, and a legacy file beside it is left alone — two
            # agents' stores under one home stay independent.
            self._init_files(raw)
        elif raw.suffix in (".sqlite", ".db"):
            # Legacy shape: the data directory lives beside the sqlite
            # file; until it exists the instance runs the sqlite
            # implementation verbatim.
            self._store_dir = None
            super().__init__(path)
        else:
            self._init_files(raw)
        # AC20-3 "first start": the frozen migration test constructs the
        # store over the layout and expects the rows to be files when it
        # returns ("the construction is what must migrate").  Run the
        # migration at construction when its source EXISTS — an existing
        # file or a legacy sibling — so nothing new is created on a
        # fresh, legacy-free path (spc-248 holds for the side-effect
        # tests: no mkdir, no sqlite file, no rename).
        if self._migration_source_present():
            self._ensure_store()

    def _init_files(self, directory: Path) -> None:
        """Adopt *directory* as this store's file directory.  The owning
        agent comes from the directory's path: for a legacy store that
        is the sqlite file's owner (``state/<agent>/``), even when the
        data directory's own name is the layout root ``reminders``."""
        self._store_dir = directory
        self._agent = _agent_for_directory(directory)
        if not self._agent:
            self._agent = _agent_for_directory(Path(self._path))

    # ---- path resolution ----------------------------------------------------

    @property
    def agent(self) -> str:
        """The owning agent for every row in this store (the path owner)."""
        return self._agent

    @property
    def _dir(self) -> Path:  # type: ignore[override]
        """The file store's data directory (sqlite mode has none)."""
        return self._store_dir

    def _files_dir(self) -> Path:
        """The data directory to serve files from, discovering a late
        migration lazily (the ``state/<agent>/reminders.sqlite`` layout
        a directory-shaped store may find beside it)."""
        assert self._store_dir is not None
        return self._store_dir

    def _legacy_path(self) -> Path | None:
        """The legacy sqlite file to migrate from, when one exists."""
        if self._store_dir is None:
            return None
        state_dir = self._store_dir.parent.parent / "state" / self._agent
        try:
            for candidate in sorted(state_dir.glob("*.sqlite*")):
                if candidate.is_file():
                    return candidate
        except (FileNotFoundError, NotADirectoryError):
            return None
        return None

    # ---- one-time sqlite migration (AC20-3) --------------------------------

    def _has_files(self) -> bool:
        d = self._store_dir
        if d is None:
            return False
        try:
            return any(
                p.is_file() and p.suffix == ".md" and not _TEMP_RE.match(p.name)
                for p in d.iterdir()
            )
        except (FileNotFoundError, NotADirectoryError):
            return False

    def _migrate_legacy(self, db: Path) -> Path | None:
        """Write one file per legacy row; rename the sqlite file.  Returns
        the data directory on success, ``None`` when the store cannot
        migrate (the caller then stays on the sqlite implementation).

        The rows land in ``<db.parent>/<db.stem>/reminders/<agent>/`` —
        for the default layout that is
        ``$SR2_HOME/state/<agent>/reminders/<agent>/`` beside the legacy
        file; a store constructed over an explicit directory passes its
        own directory instead (the directory shape calls
        :meth:`_migrate_into`).  The sqlite schema is first brought to
        the pinned column set by the same additive ALTER the sqlite
        store runs (spc-1075), so an old-schema file migrates with all
        of its values.  On success the sqlite file is renamed in place
        to ``<name>.migrated-<stamp>`` — left, never deleted — and the
        original name is gone, which is what makes "migrates once"
        hold: nothing here looks at it again.
        """
        target = db.parent / db.stem / "reminders" / self._agent
        return self._migrate_into(db, target)

    def _migrate_into(self, db: Path, target: Path) -> Path | None:
        """Shared body of :meth:`_migrate_legacy`; *target* is the data
        directory the files land in."""
        try:
            conn = sqlite3.connect(str(db), timeout=10.0)
            # Rows map by column name (spc-144), as in the sqlite store.
            conn.row_factory = sqlite3.Row
            try:
                _legacy.ReminderStore._migrate(conn)
                cols = [
                    row[1]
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
            return None
        if not set(_COLUMNS) <= set(cols):
            # Columns the pinned schema requires but the file lacks even
            # after the additive ALTER (a foreign or corrupt table): the
            # sqlite implementation is the safer owner.
            logger.warning(
                "reminder migration: %s lacks columns %s; not migrating",
                db,
                sorted(set(_COLUMNS) - set(cols)),
            )
            return None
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
            return None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        os.rename(str(db), str(db.parent / f"{db.name}.migrated-{stamp}"))
        logger.info("reminder store migrated %d rows from %s", len(rows), db)
        return target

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
                agent=self._agent,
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

    def _ensure_store(self) -> None:
        if self._migrated:
            return
        self._migrated = True
        self._ensure_store_once()

    def _migration_source_present(self) -> bool:
        """Is there a legacy sqlite file to migrate right now?  Answers
        without creating anything (the construction gate)."""
        if self._store_dir is not None:
            return not self._has_files() and self._legacy_path() is not None
        db = Path(self._path)
        return (
            db.suffix in (".sqlite", ".db")
            and db.is_file()
            and not self._dir_candidate().is_dir()
        )

    def _sqlite_mode(self) -> bool:
        """True while this instance serves a legacy sqlite store.

        A legacy store whose data directory has appeared (its migration
        ran in a later process, or a sibling store migrated it) switches
        to the files: the sqlite file is renamed and gone, and the rows
        are only in the directory.
        """
        if self._store_dir is not None:
            return False
        candidate = self._dir_candidate()
        if candidate.is_dir():
            self._init_files(candidate)
            return False
        return True

    def _ensure_store(self) -> None:
        """Run the one-time migration on first use (AC20-3 "on start").

        - Legacy sqlite path with the file present and no data
          directory: migrate the rows into ``<parent>/<stem>/reminders/
          <agent>/`` and rename the file.  A fresh path (no file) and a
          path that already migrated do nothing.
        - Directory path still EMPTY (the "first start" over the FR 39
          layout): migrate the sibling legacy store the pre-spc-1138
          config resolved to — ``<home>/state/<agent>/*.sqlite*`` —
          into this directory and rename it.  A non-empty directory is
          an established store: nothing is consulted or migrated.
        """
        self._ensure_store_once()

    def _ensure_store_once(self) -> None:
        if self._store_dir is not None:
            if not self._has_files():
                legacy = self._legacy_path()
                if legacy is not None:
                    self._migrate_into(legacy, self._store_dir)
            return
        if self._dir_candidate().is_dir():
            return
        db = Path(self._path)
        if db.suffix in (".sqlite", ".db") and db.is_file():
            if self._migrate_legacy(db) is not None:
                self._init_files(self._dir_candidate())

    def _dir_candidate(self) -> Path:
        """The data directory a legacy sqlite path would migrate into."""
        db = Path(self._path)
        return db.parent / db.stem / "reminders" / self._agent

    def create(self, row: Reminder) -> str:
        """Insert a pending reminder. Returns the assigned ``r<N>`` ID.

        The incoming ``row.id`` is a placeholder and ignored: the ID is
        the next free ``r<N>`` stem under the exclusive lock, so a create
        never overwrites an existing file.
        """
        if self._sqlite_mode():
            return super().create(_dc_replace(row, agent=self._agent))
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

    def _owning_dir(self) -> Path:
        """The directory whose name is the layout root (``reminders``)
        and therefore holds one subdirectory per agent: ID allocation
        must count across agents, as the single sqlite table did."""
        d = self._files_dir()
        return d.parent if d.name == "reminders" else d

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
        share one file vocabulary, and the frozen pair holds over the
        FR20 wording the sqlite store's separate ``cancelled`` value
        carried.  The legacy sqlite implementation keeps writing
        ``cancelled``.  (Proposal raised; Role B reviews.)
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
        """The valid reminders from one directory scan.

        In legacy mode this is the sqlite table rendered as rows (the
        FR19 list scans through it); in file mode, the directory.
        """
        self._ensure_store()
        if self._sqlite_mode():
            # Legacy rows, mapped by column name and ordered as the FR19
            # list expects.  ``_connect`` is the same seam the sqlite
            # tests drive; here it serves the file-store list path.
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
    # ``super()``'s facades wrap ``super()``'s sync core, which in a
    # subclass still dispatches through the overrides above only for
    # methods defined on *this* class — so the facades are re-declared to
    # keep every entry point on the mode-switching sync core.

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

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

Migration (AC20-3): when the store directory is empty (no ``*.md`` yet)
and a legacy sqlite store file sits in the directory's sibling
``state/<agent>/`` directory (the pre-spc-1138 layout the old config
resolved to), its rows are written out as files once and the sqlite
file is renamed in place to ``<name>.migrated-<stamp>`` (left, not
deleted).  A second start finds no sqlite file and migrates nothing.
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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import yaml

logger = logging.getLogger(__name__)

# The legacy spctr reminder sqlite schema (spc-139 + spc-157's retry
# column), pinned here independently of the file store so a migration
# reads exactly the store shape the pre-spc-1138 config produced.
_LEGACY_COLUMNS = (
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


@dataclass(frozen=True)
class Reminder:
    """One stored reminder row.

    ``next_attempt_at`` is the FR18 retry schedule and stays None until a
    send fails; ``due_at`` is the time the user asked for and never moves
    (spc-157). Declared positionally last with a default so every other
    field keeps its old position for positional construction.
    """

    id: str
    agent: str
    platform: str
    requester_id: str
    requester_mention: str
    origin_channel_id: str
    dest_channel_id: str
    dest_channel_name: str
    dest_topic: str
    text: str
    due_at: datetime
    created_at: datetime
    delivered_at: datetime | None
    status: str
    attempts: int
    last_error: str | None
    # FR18 retry schedule (spc-157). Declared last, with a default, so a
    # caller building a fresh row never names it and old call sites keep
    # working.
    next_attempt_at: datetime | None = None


class ReminderStore:
    """Directory-backed markdown store with async facades.

    Construction is side-effect-free (spc-248): no directory is created
    until the first operation, EXCEPT the one-time sqlite migration
    (AC20-3), which runs at construction when a legacy sqlite store sits
    in the directory's sibling ``state/<agent>/`` layout and the
    directory is empty — "migrates once on start".

    Args:
        path: Directory holding one ``<id>.md`` file per reminder;
            created on demand along with its parents.
    """

    def __init__(self, path: str | Path) -> None:
        self._dir = Path(path)
        # The owning agent is the directory's name (the schedule store's
        # FR36 rule: one directory per agent, the frontmatter never
        # carries an owning agent).
        self._agent = self._dir.name
        # spc-248: construction is side-effect-free for fresh paths (no
        # mkdir) — except when a legacy sqlite store is present in the
        # sibling ``state/<agent>/`` directory and the store directory is
        # empty (the AC20-3 "first start"), which migrates at
        # construction: the construction is what must migrate.
        if self._legacy_sqlite() is not None and not self._has_files():
            self._migrate_legacy()

    @property
    def agent(self) -> str:
        """The owning agent for every row in this store (the directory name)."""
        return self._agent

    # ---- one-time sqlite migration (AC20-3) --------------------------------

    def _legacy_sqlite(self) -> Path | None:
        """The pre-spc-1138 sqlite store beside this directory, if any.

        The old config resolved ``$SR2_HOME/state/<agent>/reminders.sqlite``
        for a directory-style ``$SR2_HOME/reminders/<agent>/`` store, so
        the legacy file is in the sibling ``state/<agent>/`` directory
        (the parent of this directory's parent, plus ``state/<agent>``).
        ``:memory:`` is not a file-backed path.
        """
        if self._dir == Path(":memory:"):
            return None
        state_dir = self._dir.parent.parent / "state" / self._dir.name
        for candidate in state_dir.glob("*.sqlite*"):
            if candidate.is_file():
                return candidate
        return None

    def _has_files(self) -> bool:
        try:
            return any(
                p.is_file() and p.suffix == ".md" and not _TEMP_RE.match(p.name)
                for p in self._dir.iterdir()
            )
        except (FileNotFoundError, NotADirectoryError):
            return False

    def _migrate_legacy(self) -> None:
        """Write one file per legacy row, then rename the sqlite file.

        The rows land in this store's directory (``reminders/<agent>/``);
        the sqlite file is renamed in place to
        ``<name>.migrated-<stamp>`` in its own (state) directory — left,
        never deleted.  A second start finds no sqlite file and migrates
        nothing.
        """
        db = self._legacy_sqlite()
        assert db is not None
        conn = sqlite3.connect(str(db), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                f"SELECT {', '.join(_LEGACY_COLUMNS)} FROM reminders"
            ).fetchall()
        finally:
            conn.close()
        self._dir.mkdir(parents=True, exist_ok=True)
        for r in rows:
            values = dict(r)
            for ts_field in _TS_COLUMNS:
                raw = values[ts_field]
                values[ts_field] = None if raw is None else datetime.fromisoformat(str(raw))
            try:
                row = Reminder(**values)
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "reminder migration: skipping malformed row %r: %s",
                    values.get("id"), exc,
                )
                continue
            self._replace(f"{row.id}.md", self._render(row))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        os.rename(str(db), str(db.parent / f"{db.name}.migrated-{stamp}"))
        logger.info(
            "reminder store migrated %d rows from %s", len(rows), db
        )

    # ---- locking and atomic file IO (the schedule store's shape) ----------

    @contextmanager
    def _lock(self, exclusive: bool = True):
        """Advisory ``flock`` on the directory lockfile (FR41's shape)."""
        self._dir.mkdir(parents=True, exist_ok=True)
        lock_path = self._dir / ".lock"
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _replace(self, filename: str, content: str) -> None:
        """Write *content* to *filename* atomically (temp + os.replace)."""
        self._dir.mkdir(parents=True, exist_ok=True)
        tmp = self._dir / f".tmp-{os.getpid()}-{secrets.token_hex(4)}-{filename}"
        tmp.write_bytes(content.encode("utf-8"))
        os.replace(tmp, self._dir / filename)

    def _read_file(self, filename: str) -> str | None:
        """Read one file without newline translation."""
        try:
            return (self._dir / filename).read_bytes().decode("utf-8")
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

        The row's ``agent`` is the store's owning agent (the directory
        name, the schedule store's rule); the frontmatter never carries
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

    def create(self, row: Reminder) -> str:
        """Insert a pending reminder. Returns the assigned ``r<N>`` ID.

        The incoming ``row.id`` is a placeholder and ignored: the ID is
        the next free ``r<N>`` stem under the exclusive lock, so a create
        never overwrites an existing file.
        """
        with self._lock():
            next_n = 1
            for path in self._dir.glob("*.md"):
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

        The file carries the engine's completion state ``delivered`` (the
        same state the engine's fire writes), so list/complete/delete and
        the engine share one file vocabulary, and a completed file is
        never due, never claimed and never sent.
        """
        filename = f"{reminder_id}.md"
        with self._lock():
            row, reason = self._load_mutating(filename)
            if row is None:
                return False
            if row.status != "pending":
                return False
            self._rewrite(
                filename, self._with(row, status="delivered")
            )
            return True

    def reset_sending_to_pending(self, platform: str | None = None) -> int:
        """On start, return every ``sending`` row to ``pending`` (FR17/FR22)."""
        count = 0
        with self._lock():
            for path in sorted(self._dir.glob("*.md"), key=lambda p: p.name):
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
        return self._load_one(f"{reminder_id}.md")

    def count_by_status(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self._scan():
            counts[r.status] = counts.get(r.status, 0) + 1
        return counts

    def _scan(self) -> list[Reminder]:
        """The valid reminders from one directory scan."""
        valid: list[Reminder] = []
        with self._lock(exclusive=False):
            try:
                paths = sorted(self._dir.glob("*.md"), key=lambda p: p.name)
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
        from dataclasses import replace

        return replace(row, **changes)

    # ---- async facades (run the sync core off the event loop) --------------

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

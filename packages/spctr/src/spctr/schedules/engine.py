"""Schedule engine (spc-185, FR28–FR30, FR35).

Polls the store every ``poll_seconds``, claims each due schedule
(platform-scoped per spc-176), runs its payload serially, advances
``next_run_at``, and posts failures to the destination channel.

On start, schedules whose ``next_run_at`` is in the past are handled
per FR30: ``run_late`` fires once then advances past now; ``skip``
advances without firing. A schedule stuck at the claim sentinel (crashed
mid-run) is treated as a missed occurrence.

Payloads run serially (one at a time per process). A payload failure
never stops the engine (FR29).

Each poll scans the store directory (spc-995, FR39–FR44): leftover temp
files are swept; invalid files are skipped, logged at ERROR once per
content hash, and posted once to the file's destination channel (or
``schedules.invalid_notice_channel_id``) so a bad file never fails
silently; a file first seen without ``next_run_at`` is scheduled for
its next occurrence (never retro-fires); a file first seen with a past
``next_run_at`` follows the FR30 ``on_miss`` policy; a cron edit
reschedules; ``enabled: false`` files are never due or advanced, and a
flip back to enabled advances silently to the next occurrence. The pause
leaves no trace in the file, so only a flip this process observed advances
silently: a file reading enabled with a past ``next_run_at`` after a
restart is an ordinary FR39 first-seen row and follows FR30 (spc-1093).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from spctr.schedules.agent import (
    AgentResult,
    resolve_dispatch_executable,
    run_agent_dispatch,
    split_message,
)
from spctr.schedules.command import CommandResult, run_command
from spctr.schedules.cron import CronSpec, parse_cron
from spctr.schedules.store import (
    CLAIM_SENTINEL,
    ChannelDestination,
    Destination,
    InvalidEntry,
    Schedule,
    ScheduleStore,
)

if TYPE_CHECKING:
    from spctr.config import ScheduleTextsConfig

logger = logging.getLogger(__name__)

LATE_THRESHOLD = timedelta(minutes=5)
_SENTINEL = datetime.fromisoformat(CLAIM_SENTINEL)


class ScheduleEngine:
    """Polls the schedule store and executes due payloads.

    Args:
        store: The agent's persistent schedule store.
        send: ``async (row, content) -> None``. *row* is a
            :class:`~spctr.schedules.store.Destination` (the firing
            :class:`Schedule`, or an :class:`InvalidEntry` /
            :class:`ChannelDestination` for an invalid-file notice); the
            callable posts to ``row.dest_channel_id`` and reads
            ``row.topic`` for platform-specific destination detail (a
            Zulip stream topic; empty for Discord rows). Must raise on
            failure.
        poll_seconds: Seconds between polls.
        tz: IANA zone for cron interpretation.
        agent_name: Agent name for log lines.
        command_timeout: Default timeout for command payloads.
        platform: The platform this engine serves (spc-176 scoping).
        clock: Callable returning the current UTC datetime.
        invalid_notice_channel_id: Fallback channel for an invalid-file
            notice whose file carries no destination (``schedules.
            invalid_notice_channel_id``); empty means log only.
        on_failure: Default failure-notice policy for schedules whose
            file carries no ``on_failure`` key — ``notify`` (default) or
            ``silent`` (FR 54).
        failure_notice_cooldown_seconds: Per-schedule cooldown for the
            failure notice (FR 55): a repeated failure carrying the same
            one-line error inside the cooldown is suppressed; 0 disables
            the cooldown. The ledger lives in engine memory only, never
            in the schedule file.
        texts: ``agent.schedules.texts``; the failure and invalid-file
            notice texts live there per the YAML-parameter mandate.
    """

    def __init__(
        self,
        store: ScheduleStore,
        send: Callable[[Destination, str], Awaitable[None]],
        *,
        poll_seconds: float,
        tz: ZoneInfo,
        agent_name: str,
        command_timeout: float = 600.0,
        agent_timeout: float = 600.0,
        platform: str | None = None,
        clock: Callable[[], datetime] | None = None,
        agent_runner: Callable | None = None,
        on_runs_changed: Callable[[int], None] | None = None,
        invalid_notice_channel_id: str = "",
        on_failure: str = "notify",
        failure_notice_cooldown_seconds: float = 3600.0,
        texts: ScheduleTextsConfig | None = None,
    ) -> None:
        self._schedule_store = store
        self._send = send
        self._invalid_notice_channel_id = invalid_notice_channel_id
        self._on_failure = on_failure
        self._failure_notice_cooldown_seconds = failure_notice_cooldown_seconds
        if texts is None:
            # Deferred: spctr.config imports the interfaces, which import
            # this module (same reason as schedule_tool._default_texts).
            from spctr.tools.schedule_tool import _default_texts

            texts = _default_texts()
        self._texts = texts
        self._poll_seconds = poll_seconds
        self._timezone = tz
        self._name = agent_name
        self._command_timeout = command_timeout
        self._agent_timeout = agent_timeout
        self._platform = platform
        self._now_fn = clock or (lambda: datetime.now(ZoneInfo("UTC")))
        self._agent_runner = agent_runner  # injectable for tests
        # spc-1136 (FR 35): payload runs in flight, reported to an observer
        # (the Zulip idle TTL counts a schedule run as a running turn).
        self._runs = 0
        self._on_runs_changed = on_runs_changed
        self._task: asyncio.Task | None = None
        # FR39/FR44: last seen (status, cron) per schedule id, this process.
        self._seen: dict[str, tuple[str, str]] = {}
        # FR40: (filename, content hash) pairs already logged at ERROR.
        self._invalid_logged: set[tuple[str, str]] = set()
        # FR 55: per-schedule failure-notice ledger, in engine memory
        # only (never the schedule file): id -> (last notified error
        # line, last notified-at datetime). A success does not clear it,
        # so a later failure with the same reason stays suppressed while
        # the cooldown runs.
        self._failure_notice_ledger: dict[str, tuple[str, datetime]] = {}

    def _now(self) -> datetime:
        return self._now_fn()

    @contextlib.contextmanager
    def _tracked_run(self):
        """Count one payload run for ``on_runs_changed`` (spc-1136)."""
        self._set_runs(self._runs + 1)
        try:
            yield
        finally:
            self._set_runs(self._runs - 1)

    def _set_runs(self, runs: int) -> None:
        self._runs = runs
        if self._on_runs_changed is not None:
            self._on_runs_changed(runs)

    def _next_after(self, cron: str, now: datetime) -> datetime:
        try:
            return parse_cron(cron).next_after(now, self._timezone)
        except Exception:
            return now + timedelta(hours=1)

    async def start(self) -> None:
        """Catch up missed runs, recover crashed runs, start the polling task."""
        dispatch_path, tried = resolve_dispatch_executable()
        if len(tried) == 1 and not Path(dispatch_path).is_file():
            logger.warning(
                "agent schedule dispatch executable is missing: agent=%s path=%s",
                self._name,
                dispatch_path,
            )
        await self._recover()
        await self._catch_up()
        self._task = asyncio.ensure_future(self._run())

    async def stop(self) -> None:
        """End the engine; unrun rows are left intact (FR35)."""
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _recover(self) -> None:
        """Handle schedules stuck at the claim sentinel (FR30)."""
        now = self._now()
        stuck = await self._schedule_store.recover_claimed_async(now, self._platform)
        for sched in stuck:
            try:
                spec = parse_cron(sched.cron)
                next_run = spec.next_after(now, self._timezone)
            except Exception:
                next_run = now + timedelta(hours=1)
            await self._schedule_store.advance_after_run_async(
                sched.id, next_run, now, "error", "recovered from crash"
            )
            logger.info(
                "schedule recovered: agent=%s id=%s", self._name, sched.id
            )

    async def _catch_up(self) -> None:
        """FR30: missed occurrences run once at start, then advance past now.

        An ordinary overdue active row (``next_run_at`` in the past, not
        the claim sentinel — those are the crash rows ``_recover`` handles)
        is caught up per its ``on_miss``:

        - ``skip``: advance past now without firing. ``last_status`` and
          ``last_error`` record the skip so the row is inspectable.
        - otherwise (``run_late``): claim the row (the platform-scoped
          claim, so a concurrent second process stays out and one start
          catches up a row at most once), then execute through the same
          ``_execute`` path the poll uses — the fired log line is marked
          late because the fire time is more than five minutes past the
          missed occurrence. ``_execute`` advances to the next cron
          occurrence strictly after now, so nothing replays or refires.
        """
        now = self._now()
        overdue = await self._schedule_store.due_async(now, self._platform)
        for sched in overdue:
            if sched.on_miss == "skip":
                await self._skip_missed(sched, now)
                continue
            if not await self._schedule_store.claim_async(
                sched.id, self._platform, now=now
            ):
                continue
            try:
                await self._execute(sched, now)
            except Exception as exc:
                # FR29: a payload failure never stops the engine.
                logger.exception(
                    "schedule catch-up error: agent=%s id=%s",
                    self._name, sched.id,
                )
                # FR 51/52: the payload raised before a result exists, so
                # no result handler posted anything — one failure notice
                # here, exactly once per occurrence, before the advance.
                error = f"{type(exc).__name__}: {exc}"[:200]
                await self._post_failure_notice(sched, error)
                try:
                    spec = parse_cron(sched.cron)
                    next_run = spec.next_after(now, self._timezone)
                except Exception:
                    next_run = now + timedelta(hours=1)
                await self._schedule_store.advance_after_run_async(
                    sched.id, next_run, now, "failed", "catch-up error"
                )

    async def _skip_missed(self, sched: Schedule, now: datetime) -> None:
        """FR30 ``on_miss: skip``: advance past now without firing."""
        await self._schedule_store.advance_after_run_async(
            sched.id, self._next_after(sched.cron, now), now, "skipped", None
        )
        logger.info(
            "schedule missed run skipped: agent=%s id=%s",
            self._name, sched.id,
        )

    async def _run(self) -> None:
        while True:
            await self._poll_once()
            await asyncio.sleep(self._poll_seconds)

    def _notice_dest(self, entry: InvalidEntry) -> Destination | None:
        """Where this engine posts the invalid-file notice, or None.

        A file naming this engine's platform posts to its own
        ``channel`` when it has one, else to the fallback; a file naming
        another platform is none of this engine's business; a file whose
        destination hint is empty posts to the fallback (platform-less
        engines in tests follow the platform-named path). An empty
        ``invalid_notice_channel_id`` means log only.
        """
        if entry.platform:
            if self._platform is not None and entry.platform != self._platform:
                return None
            if entry.dest_channel_id:
                return entry
        if not self._invalid_notice_channel_id:
            return None
        return ChannelDestination(dest_channel_id=self._invalid_notice_channel_id)

    async def _report_invalid(self, invalid: list[InvalidEntry]) -> None:
        """FR40: one ERROR line and one channel notice per invalid file
        per content hash; a failed post never stops the poll."""
        for entry in invalid:
            key = (entry.filename, entry.content_hash)
            if key in self._invalid_logged:
                continue
            self._invalid_logged.add(key)
            logger.error(
                "schedule file invalid: agent=%s file=%s reason=%s",
                self._name, entry.filename, entry.reason,
            )
            dest = self._notice_dest(entry)
            if dest is None:
                continue
            try:
                await self._send(
                    dest,
                    self._texts.invalid_file_notice.format(
                        filename=entry.filename, reason=entry.reason
                    ),
                )
            except Exception:
                logger.exception(
                    "schedule invalid notice post failed: agent=%s file=%s",
                    self._name, entry.filename,
                )

    async def _reschedule(self, sched: Schedule, now: datetime, what: str) -> bool:
        """Silently set ``next_run_at`` to the next occurrence after *now*."""
        next_run = self._next_after(sched.cron, now)
        done = await self._schedule_store.reschedule_async(
            sched.id, sched.next_run_at, next_run
        )
        if done:
            logger.info(
                "schedule %s: agent=%s id=%s next_run_at=%s",
                what, self._name, sched.id, next_run.isoformat(),
            )
        return done

    async def _observe(self, sched: Schedule, now: datetime) -> bool:
        """Per-file bookkeeping for one scanned row; True when it is due.

        FR44: a paused file is never due, caught up or advanced; seeing it
        flip back to enabled advances it silently in this process (a flip
        across a restart leaves no trace to read and lands in the FR39
        branch below, spc-1093).  FR39: a file with no
        ``next_run_at`` is scheduled, never retro-fired; a cron edit
        reschedules; a file first seen with a past ``next_run_at`` follows
        its FR30 ``on_miss``.
        """
        prev = self._seen.get(sched.id)
        self._seen[sched.id] = (sched.status, sched.cron)
        if sched.status != "active" or sched.next_run_at == _SENTINEL:
            return False
        if sched.next_run_at is None:
            what = "scheduled"
        elif prev is not None and prev[0] != "active":
            what = "resumed"
        elif prev is not None and prev[1] != sched.cron:
            what = "rescheduled"
        else:
            if sched.next_run_at > now:
                return False
            if prev is None and sched.on_miss == "skip":
                await self._skip_missed(sched, now)
                return False
            return True
        if not await self._reschedule(sched, now, what):
            # The file changed under us: retry from the old view next poll.
            if prev is None:
                self._seen.pop(sched.id, None)
            else:
                self._seen[sched.id] = prev
        return False

    async def _scan(self, now: datetime) -> list[Schedule]:
        """One poll's directory scan (FR39–FR41); returns the due rows."""
        try:
            await asyncio.to_thread(
                self._schedule_store.sweep_temp_files, now, self._poll_seconds
            )
        except OSError:
            logger.exception("schedule temp sweep error: agent=%s", self._name)
        rows, invalid = await asyncio.to_thread(self._schedule_store.scan)
        await self._report_invalid(invalid)
        present = {row.id for row in rows}
        for gone in set(self._seen) - present:
            del self._seen[gone]
        due: list[Schedule] = []
        for sched in rows:
            if self._platform is not None and sched.platform != self._platform:
                continue
            if await self._observe(sched, now):
                due.append(sched)
        return sorted(due, key=lambda r: (r.next_run_at, r.id))

    async def _poll_once(self) -> None:
        now = self._now()
        due = await self._scan(now)
        for sched in due:
            if not await self._schedule_store.claim_async(
                sched.id, self._platform, now=now
            ):
                continue
            try:
                await self._execute(sched, now)
            except Exception as exc:
                # FR29: a payload failure never stops the engine.
                logger.exception(
                    "schedule execution error: agent=%s id=%s",
                    self._name, sched.id,
                )
                error = f"{type(exc).__name__}: {exc}"[:200]
                # FR 51/52: the payload raised before a result exists, so
                # no result handler posted anything — one failure notice
                # here, exactly once per occurrence.
                await self._post_failure_notice(sched, error)
                # Still advance so it doesn't fire in a loop
                try:
                    spec = parse_cron(sched.cron)
                    next_run = spec.next_after(now, self._timezone)
                except Exception:
                    next_run = now + timedelta(hours=1)
                await self._schedule_store.advance_after_run_async(
                    sched.id, next_run, now, "failed", error
                )

    async def _execute(self, sched: Schedule, fire_time: datetime) -> None:
        """Run one schedule's payload and advance."""
        with self._tracked_run():
            await self._execute_untracked(sched, fire_time)

    async def _execute_untracked(self, sched: Schedule, fire_time: datetime) -> None:
        try:
            spec = parse_cron(sched.cron)
            next_run = spec.next_after(fire_time, self._timezone)
        except Exception:
            next_run = fire_time + timedelta(hours=1)

        late = fire_time - sched.next_run_at > LATE_THRESHOLD
        payload = json.loads(sched.payload)

        result = None
        if sched.payload_type == "command":
            result = await self._run_command_payload(payload, sched)
            await self._handle_command_result(sched, result)
        elif sched.payload_type == "agent":
            result = await self._run_agent_payload(payload, sched)
            await self._handle_agent_result(sched, result)
        else:
            # FR 51: an unknown payload type raises before a result
            # exists; the escape notice comes from _poll_once's outer
            # except path, which still records and advances.
            raise ValueError(f"unknown payload type {sched.payload_type!r}")

        success = result is None or result.success
        await self._schedule_store.advance_after_run_async(
            sched.id,
            next_run,
            fire_time,
            "ok" if success else "failed",
            None if success else (result.error_line if result else None),
        )

        if late:
            logger.info(
                "schedule fired late: agent=%s id=%s", self._name, sched.id
            )
        else:
            logger.info(
                "schedule fired: agent=%s id=%s", self._name, sched.id
            )

    async def _run_command_payload(self, payload: dict, sched: Schedule) -> CommandResult:
        """Execute a command payload."""
        command = payload.get("command", "")
        cwd = payload.get("cwd")
        return await run_command(
            command,
            agent=self._name,
            cwd=cwd,
            timeout=self._command_timeout,
            clock=self._now_fn,
        )

    async def _handle_command_result(self, sched: Schedule, result: CommandResult) -> None:
        """Post failure to the destination channel (FR26, FR 50–56)."""
        if result.success:
            return
        await self._post_failure_notice(sched, result.error_line)

    async def _run_agent_payload(self, payload: dict, sched: Schedule) -> AgentResult:
        """Execute an agent payload via the dispatch CLI (spc-187, FR27)."""
        target_agent = payload.get("agent", self._name)
        instruction = payload.get("instruction", "")
        runner = self._agent_runner or run_agent_dispatch
        return await runner(
            target_agent,
            instruction,
            timeout=self._agent_timeout,
            agent=self._name,
            clock=self._now_fn,
        )

    async def _handle_agent_result(self, sched: Schedule, result: AgentResult) -> None:
        """Post agent result to the destination channel (spc-187, FR27).

        On ``done``: post the final message verbatim, split at 2000 chars.
        On any other status: post the one-line ⚠️ form with the status.
        The schedule stays active regardless.
        """
        label_part = f" ({sched.label})" if sched.label else ""
        if result.success:
            if not result.message:
                return
            message = result.message
            if sched.post_from:
                lines = message.splitlines(keepends=True)
                for index, line in enumerate(lines):
                    if line.startswith(sched.post_from):
                        message = "".join(lines[index:])
                        break
                else:
                    logger.warning(
                        "schedule post_from not found: agent=%s id=%s",
                        self._name, sched.id,
                    )
            chunks = split_message(message)
            for chunk in chunks:
                try:
                    await self._send(sched, chunk)
                except Exception:
                    logger.exception(
                        "schedule agent post error: agent=%s id=%s",
                        self._name, sched.id,
                    )
                    break
        else:
            await self._post_failure_notice(sched, result.error_line)

    async def _post_failure_notice(self, sched: Schedule, error_line: str) -> None:
        """Post (or suppress) the failure notice for one failed occurrence.

        FR 50–56: the text is ``texts.failure_notice_format`` with
        ``{id}``, ``{label}`` (`` (label)`` when the schedule has one,
        else empty), ``{error}`` (the one-line error, capped at 200
        characters) and ``{store}`` (the resolved store directory).
        ``on_failure: silent`` (the schedule's file key, else the
        engine-level default) records and logs at WARNING but posts
        nothing. ``notify`` posts at most once per error line per
        ``failure_notice_cooldown_seconds``; a changed reason posts
        immediately, and the ledger lives in engine memory only — a
        success does not clear it. A failed post is logged with a
        traceback and never stops the poll (FR 56).

        Only the default and any ⚠️-prefixed template is recognised as a
        failure notice by the cooldown and policy tests; a custom format
        without the prefix still posts verbatim (FR 53), and the escape
        path in ``_poll_once`` relies on this helper alone so the two
        paths never double-post.
        """
        label_part = f" ({sched.label})" if sched.label else ""
        error = error_line[:200]
        # FR 54: only a file with no explicit ``on_failure`` key inherits
        # the engine policy.  The store keeps the public value at its
        # ``notify`` default for an omitted key and records key presence
        # separately, so an explicit ``notify`` still posts under an
        # engine-level ``silent`` while explicit ``silent`` always wins.
        row_policy = getattr(sched, "on_failure", self._on_failure)
        if not getattr(sched, "on_failure_explicit", False):
            policy = self._on_failure
        else:
            policy = row_policy
        if policy == "silent":
            logger.warning(
                "schedule failure (silent): agent=%s id=%s error=%s",
                self._name, sched.id, error,
            )
            return
        now = self._now()
        previous = self._failure_notice_ledger.get(sched.id)
        if (
            previous is not None
            and previous[0] == error
            and (now - previous[1]).total_seconds()
            < self._failure_notice_cooldown_seconds
        ):
            return
        message = self._texts.failure_notice_format.format(
            id=sched.id,
            label=label_part,
            error=error,
            store=self._schedule_store._dir,
        )
        # FR 53: a custom failure_notice_format replaces the default
        # form verbatim, prefix or not — the posted text is exactly the
        # rendered template.
        try:
            await self._send(sched, message)
        except Exception:
            logger.exception(
                "schedule failure post error: agent=%s id=%s",
                self._name, sched.id,
            )
        self._failure_notice_ledger[sched.id] = (error, now)

    async def execute_now(self, sched: Schedule) -> None:
        """Run a schedule immediately (FR33: run_now).

        Executes through the normal path (posts and logs) but leaves
        ``next_run_at`` set to the next cron occurrence after now.
        """
        with self._tracked_run():
            await self._execute_now_untracked(sched)

    async def _execute_now_untracked(self, sched: Schedule) -> None:
        now = self._now()
        try:
            spec = parse_cron(sched.cron)
            next_run = spec.next_after(now, self._timezone)
        except Exception:
            next_run = now + timedelta(hours=1)

        result = None
        try:
            payload = json.loads(sched.payload)
            if sched.payload_type == "command":
                result = await self._run_command_payload(payload, sched)
                await self._handle_command_result(sched, result)
                status = "ok" if result.success else "failed"
                error = None if result.success else result.error_line
            elif sched.payload_type == "agent":
                result = await self._run_agent_payload(payload, sched)
                await self._handle_agent_result(sched, result)
                status = "ok" if result.success else "failed"
                error = None if result.success else result.error_line
            else:
                # FR 51: an unknown payload type is a failed occurrence,
                # not status 'ok' — one failure notice through the seam,
                # recorded and advanced as failed.
                raise ValueError(f"unknown payload type {sched.payload_type!r}")
        except Exception as exc:
            # FR 51/52: the payload raised before a result exists, so no
            # result handler posted anything — one failure notice here,
            # exactly once per occurrence; the record and advance still
            # happen below with last_status='failed'.
            error = f"{type(exc).__name__}: {exc}"[:200]
            logger.exception(
                "schedule manual run error: agent=%s id=%s",
                self._name, sched.id,
            )
            await self._post_failure_notice(sched, error)
            status = "failed"

        await self._schedule_store.advance_after_run_async(
            sched.id, next_run, now, status, error
        )
        logger.info(
            "schedule manual run: agent=%s id=%s", self._name, sched.id
        )


# ---------------------------------------------------------------------------
# Platform engine seams (FR47, spc-1098): the Zulip and Discord interfaces
# once carried near-identical _start/_stop/_sync_schedules bodies. These
# helpers hold the shared construction, stop and re-seat logic; each
# interface supplies its own send seam and keeps its lock, stamp and state
# fields.


def start_platform_engine(
    schedules: Any,
    *,
    send: Callable[[Schedule, str], Awaitable[None]],
    platform: str,
    channel_resolver: Callable[..., Any] | None = None,
    channel_namer: Callable[..., Any] | None = None,
) -> ScheduleEngine | None:
    """Build and wire a platform-scoped engine from an agent's schedules handle.

    Returns ``None`` when the handle is absent or its store lacks async
    recovery, in which case nothing runs and the caller registers no state.
    When present, the tool receives the engine (for ``run_now``) plus the
    given resolver and namer seams (FR47). The invalid-file notice fallback
    (``invalid_notice_channel_id``) and notice texts are read from the
    handle itself (main-branch behaviour, spc-06fb4f3).
    """
    if schedules is None:
        return None
    if not asyncio.iscoroutinefunction(
        getattr(schedules.store, "recover_claimed_async", None)
    ):
        return None
    engine = ScheduleEngine(
        schedules.store,
        send=send,
        poll_seconds=schedules.poll_seconds,
        tz=schedules.tz,
        agent_name=schedules.agent_name,
        command_timeout=schedules.command_timeout,
        agent_timeout=schedules.agent_timeout,
        platform=platform,
        invalid_notice_channel_id=getattr(schedules, "invalid_notice_channel_id", ""),
        on_failure=getattr(schedules, "on_failure", "notify"),
        failure_notice_cooldown_seconds=getattr(
            schedules, "failure_notice_cooldown_seconds", 3600.0
        ),
        texts=getattr(schedules, "texts", None),
    )
    tool = getattr(schedules, "tool", None)
    if tool is not None:
        tool._engine = engine
        if channel_resolver is not None:
            tool.set_channel_resolver(channel_resolver)
        if channel_namer is not None:
            tool.set_channel_namer(channel_namer)
    return engine


async def stop_platform_engine(engine: ScheduleEngine | None) -> None:
    """End a platform engine, leaving unrun files intact (FR35)."""
    if engine is None:
        return
    try:
        await engine.stop()
    except asyncio.CancelledError:
        pass


async def sync_platform_engine(
    agent: Any,
    *,
    runtime: Any,
    stamp: int | None,
    has_engine: bool,
    stop: Callable[[], Awaitable[None]],
    start: Callable[[Any], None],
) -> None:
    """Re-seat the engine after a live config reload (FR23).

    Same stamp: no-op. Changed stamp: stop, then re-check for a start. No
    engine yet with a live schedules handle: start. The caller owns
    serialization (the Zulip interface wraps the call in its own lock).
    """
    rt_stamp = getattr(runtime, "schedules_stamped", None) if runtime else None
    stopped = False
    if stamp is not None:
        if rt_stamp == stamp:
            return
        await stop()
        stopped = True
    handle = getattr(agent, "schedules", None)
    if (not has_engine or stopped) and handle is not None:
        start(agent)

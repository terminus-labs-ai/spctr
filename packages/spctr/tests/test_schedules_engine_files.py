"""Engine hot path over the markdown store (spc-995, FR39–FR42, FR44).

Real files in ``tmp_path``, the real ``ScheduleStore``, an injected
clock and real shell commands (each writes a marker file, so a fire is
observable on disk).  Agent payloads use a fake dispatch runner.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import yaml
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from spctr.config import SchedulesConfig, ScheduleTextsConfig
from spctr.schedules import AgentResult, Schedule, ScheduleEngine, ScheduleStore

UTC = ZoneInfo("UTC")
NOW = datetime(2026, 10, 20, 12, 0, 0, tzinfo=UTC)
TOMORROW_7 = datetime(2026, 10, 21, 7, 0, 0, tzinfo=UTC)
POLL = 30.0


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class Harness:
    def __init__(self, tmp_path: Path, platform: str = "discord",
                 invalid_notice_channel_id: str = "", texts=None,
                 on_failure: str = "notify",
                 failure_notice_cooldown_seconds: float = 3600.0) -> None:
        self.dir = tmp_path / "schedules"
        self.store = ScheduleStore(self.dir, agent="miranda")
        self.clock = Clock(NOW)
        self.sent: list[tuple[str, str]] = []
        self.topics: list[str] = []
        self.instructions: list[str] = []
        self.tmp = tmp_path
        self.on_agent_run = None
        self.on_agent_raise: Exception | None = None
        self._platform = platform
        self._invalid_notice_channel_id = invalid_notice_channel_id
        self._texts = texts
        self._on_failure = on_failure
        self._cooldown = failure_notice_cooldown_seconds
        self.engine = self._new_engine()

    def _new_engine(self) -> ScheduleEngine:
        kwargs = {}
        if self._on_failure != "notify":
            kwargs["on_failure"] = self._on_failure
        if self._cooldown != 3600.0:
            kwargs["failure_notice_cooldown_seconds"] = self._cooldown
        return ScheduleEngine(
            self.store, send=self._send, poll_seconds=POLL, tz=UTC,
            agent_name="test", platform=self._platform, clock=self.clock,
            agent_runner=self._runner,
            invalid_notice_channel_id=self._invalid_notice_channel_id,
            texts=self._texts,
            **kwargs,
        )

    def restart(self) -> None:
        """Swap in a fresh store and engine over the same directory, the way
        a process restart leaves them: nothing held in-process survives."""
        self.store = ScheduleStore(self.dir, agent="miranda")
        self.engine = self._new_engine()

    async def _send(self, row, content: str) -> None:
        self.sent.append((row.dest_channel_id, content))
        self.topics.append(row.topic)

    async def _runner(self, target, instruction, *, timeout, agent, clock):
        self.instructions.append(instruction)
        if self.on_agent_run is not None:
            self.on_agent_run()
        if self.on_agent_raise is not None:
            raise self.on_agent_raise
        return AgentResult(
            status="done", message=f"posted: {instruction}",
            exit_code=0, duration_s=0.0, log_path="",
        )

    def marker(self, name: str) -> Path:
        return self.tmp / f"{name}.count"

    def write(self, stem: str, lines: list[str], body: str = "") -> Path:
        path = self.dir / f"{stem}.md"
        text = "---\n" + "\n".join(lines) + "\n---\n"
        if body:
            text += "\n" + body
        path.write_text(text, encoding="utf-8")
        return path

    def command_file(self, stem: str, *extra: str, cron: str = "0 7 * * *",
                     marker: str | None = None, platform: str = "discord") -> Path:
        m = self.marker(marker or stem)
        return self.write(stem, [
            f"cron: \"{cron}\"",
            "type: command",
            f"command: \"printf x >> {m}\"",
            f"platform: {platform}",
            "channel: \"100\"",
            *extra,
        ])

    def fired(self, name: str) -> int:
        m = self.marker(name)
        return len(m.read_text()) if m.exists() else 0

    async def poll_at(self, when: datetime) -> None:
        self.clock.now = when
        await self.engine._poll_once()

    def failing_command_file(self, stem: str, *extra: str,
                             cron: str = "0 7 * * *",
                             command: str | None = None,
                             label: str | None = None,
                             next_run_at: str | None = None) -> Path:
        """A command schedule whose payload exits non-zero with one stderr
        line, first seen with a past next_run_at so a poll fires it."""
        lines = [
            f"cron: \"{cron}\"",
            "type: command",
            f"command: \"{command or 'echo boom >&2; exit 3'}\"",
            "platform: discord",
            "channel: \"100\"",
        ]
        if label:
            lines.append(f"label: {label}")
        lines.extend(extra)
        if next_run_at:
            lines.append(f"next_run_at: \"{next_run_at}\"")
        return self.write(stem, lines)

    def agent_file(self, stem: str, *extra: str, body: str = "do it\n",
                   next_run_at: str | None = None) -> Path:
        lines = [
            "cron: \"0 7 * * *\"",
            "type: agent",
            "platform: discord",
            "channel: \"100\"",
        ]
        lines.extend(extra)
        if next_run_at:
            lines.append(f"next_run_at: \"{next_run_at}\"")
        return self.write(stem, lines, body=body)

    def patch_row_once(self, stem: str, **changes):
        """Return a context manager that makes the next scan of *stem*
        return a row with the given field changes applied.

        The store validates frontmatter on every load, so a row the file
        format cannot express (a corrupt ``payload`` JSON string, an
        unknown ``payload_type``) cannot be authored in a valid file.
        FR 51 covers exactly those engine-side escapes.  We inject them at
        the store seam the engine reads (``scan``), leaving the file on
        disk untouched; claim/advance still operate on the real file.
        """
        import contextlib

        h = self

        @contextlib.contextmanager
        def _ctx():
            original_scan = h.store.scan

            def patched_scan():
                valid, invalid = original_scan()
                out = []
                for row in valid:
                    if row.id == stem:
                        row = replace(row, **changes)
                    out.append(row)
                return out, invalid

            h.store.scan = patched_scan
            try:
                yield
            finally:
                h.store.scan = original_scan

        return _ctx()


def _replace_line(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


# ---------------------------------------------------------------------------
# AC41: discovery, first-sight advance, fresh reads, deletion
# ---------------------------------------------------------------------------

class TestAC41Discovery:
    async def test_r1_dropped_file_scheduled_never_retro_fires(self, tmp_path):
        h = Harness(tmp_path)
        h.command_file("digest")

        await h.poll_at(NOW)
        assert h.fired("digest") == 0
        row = h.store.get("digest")
        assert row.next_run_at == TOMORROW_7
        assert row.last_run_at is None and row.last_status is None

        await h.poll_at(NOW + timedelta(seconds=30))
        await h.poll_at(TOMORROW_7 - timedelta(seconds=1))
        assert h.fired("digest") == 0

        await h.poll_at(TOMORROW_7)
        assert h.fired("digest") == 1
        row = h.store.get("digest")
        assert row.next_run_at == TOMORROW_7 + timedelta(days=1)
        assert row.last_run_at == TOMORROW_7 and row.last_status == "ok"

        await h.poll_at(TOMORROW_7 + timedelta(seconds=30))
        assert h.fired("digest") == 1

    async def test_r1_other_platform_file_left_untouched(self, tmp_path):
        h = Harness(tmp_path, platform="discord")
        path = h.command_file("zfile", platform="zulip")
        before = path.read_bytes()
        await h.poll_at(NOW)
        assert path.read_bytes() == before

    async def test_r2_command_edit_runs_fresh_content(self, tmp_path):
        h = Harness(tmp_path)
        path = h.command_file("job", marker="old")
        await h.poll_at(NOW)
        await h.poll_at(TOMORROW_7)
        assert h.fired("old") == 1

        _replace_line(path, str(h.marker("old")), str(h.marker("new")))
        await h.poll_at(TOMORROW_7 + timedelta(days=1))
        assert h.fired("old") == 1
        assert h.fired("new") == 1

    async def test_r2_agent_body_edit_runs_fresh_prompt(self, tmp_path):
        h = Harness(tmp_path)
        lines = ["cron: \"0 7 * * *\"", "type: agent", "platform: discord",
                 "channel: \"100\""]
        path = h.write("brief", lines, body="first prompt\n")
        await h.poll_at(NOW)
        await h.poll_at(TOMORROW_7)
        _replace_line(path, "first prompt", "second prompt")
        await h.poll_at(TOMORROW_7 + timedelta(days=1))
        assert h.instructions == ["first prompt\n", "second prompt\n"]
        assert h.sent == [("100", "posted: first prompt\n"),
                          ("100", "posted: second prompt\n")]

    async def test_cron_edit_reschedules_within_one_poll(self, tmp_path):
        h = Harness(tmp_path)
        path = h.command_file("job")
        await h.poll_at(NOW)
        assert h.store.get("job").next_run_at == TOMORROW_7

        _replace_line(path, "0 7 * * *", "0 13 * * *")
        await h.poll_at(NOW + timedelta(seconds=30))
        assert h.store.get("job").next_run_at == datetime(2026, 10, 20, 13, 0, tzinfo=UTC)
        assert h.fired("job") == 0
        await h.poll_at(datetime(2026, 10, 20, 13, 0, tzinfo=UTC))
        assert h.fired("job") == 1

    async def test_r3_deleted_file_never_fires(self, tmp_path):
        h = Harness(tmp_path)
        path = h.command_file("gone")
        await h.poll_at(NOW)
        path.unlink()
        await h.poll_at(TOMORROW_7)
        await h.poll_at(TOMORROW_7 + timedelta(days=1))
        assert h.fired("gone") == 0
        assert not path.exists()


# ---------------------------------------------------------------------------
# AC42: invalid-file skip, ERROR once per content hash, sibling fires
# ---------------------------------------------------------------------------

PAST = "next_run_at: \"2026-10-20T11:00:00+00:00\""


class TestAC42Invalid:
    async def test_r1_each_invalid_case(self, tmp_path, caplog):
        h = Harness(tmp_path)
        base = ["type: command", "platform: discord", "channel: \"100\"", PAST]

        def cmd(name: str) -> str:
            return f"command: \"printf x >> {h.marker(name)}\""

        cases = {
            "unparseable": (["cron: [unclosed", *base, cmd("unparseable")], "",
                            "frontmatter does not parse"),
            "missing-cron": ([*base, cmd("missing-cron")], "",
                             "missing required key 'cron'"),
            "unknown-type": (["cron: \"* * * * *\"", "type: shell", "platform: discord",
                              PAST, cmd("unknown-type")], "", "unknown type 'shell'"),
            "bad-enabled": (["cron: \"* * * * *\"", *base, "enabled: maybe",
                             cmd("bad-enabled")], "", "unknown enabled 'maybe'"),
            "bad-on-miss": (["cron: \"* * * * *\"", *base, "on_miss: later",
                             cmd("bad-on-miss")], "", "unknown on_miss 'later'"),
            "bad-cron": (["cron: \"61 * * * *\"", *base, cmd("bad-cron")], "",
                         "invalid cron expression '61 * * * *'"),
            "huge": (["cron: \"* * * * *\"", *base, cmd("huge")], "n" * (65 * 1024),
                     "file exceeds 64 KiB"),
        }
        before = {}
        for stem, (lines, body, _reason) in cases.items():
            before[stem] = h.write(stem, lines, body=body).read_bytes()
        h.command_file("sibling", PAST, cron="* * * * *")

        with caplog.at_level(logging.INFO):
            for i in range(3):
                await h.poll_at(NOW + timedelta(seconds=i))

        # The valid sibling fired (first-seen past next_run_at, run_late).
        assert h.fired("sibling") == 1
        # No invalid file ran or was claimed or rewritten.
        for stem in cases:
            assert h.fired(stem) == 0, stem
            assert (h.dir / f"{stem}.md").read_bytes() == before[stem], stem
        assert h.instructions == []

        # Store state reports each one as INVALID with its reason.
        _valid, invalid = h.store.scan()
        reasons = {e.filename: e.reason for e in invalid}
        assert set(reasons) == {f"{s}.md" for s in cases}
        for stem, (_l, _b, reason) in cases.items():
            assert reason in reasons[f"{stem}.md"], (stem, reasons[f"{stem}.md"])

        def errors_for(stem: str) -> list[logging.LogRecord]:
            return [
                r for r in caplog.records
                if r.levelno == logging.ERROR
                and r.name == "spctr.schedules.engine"
                and f"file={stem}.md " in r.getMessage()
            ]

        for stem, (_l, _b, reason) in cases.items():
            errs = errors_for(stem)
            assert len(errs) == 1, (stem, [r.getMessage() for r in errs])
            assert reason in errs[0].getMessage()

        # New content (still invalid) logs once more; same content does not.
        _replace_line(h.dir / "bad-cron.md", "61 * * * *", "62 * * * *")
        with caplog.at_level(logging.INFO):
            await h.poll_at(NOW + timedelta(seconds=10))
            await h.poll_at(NOW + timedelta(seconds=11))
        assert len(errors_for("bad-cron")) == 2
        assert len(errors_for("unparseable")) == 1

    async def test_fixed_file_becomes_valid_next_poll(self, tmp_path):
        h = Harness(tmp_path)
        path = h.command_file("fixme", cron="61 7 * * *")
        await h.poll_at(NOW)
        assert h.store.get("fixme") is None
        _replace_line(path, "61 7 * * *", "0 7 * * *")
        await h.poll_at(NOW + timedelta(seconds=30))
        assert h.store.get("fixme").next_run_at == TOMORROW_7


# ---------------------------------------------------------------------------
# Invalid-file channel notices: a bad file posts once per content hash,
# never silently.
# ---------------------------------------------------------------------------

class TestInvalidFileNotice:
    async def test_notice_posts_to_file_channel(self, tmp_path):
        h = Harness(tmp_path, platform="zulip")
        h.write("bad", [
            "cron: \"61 * * * *\"", "type: command", "command: \"x\"",
            "platform: zulip", "channel: \"48\"", "topic: \"feed\"",
        ])
        await h.poll_at(NOW)
        assert len(h.sent) == 1
        assert h.sent[0][0] == "48"
        assert h.topics == ["feed"]
        assert "bad.md" in h.sent[0][1] and "invalid cron" in h.sent[0][1]

    async def test_notice_dedupes_per_content_hash(self, tmp_path):
        h = Harness(tmp_path, platform="zulip")
        path = h.write("bad", [
            "cron: \"61 * * * *\"", "type: command", "command: \"x\"",
            "platform: zulip", "channel: \"48\"",
        ])
        await h.poll_at(NOW)
        await h.poll_at(NOW + timedelta(seconds=30))
        assert len(h.sent) == 1
        _replace_line(path, "61 * * * *", "62 * * * *")
        await h.poll_at(NOW + timedelta(seconds=60))
        assert len(h.sent) == 2

    async def test_other_platform_file_not_posted(self, tmp_path):
        h = Harness(tmp_path, platform="discord",
                    invalid_notice_channel_id="99")
        h.write("zbad", [
            "cron: \"61 * * * *\"", "type: command", "command: \"x\"",
            "platform: zulip", "channel: \"48\"",
        ])
        await h.poll_at(NOW)
        assert h.sent == []

    async def test_hintless_file_posts_to_fallback(self, tmp_path):
        h = Harness(tmp_path, invalid_notice_channel_id="99")
        h.write("broken", ["cron: [unclosed"])
        await h.poll_at(NOW)
        assert len(h.sent) == 1
        assert h.sent[0][0] == "99" and h.topics == [""]
        assert "broken.md" in h.sent[0][1]
        await h.poll_at(NOW + timedelta(seconds=30))
        assert len(h.sent) == 1

    async def test_no_fallback_logs_only(self, tmp_path, caplog):
        h = Harness(tmp_path)
        h.write("broken", ["cron: [unclosed"])
        with caplog.at_level(logging.INFO):
            await h.poll_at(NOW)
        assert h.sent == []
        errs = [
            r for r in caplog.records
            if r.levelno == logging.ERROR
            and r.name == "spctr.schedules.engine"
            and "file=broken.md" in r.getMessage()
        ]
        assert len(errs) == 1

    async def test_failed_notice_post_does_not_stop_poll(self, tmp_path, caplog):
        h = Harness(tmp_path)
        h.write("bad", [
            "cron: \"61 * * * *\"", "type: command", "command: \"x\"",
            "platform: discord", "channel: \"48\"",
        ])
        h.command_file("sibling", PAST, cron="* * * * *")

        notice_attempts = 0

        async def failing(row, content):
            nonlocal notice_attempts
            if row.dest_channel_id == "48":
                notice_attempts += 1
                raise RuntimeError("post failed")
            h.sent.append((row.dest_channel_id, content))
            h.topics.append(row.topic)

        h.engine._send = failing
        with caplog.at_level(logging.INFO):
            await h.poll_at(NOW)
        assert h.fired("sibling") == 1
        assert notice_attempts == 1
        assert any(
            r.levelno == logging.ERROR and "post failed" in (r.exc_info[1].args[0] if r.exc_info else "")
            for r in caplog.records
        )
        # Deduped despite the failure: a second poll does not retry the post.
        await h.poll_at(NOW + timedelta(seconds=30))
        assert notice_attempts == 1

    async def test_overridden_notice_text(self, tmp_path):
        texts = ScheduleTextsConfig(invalid_file_notice="BAD {filename}: {reason}")
        h = Harness(tmp_path, texts=texts)
        h.write("bad", [
            "cron: \"61 * * * *\"", "type: command", "command: \"x\"",
            "platform: discord", "channel: \"48\"",
        ])
        await h.poll_at(NOW)
        assert h.sent == [("48", "BAD bad.md: invalid cron expression '61 * * * *'")]


# ---------------------------------------------------------------------------
# spctr-149: post_from survives runtime rewrites and validates as a string
# ---------------------------------------------------------------------------

class TestPostFromStore:
    async def test_r6_survives_runtime_rewrite(self, tmp_path):
        h = Harness(tmp_path)
        path = h.write("brief", [
            "cron: \"0 7 * * *\"", "type: agent", "platform: discord",
            "channel: \"100\"", "post_from: \"**Illium:\"", PAST,
        ], body="summarize\n")
        row = h.store.get("brief")
        assert row is not None and row.post_from == "**Illium:"

        await h.poll_at(NOW)

        text = path.read_text(encoding="utf-8")
        assert "post_from: '**Illium:'" in text
        assert h.store.get("brief").post_from == "**Illium:"
        assert h.store.get("brief").last_status == "ok"

    def test_r7_non_string_is_invalid(self, tmp_path):
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        path = tmp_path / "schedules" / "brief.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "---\n"
            "cron: \"0 7 * * *\"\n"
            "type: agent\n"
            "platform: discord\n"
            "channel: \"100\"\n"
            "post_from: 3\n"
            "next_run_at: \"2026-10-20T11:00:00+00:00\"\n"
            "---\n\n"
            "summarize\n",
            encoding="utf-8",
        )
        _valid, invalid = store.scan()
        assert len(invalid) == 1
        assert invalid[0].filename == "brief.md"
        assert "post_from" in invalid[0].reason


# ---------------------------------------------------------------------------
# AC43: file deleted mid-payload
# ---------------------------------------------------------------------------

class TestAC43DeletedMidRun:
    async def test_r1_no_write_back_post_lands_one_log(self, tmp_path, caplog):
        h = Harness(tmp_path)
        path = h.write("brief", ["cron: \"0 7 * * *\"", "type: agent",
                                 "platform: discord", "channel: \"100\""],
                       body="summarize\n")
        await h.poll_at(NOW)
        h.on_agent_run = path.unlink

        with caplog.at_level(logging.INFO):
            await h.poll_at(TOMORROW_7)

        assert h.instructions == ["summarize\n"]
        assert h.sent == [("100", "posted: summarize\n")]
        assert not path.exists()
        assert sorted(p.name for p in h.dir.iterdir()) == [".lock"]
        gone = [r for r in caplog.records if "file gone" in r.getMessage()]
        assert len(gone) == 1
        assert "id=brief" in gone[0].getMessage()


# ---------------------------------------------------------------------------
# AC45: enabled: false pauses; resume advances silently
# ---------------------------------------------------------------------------

class TestAC45Paused:
    async def test_r1_paused_past_due_never_due_or_caught_up(self, tmp_path):
        h = Harness(tmp_path)
        path = h.command_file("p", PAST, "enabled: false")
        before = path.read_bytes()

        await h.engine.start()
        await asyncio.sleep(0)
        await h.engine.stop()
        await h.poll_at(NOW + timedelta(seconds=30))
        await h.poll_at(TOMORROW_7)

        assert h.fired("p") == 0
        assert path.read_bytes() == before  # never advanced
        rows = h.store.list_for_agent("miranda", ("active", "paused"))
        assert [(r.id, r.status) for r in rows] == [("p", "paused")]
        assert h.store.due(TOMORROW_7) == []

    async def test_r2_resume_advances_silently(self, tmp_path):
        h = Harness(tmp_path)
        path = h.command_file("p", PAST, "enabled: false")
        await h.poll_at(NOW)

        _replace_line(path, "enabled: false", "enabled: true")
        await h.poll_at(NOW + timedelta(seconds=30))
        assert h.fired("p") == 0 and h.sent == []
        row = h.store.get("p")
        assert row.status == "active"
        assert row.next_run_at == TOMORROW_7
        assert row.last_run_at is None and row.last_status is None

        await h.poll_at(NOW + timedelta(seconds=60))
        assert h.fired("p") == 0
        await h.poll_at(TOMORROW_7)
        assert h.fired("p") == 1

    async def test_r3_cron_edit_while_paused_applies_on_resume(self, tmp_path):
        h = Harness(tmp_path)
        path = h.command_file("p", PAST, "enabled: false")
        await h.poll_at(NOW)
        _replace_line(path, "0 7 * * *", "30 9 * * *")
        await h.poll_at(NOW + timedelta(seconds=30))
        assert h.store.get("p").status == "paused"
        assert "2026-10-20T11:00:00+00:00" in path.read_text()

        _replace_line(path, "enabled: false", "enabled: true")
        await h.poll_at(NOW + timedelta(seconds=60))
        assert h.store.get("p").next_run_at == datetime(2026, 10, 21, 9, 30, tzinfo=UTC)
        assert h.fired("p") == 0

    async def test_r4_resume_while_engine_stopped_follows_fr39(
        self, tmp_path, caplog
    ):
        """FR44/FR39 boundary (spc-1093): a flip the engine never observed
        is ordinary FR39 catch-up, not a silent resume-advance.

        Pausing leaves no trace in the file beyond ``enabled: false``, so a
        file that reads enabled with a past ``next_run_at`` is
        indistinguishable from FR39's hand-edit escape hatch. The silent
        advance covers flips the running engine saw (``test_r2``); this row
        follows FR30 and fires once, marked late.
        """
        h = Harness(tmp_path)
        path = h.command_file("p", PAST, "enabled: false")
        await h.poll_at(NOW)  # the engine observes the pause, then stops
        _replace_line(path, "enabled: false", "enabled: true")
        h.restart()

        with caplog.at_level(logging.INFO):
            await h.engine.start()
            await asyncio.sleep(0)
            await h.engine.stop()
        assert h.fired("p") == 1
        assert any(r.getMessage() == "schedule fired late: agent=test id=p"
                   for r in caplog.records)
        row = h.store.get("p")
        assert row.status == "active"
        assert row.next_run_at == TOMORROW_7 and row.last_status == "ok"

        await h.poll_at(NOW + timedelta(seconds=30))
        assert h.fired("p") == 1  # one catch-up fire, never a second

    async def test_r5_on_miss_skip_resume_while_stopped_never_fires(self, tmp_path):
        """``on_miss: skip`` is how a schedule keeps a stop-plus-pause from
        queueing a run at all (FR44 as amended by spc-1093)."""
        h = Harness(tmp_path)
        path = h.command_file("p", PAST, "enabled: false", "on_miss: skip")
        await h.poll_at(NOW)
        _replace_line(path, "enabled: false", "enabled: true")
        h.restart()

        await h.engine.start()
        await asyncio.sleep(0)
        await h.engine.stop()
        assert h.fired("p") == 0 and h.sent == []
        row = h.store.get("p")
        assert row.status == "active"
        assert row.next_run_at == TOMORROW_7 and row.last_status == "skipped"


    async def test_r6_on_miss_skip_paused_past_due_never_advanced(self, tmp_path):
        """FR44 for ``on_miss: skip`` (spc-1094): a paused file that a poll
        sees first with a past ``next_run_at`` must stay byte-identical.

        The store's claim and reschedule refuse paused rows, but the
        first-sight ``on_miss: skip`` advance goes through
        ``advance_after_run``, which does not check status; only the
        engine's active gate keeps it off paused files.  Covered both at
        start() and on a later poll, like ``test_r1``.
        """
        h = Harness(tmp_path)
        path = h.command_file("p", PAST, "enabled: false", "on_miss: skip")
        before = path.read_bytes()

        await h.engine.start()
        await asyncio.sleep(0)
        await h.engine.stop()
        await h.poll_at(NOW + timedelta(seconds=30))
        await h.poll_at(TOMORROW_7)

        assert h.fired("p") == 0
        assert path.read_bytes() == before  # never advanced
        row = h.store.get("p")
        assert row.status == "paused"
        assert row.next_run_at == datetime(2026, 10, 20, 11, 0, tzinfo=UTC)
        assert row.last_run_at is None and row.last_status is None
        assert h.store.due(TOMORROW_7) == []


# ---------------------------------------------------------------------------
# FR39 second paragraph: first seen with a past next_run_at -> FR30 policy
# ---------------------------------------------------------------------------

class TestFR30FirstSeenPast:
    async def test_r1_startup_run_late_fires_once_late(self, tmp_path, caplog):
        h = Harness(tmp_path)
        h.command_file("late", "next_run_at: \"2026-10-19T07:00:00+00:00\"")
        with caplog.at_level(logging.INFO):
            await h.engine.start()
            await asyncio.sleep(0)
            await h.engine.stop()
            await h.poll_at(NOW + timedelta(seconds=30))
        assert h.fired("late") == 1
        assert any(r.getMessage() == "schedule fired late: agent=test id=late"
                   for r in caplog.records)
        row = h.store.get("late")
        assert row.next_run_at == TOMORROW_7 and row.last_status == "ok"

    async def test_r1_startup_skip_advances_without_firing(self, tmp_path):
        h = Harness(tmp_path)
        h.command_file("skipme", PAST, "on_miss: skip")
        await h.engine.start()
        await asyncio.sleep(0)
        await h.engine.stop()
        assert h.fired("skipme") == 0
        row = h.store.get("skipme")
        assert row.next_run_at == TOMORROW_7 and row.last_status == "skipped"

    async def test_r1_dropped_mid_run_follows_on_miss(self, tmp_path):
        h = Harness(tmp_path)
        await h.poll_at(NOW)  # engine running, directory empty
        h.command_file("skipme", PAST, "on_miss: skip")
        h.command_file("runme", PAST)
        await h.poll_at(NOW + timedelta(seconds=30))
        assert h.fired("skipme") == 0
        assert h.store.get("skipme").last_status == "skipped"
        assert h.store.get("skipme").next_run_at == TOMORROW_7
        assert h.fired("runme") == 1
        await h.poll_at(NOW + timedelta(seconds=60))
        assert h.fired("runme") == 1


# ---------------------------------------------------------------------------
# FR41 last sentence: leftover temp sweep at scan time
# ---------------------------------------------------------------------------

class TestTempSweep:
    async def test_old_temp_swept_fresh_kept(self, tmp_path):
        h = Harness(tmp_path)
        old = h.dir / ".tmp-1-aaaa-x.md"
        fresh = h.dir / ".tmp-2-bbbb-y.md"
        for p, age in ((old, 2 * POLL), (fresh, POLL / 2)):
            p.write_text("partial", encoding="utf-8")
            ts = NOW.timestamp() - age
            os.utime(p, (ts, ts))
        await h.poll_at(NOW)
        assert not old.exists()
        assert fresh.exists()
        assert (h.dir / ".lock").exists()


# ---------------------------------------------------------------------------
# Store hook: reschedule is compare-and-set and never touches paused files
# ---------------------------------------------------------------------------

class TestStoreReschedule:
    def test_reschedule_guards(self, tmp_path):
        h = Harness(tmp_path)
        h.command_file("a")
        paused = h.command_file("b", "enabled: false")
        paused_before = paused.read_bytes()

        assert h.store.reschedule("a", NOW, TOMORROW_7) is False  # stale view
        assert h.store.get("a").next_run_at is None
        assert h.store.reschedule("a", None, TOMORROW_7) is True
        assert h.store.get("a").next_run_at == TOMORROW_7
        assert h.store.get("a").last_run_at is None
        assert h.store.reschedule("b", None, TOMORROW_7) is False
        assert paused.read_bytes() == paused_before
        assert h.store.reschedule("missing", None, TOMORROW_7) is False
        assert not (h.dir / "missing.md").exists()


# ===========================================================================
# spc-1199 — Schedule failure visibility (FR 50–56, AC2/AC4/AC5/AC6/AC7)
# ===========================================================================

PAST_DUE = "2026-10-20T11:00:00+00:00"
STORE_DIR = None  # set per-test from h.dir


def _failure_notices(h: Harness) -> list[str]:
    """The failure-notice posts (⚠️ lines) among everything sent."""
    return [c for _d, c in h.sent if c.startswith("⚠️")]


class TestAC2Escapes:
    """FR 51: a payload execution that raises before a result exists posts
    one failure notice and still advances with last_status: failed."""

    async def test_r1_agent_runner_raises(self, tmp_path):
        """AC2-r1: injected agent_runner raises FileNotFoundError('spctr').

        One notice to the row's destination carrying the schedule id, the
        label and ``FileNotFoundError: spctr``; the file records
        last_status: failed with the truncated error and next_run_at
        advances.
        """
        h = Harness(tmp_path)
        h.agent_file("df-run", "label: Daily Fail",
                     next_run_at=PAST_DUE)
        h.on_agent_raise = FileNotFoundError("spctr")

        await h.poll_at(NOW)

        notices = _failure_notices(h)
        assert len(notices) == 1
        text = notices[0]
        assert h.sent[0][0] == "100"  # the row's own destination
        assert "df-run" in text  # schedule id
        assert "Daily Fail" in text  # label
        assert "FileNotFoundError: spctr" in text
        assert len(text) < 400  # bounded, not the full traceback

        row = h.store.get("df-run")
        assert row.last_status == "failed"
        assert "FileNotFoundError" in (row.last_error or "")
        assert row.next_run_at > NOW
        assert row.status == "active"

    async def test_r1_error_capped_at_200(self, tmp_path):
        """AC2-r1 cap: a long exception message is truncated to 200 chars
        in the notice (and the recorded last_error)."""
        h = Harness(tmp_path)
        h.agent_file("long-err", next_run_at=PAST_DUE)
        h.on_agent_raise = RuntimeError("x" * 500)

        await h.poll_at(NOW)

        notices = _failure_notices(h)
        assert len(notices) == 1
        # The {error} placeholder is capped at 200 characters: the notice
        # never carries the full 500-char message.
        assert "x" * 201 not in notices[0]
        assert "RuntimeError" in notices[0]
        row = h.store.get("long-err")
        assert row.last_status == "failed"
        assert len(row.last_error or "") <= 200

    async def test_r2_payload_json_fails(self, tmp_path):
        """AC2-r2: the payload field fails json.loads.

        Escape notice via the _poll_once outer except path: exactly one
        post, and the advance still happens.
        """
        h = Harness(tmp_path)
        h.command_file("badpayload", f"next_run_at: \"{PAST_DUE}\"")

        with h.patch_row_once("badpayload", payload="{not json"):
            await h.poll_at(NOW)

        notices = _failure_notices(h)
        assert len(notices) == 1
        assert "badpayload" in notices[0]
        # json.JSONDecodeError type and message appear (capped).
        assert "JSONDecodeError" in notices[0]

        row = h.store.get("badpayload")
        assert row.last_status == "failed"
        assert row.next_run_at > NOW

    async def test_r2_exactly_one_notice_per_occurrence(self, tmp_path):
        """AC2-r2 / FR 52: one failed occurrence produces at most one
        notice — the escape path must not double-post."""
        h = Harness(tmp_path)
        h.command_file("badpayload", f"next_run_at: \"{PAST_DUE}\"")

        with h.patch_row_once("badpayload", payload="{not json"):
            await h.poll_at(NOW)

        assert len(h.sent) == 1

    async def test_r3_unknown_payload_type(self, tmp_path):
        """AC2-r3: payload_type neither command nor agent.

        Escape notice via the unknown-payload_type branch; the advance is
        unchanged (still records and advances as today).
        """
        h = Harness(tmp_path)
        h.command_file("weird", f"next_run_at: \"{PAST_DUE}\"")

        with h.patch_row_once("weird", payload_type="rocket"):
            await h.poll_at(NOW)

        notices = _failure_notices(h)
        assert len(notices) == 1
        assert "weird" in notices[0]

        row = h.store.get("weird")
        assert row.last_status == "failed"
        assert row.next_run_at > NOW


class TestAC4NoticeText:
    """FR 53: the failure notice is a template with {id} {label} {error}
    {store}; default form plus the resolved store directory."""

    async def test_r1_command_failure_with_label(self, tmp_path):
        """AC4-r1: command exits non-zero, schedule has a label.

        The notice matches the default failure_notice_format with {id},
        ' (label)', the first stderr line and the resolved store dir.
        """
        h = Harness(tmp_path)
        h.failing_command_file("digest", label="Daily Digest",
                               next_run_at=PAST_DUE)

        await h.poll_at(NOW)

        notices = _failure_notices(h)
        assert len(notices) == 1
        text = notices[0]
        assert text.startswith("⚠️ Schedule digest (Daily Digest) failed: ")
        assert "boom" in text  # first stderr line
        assert str(h.dir) in text  # resolved store directory
        assert h.sent[0][0] == "100"

    async def test_r2_command_failure_without_label(self, tmp_path):
        """AC4-r2: same, schedule without a label — no empty parentheses."""
        h = Harness(tmp_path)
        h.failing_command_file("plain", next_run_at=PAST_DUE)

        await h.poll_at(NOW)

        notices = _failure_notices(h)
        assert len(notices) == 1
        text = notices[0]
        assert "Schedule plain failed:" in text
        assert "()" not in text  # no empty parentheses
        assert "boom" in text
        assert str(h.dir) in text

    async def test_r2_first_stderr_line_only(self, tmp_path):
        """FR 53: {error} is the FIRST line of error_line, capped at 200,
        and the notice carries the resolved store directory."""
        h = Harness(tmp_path)
        h.failing_command_file(
            "multiline",
            command="echo line1 >&2; echo line2 >&2; exit 1",
            next_run_at=PAST_DUE,
        )

        await h.poll_at(NOW)

        notices = _failure_notices(h)
        assert len(notices) == 1
        assert "line1" in notices[0]
        assert "line2" not in notices[0]
        # FR 53: the notice also carries the resolved store directory —
        # this is the new behavior that does not exist yet.
        assert str(h.dir) in notices[0]

    async def test_r3_yaml_override_changes_posted_text(self, tmp_path):
        """AC4-r3: agent.schedules.texts.failure_notice_format overridden
        in YAML changes the posted text verbatim, placeholders filled."""
        cfg = SchedulesConfig()
        raw = yaml.safe_load(
            "texts:\n"
            "  failure_notice_format: \"FAIL {id}{label} :: {error} @ {store}\"\n"
        )
        cfg = SchedulesConfig(**raw)
        h = Harness(tmp_path, texts=cfg.texts)
        h.failing_command_file("ovr", label="My Label",
                               next_run_at=PAST_DUE)

        await h.poll_at(NOW)

        # The override replaces the default form verbatim, so the ⚠️-prefix
        # filter cannot see it; assert on the raw posts instead.
        assert len(h.sent) == 1
        assert h.sent[0][0] == "100"
        text = h.sent[0][1]
        assert text.startswith("FAIL ovr (My Label) :: ")
        assert "boom" in text
        assert str(h.dir) in text
        assert "⚠️" not in text  # override replaces the default form

    async def test_default_template_field_exists(self):
        """FR 53: failure_notice_format is a ScheduleTextsConfig field
        defaulting to the current form plus the store pointer."""
        texts = ScheduleTextsConfig()
        assert hasattr(texts, "failure_notice_format")
        default = texts.failure_notice_format
        for ph in ("{id}", "{label}", "{error}", "{store}"):
            assert ph in default
        assert default.startswith("⚠️ Schedule {id}")


class TestAC5Policy:
    """FR 54: on_failure policy — silent records+logs but posts nothing;
    notify is the default; unknown values invalidate the file (FR40)."""

    async def test_r1_silent_posts_nothing(self, tmp_path, caplog):
        """AC5-r1: on_failure: silent, failing payload.

        No post; one WARNING log with agent, id and error line;
        last_status: failed written.
        """
        h = Harness(tmp_path)
        h.failing_command_file("quiet", "on_failure: silent",
                               next_run_at=PAST_DUE)

        with caplog.at_level(logging.WARNING, logger="spctr.schedules.engine"):
            await h.poll_at(NOW)

        assert _failure_notices(h) == []
        assert h.sent == []  # nothing posted at all
        warnings = [
            r for r in caplog.records
            if r.levelno == logging.WARNING
            and r.name == "spctr.schedules.engine"
        ]
        assert len(warnings) == 1
        msg = warnings[0].getMessage()
        assert "test" in msg  # agent name
        assert "quiet" in msg  # schedule id
        assert "boom" in msg  # error line

        row = h.store.get("quiet")
        assert row.last_status == "failed"
        assert "boom" in (row.last_error or "")

    async def test_r1_silent_success_posts_as_today(self, tmp_path):
        """AC5-r1: a silent schedule's SUCCESS still posts as today, and
        the on_failure: silent key is accepted by the store (new)."""
        h = Harness(tmp_path)
        h.agent_file("quiet-ok", "on_failure: silent",
                     next_run_at=PAST_DUE)

        # The store must parse the on_failure key (new behavior).
        row = h.store.get("quiet-ok")
        assert row is not None
        assert row.on_failure == "silent"

        await h.poll_at(NOW)

        # Success from a silent schedule posts the result message.
        assert h.sent == [("100", "posted: do it\n")]
        assert _failure_notices(h) == []

    async def test_r2_no_key_defaults_to_notify(self, tmp_path):
        """AC5-r2: file with no on_failure key resolves notify and posts;
        the store-level default is notify (new field)."""
        h = Harness(tmp_path)
        h.failing_command_file("deflt", next_run_at=PAST_DUE)

        # The store exposes the default on_failure value (new field).
        row = h.store.get("deflt")
        assert row is not None
        assert row.on_failure == "notify"

        await h.poll_at(NOW)

        assert len(_failure_notices(h)) == 1

    async def test_r2_engine_level_default_notify(self, tmp_path):
        """AC5-r2: the engine's on_failure default is notify and the
        engine accepts the new kwargs (new constructor params)."""
        h = Harness(tmp_path)  # Harness defaults on_failure="notify"
        h.failing_command_file("deflt2", next_run_at=PAST_DUE)

        # The engine accepts the new constructor kwargs (FR 54/55).
        import inspect
        sig = inspect.signature(type(h.engine).__init__)
        assert "on_failure" in sig.parameters
        assert "failure_notice_cooldown_seconds" in sig.parameters
        assert sig.parameters["on_failure"].default == "notify"
        assert sig.parameters["failure_notice_cooldown_seconds"].default == 3600.0

        await h.poll_at(NOW)
        assert len(_failure_notices(h)) == 1

    async def test_r3_unknown_value_invalid_file(self, tmp_path, caplog):
        """AC5-r3: on_failure: maybe — invalid via the FR40 path:
        one ERROR, one invalid-file notice, never run."""
        h = Harness(tmp_path, invalid_notice_channel_id="99")
        before = h.write("maybe", [
            "cron: \"0 7 * * *\"",
            "type: command",
            f"command: \"printf x >> {h.marker('maybe')}\"",
            "platform: discord",
            "channel: \"100\"",
            "on_failure: maybe",
            f"next_run_at: \"{PAST_DUE}\"",
        ]).read_bytes()

        with caplog.at_level(logging.INFO):
            await h.poll_at(NOW)
            await h.poll_at(NOW + timedelta(seconds=30))

        # Never ran.
        assert h.fired("maybe") == 0
        # File untouched.
        assert (h.dir / "maybe.md").read_bytes() == before
        # One ERROR log for the invalid file.
        errs = [
            r for r in caplog.records
            if r.levelno == logging.ERROR
            and r.name == "spctr.schedules.engine"
            and "file=maybe.md" in r.getMessage()
        ]
        assert len(errs) == 1
        assert "on_failure" in errs[0].getMessage()
        # One invalid-file notice (to the fallback channel 99).
        invalid_notices = [c for _d, c in h.sent if "maybe.md" in c]
        assert len(invalid_notices) == 1
        # No failure notice (the file never ran); the FR40 invalid-file
        # notice is a different post and stays provable above.
        assert [c for c in _failure_notices(h) if "maybe.md" not in c] == []


class TestAC6Cooldown:
    """FR 55: per-schedule cooldown ledger in engine memory; re-post on
    reason change; suppression never writes to the file."""

    async def test_r1_same_reason_within_cooldown_suppressed(self, tmp_path):
        """AC6-r1: two consecutive failures, same {error}, within cooldown
        — first posts, second suppressed; both recorded in the file."""
        h = Harness(tmp_path, failure_notice_cooldown_seconds=3600.0)
        h.failing_command_file("rep", cron="* * * * *",
                               next_run_at=PAST_DUE)

        await h.poll_at(NOW)                      # occurrence 1: posts
        # Occurrence 1 recorded in the file before the second poll.
        first = (h.dir / "rep.md").read_text(encoding="utf-8")
        assert "last_status: failed" in first
        assert NOW.isoformat() in first

        await h.poll_at(NOW + timedelta(minutes=1))  # occurrence 2: suppressed

        notices = _failure_notices(h)
        assert len(notices) == 1
        row = h.store.get("rep")
        assert row.last_status == "failed"
        # Both occurrences recorded (last_run_at is the second one).
        assert row.last_run_at == NOW + timedelta(minutes=1)
        assert "last_run_at" in (h.dir / "rep.md").read_text(encoding="utf-8")

    async def test_r2_reason_change_posts_immediately(self, tmp_path):
        """AC6-r2: a different {error} string while the cooldown is running
        posts immediately.  Also proves the same-reason case is suppressed
        (otherwise 'posts immediately' proves nothing)."""
        h = Harness(tmp_path, failure_notice_cooldown_seconds=3600.0)
        path = h.failing_command_file("chg", cron="* * * * *",
                                      next_run_at=PAST_DUE)

        await h.poll_at(NOW)  # "boom" posts
        # Same reason within cooldown: suppressed (new FR 55 behavior).
        await h.poll_at(NOW + timedelta(minutes=1))
        assert len(_failure_notices(h)) == 1

        _replace_line(path, "echo boom >&2", "echo different >&2")
        await h.poll_at(NOW + timedelta(minutes=2))  # new reason: posts

        notices = _failure_notices(h)
        assert len(notices) == 2
        assert "boom" in notices[0]
        assert "different" in notices[1]

    async def test_r3_same_reason_after_cooldown_posts_again(self, tmp_path):
        """AC6-r3: same failure string again after the injected clock passes
        the cooldown — posts again."""
        h = Harness(tmp_path, failure_notice_cooldown_seconds=60.0)
        h.failing_command_file("cool", cron="* * * * *",
                               next_run_at=PAST_DUE)

        await h.poll_at(NOW)                                   # posts
        await h.poll_at(NOW + timedelta(seconds=30))           # suppressed
        await h.poll_at(NOW + timedelta(seconds=90))           # cooldown passed: posts

        notices = _failure_notices(h)
        assert len(notices) == 2

    async def test_r4_no_ledger_state_in_file(self, tmp_path):
        """AC6-r4: after suppressions the schedule file carries no ledger
        state — only last_status/last_error as runtime keys.  Also proves
        suppression actually happened (otherwise the test is vacuous)."""
        h = Harness(tmp_path, failure_notice_cooldown_seconds=3600.0)
        h.failing_command_file("ledger", cron="* * * * *",
                               next_run_at=PAST_DUE)

        await h.poll_at(NOW)
        await h.poll_at(NOW + timedelta(minutes=1))
        await h.poll_at(NOW + timedelta(minutes=2))

        # Suppression actually happened: only the first occurrence posted.
        assert len(_failure_notices(h)) == 1

        text = (h.dir / "ledger.md").read_text(encoding="utf-8")
        # Only the standard runtime keys; no notified/cooldown/ledger key.
        for forbidden in ("notified", "cooldown", "ledger", "last_notified"):
            assert forbidden not in text
        assert "last_status: failed" in text
        assert "last_error:" in text

    async def test_zero_cooldown_posts_every_time(self, tmp_path):
        """AC2-r4: failure_notice_cooldown_seconds: 0 — every occurrence
        posts (no cooldown), still reason-change aware."""
        h = Harness(tmp_path, failure_notice_cooldown_seconds=0.0)
        h.failing_command_file("zero", cron="* * * * *",
                               next_run_at=PAST_DUE)

        # cron '* * * * *': polls at NOW/+30s/+60s cross only two minute
        # boundaries (the first-sight fire at NOW and the 12:01 fire), so a
        # fourth poll at NOW+2min is needed to see the third occurrence.
        await h.poll_at(NOW)
        await h.poll_at(NOW + timedelta(seconds=30))
        await h.poll_at(NOW + timedelta(seconds=60))
        await h.poll_at(NOW + timedelta(minutes=2))

        notices = _failure_notices(h)
        assert len(notices) == 3


class TestAC7BestEffort:
    """FR 56: a failure-notice post that raises is logged with traceback,
    never stops the poll, never prevents the advance, leaves the schedule
    active and due at its next occurrence."""

    async def test_r1_send_raises_on_failure_notice(self, tmp_path, caplog):
        """AC7-r1: fake send raises on the failure notice — logged with
        traceback; poll continues; schedule active and due next occurrence.

        The failure is an escaped payload (corrupt ``payload`` JSON, no
        result object), so the notice can only come from the new FR 51/52
        seam: the base engine posts nothing on that path, which keeps
        this test red against the unimplemented base for the row's
        reason.  (The reported-failure path already catches send
        exceptions on the base, so it cannot prove FR 56.)
        """
        h = Harness(tmp_path)
        h.failing_command_file("best", cron="* * * * *",
                               next_run_at=PAST_DUE)
        h.command_file("sibling", f"next_run_at: \"{PAST_DUE}\"",
                       cron="* * * * *")  # healthy sibling, due now

        attempts = 0

        async def failing_send(row, content):
            nonlocal attempts
            if content.startswith("⚠️"):
                attempts += 1
                raise RuntimeError("post failed")
            h.sent.append((row.dest_channel_id, content))
            h.topics.append(row.topic)

        h.engine._send = failing_send

        # Corrupt the payload at the store seam: json.loads raises inside
        # _execute_untracked, before any result exists.
        with h.patch_row_once("best", payload="{not json"):
            with caplog.at_level(logging.INFO):
                await h.poll_at(NOW)

        assert attempts == 1
        # Logged with a traceback (exc_info present).
        errs = [
            r for r in caplog.records
            if r.levelno == logging.ERROR
            and r.exc_info is not None
        ]
        assert any("post failed" in str(r.exc_info[1]) for r in errs)
        # The sibling still fired — the poll continued.
        assert h.fired("sibling") == 1
        # The failing schedule advanced and stays active.
        row = h.store.get("best")
        assert row.last_status == "failed"
        assert row.status == "active"
        assert row.next_run_at > NOW
        # It is due again at its next occurrence.
        assert h.store.due(NOW + timedelta(minutes=1), "discord")


class TestAC7LedgerSurvivesSuccess:
    """FR 55/FR 50: a success after a suppressed failure posts as today and
    the ledger entry is retained for reason-change comparison."""

    async def test_r2_success_after_suppressed_failure(self, tmp_path):
        """AC7-r2: successful occurrence after a suppressed failure posts
        as today; no failure notice; ledger retained for reason-change."""
        h = Harness(tmp_path, failure_notice_cooldown_seconds=3600.0)
        path = h.failing_command_file("flip", cron="* * * * *",
                                      next_run_at=PAST_DUE)

        await h.poll_at(NOW)  # failure: posts
        await h.poll_at(NOW + timedelta(minutes=1))  # same failure: suppressed

        # Now the payload succeeds.
        _replace_line(path, "echo boom >&2; exit 3", "echo ok")
        await h.poll_at(NOW + timedelta(minutes=2))

        # The success posted nothing itself (command success has no result
        # post); no failure notice was posted for it.
        assert len(_failure_notices(h)) == 1
        row = h.store.get("flip")
        assert row.last_status == "ok"

        # The ledger entry survived the success: a failure with the SAME
        # reason "boom" while the cooldown is still running is suppressed
        # (an implementation that dropped the ledger on success would
        # post here).
        _replace_line(path, "echo ok", "echo boom >&2; exit 3")
        await h.poll_at(NOW + timedelta(minutes=3))
        assert len(_failure_notices(h)) == 1
        row = h.store.get("flip")
        assert row.last_status == "failed"

        # A new failure with a DIFFERENT reason posts immediately even
        # though the cooldown is running.
        _replace_line(path, "echo boom >&2", "echo brandnew >&2")
        await h.poll_at(NOW + timedelta(minutes=4))
        notices = _failure_notices(h)
        assert len(notices) == 2
        assert "brandnew" in notices[1]


# ---------------------------------------------------------------------------
# spc-1205 (AC2-r1 / AC39a): the engine forwards the poll's `now` into
# claim_async so the store's due-ness guard is live on the engine path.
# ---------------------------------------------------------------------------

class TestClaimNowForwarding:
    async def test_poll_passes_its_now_to_claim_async(self, tmp_path):
        """AC2-r1: _poll_once drives claim_async with the poll clock's now.

        One due row (past next_run_at, first seen) and one future row
        (next_run_at after the poll clock).  The wrapped claim_async
        records the `now` keyword it receives: the due row must be
        claimed and executed with now == the poll clock's value, and the
        future row must never be claimed, its next_run_at untouched.
        Red on base: base claim_async takes no `now` parameter and the
        engine forwards none.
        """
        h = Harness(tmp_path)
        h.command_file("due", PAST, cron="* * * * *")
        future_at = datetime(2026, 10, 20, 13, 0, 0, tzinfo=UTC)
        h.command_file(
            "future", f'next_run_at: "{future_at.isoformat()}"', cron="* * * * *"
        )
        future_path = h.dir / "future.md"
        future_before = future_path.read_bytes()

        recorded: list[tuple[str, object]] = []
        original_claim_async = h.store.claim_async

        async def recording_claim_async(schedule_id, platform=None, **kwargs):
            recorded.append((schedule_id, kwargs.get("now")))
            return await original_claim_async(schedule_id, platform, **kwargs)

        h.store.claim_async = recording_claim_async

        await h.poll_at(NOW)

        # The poll's now reached claim_async for the due row.
        assert ("due", NOW) in recorded
        assert all(now == NOW for _sid, now in recorded)
        assert h.fired("due") == 1
        row = h.store.get("due")
        assert row.last_run_at == NOW and row.last_status == "ok"

        # The future row was never claimed: no claim attempt, no marker,
        # and its file (next_run_at still in the future) is untouched.
        assert [sid for sid, _now in recorded if sid == "future"] == []
        assert h.fired("future") == 0
        assert future_path.read_bytes() == future_before
        assert h.store.get("future").next_run_at == future_at

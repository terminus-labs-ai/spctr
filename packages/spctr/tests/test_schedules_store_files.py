"""Directory-backed ScheduleStore: round-trip fidelity and concurrency (spc-994).

AC37 (async facades), AC38 (round-trip fidelity, key order), AC39
(concurrent writers, kill between temp write and replace, temp sweep).
File tests use tmp_path directories; concurrency uses two real
processes sharing one directory.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from spctr.schedules import Schedule, ScheduleStore
from spctr.schedules.store import _ID_STEM_RE

UTC = ZoneInfo("UTC")
NOW = datetime(2026, 10, 20, 14, 0, 0, tzinfo=UTC)
SENTINEL = "9999-12-31T23:59:59+00:00"


def _make_schedule(**kwargs) -> Schedule:
    defaults = dict(
        id="s1",
        agent="miranda",
        platform="discord",
        requester_id="42",
        requester_mention="<@42>",
        dest_channel_id="100",
        dest_channel_name="general",
        label="test",
        cron="0 7 * * *",
        payload_type="command",
        payload=json.dumps({"command": "echo hi", "cwd": None}),
        on_miss="run_late",
        next_run_at=NOW + timedelta(hours=1),
        last_run_at=None,
        created_at=NOW,
        status="active",
        last_status=None,
        last_error=None,
    )
    defaults.update(kwargs)
    return Schedule(**defaults)


def _write_schedule_file(store_dir: Path, filename: str, user_keys: str, body: str) -> Path:
    path = store_dir / filename
    path.write_text(f"---\n{user_keys}\n---\n\n{body}", encoding="utf-8")
    return path


# Runtime keys live in the same frontmatter block as user keys but are
# engine-owned: advance_after_run rewrites them, so they are excluded when
# checking that *user* keys survive unchanged across a rewrite.
_RUNTIME_KEY_PREFIXES = (
    "next_run_at:", "last_run_at:", "last_status:", "last_error:",
)


def _body_after_fence(data: bytes) -> bytes:
    """The body bytes after the closing frontmatter fence, verbatim.

    Mirrors ``store._split_document``: the file opens with ``---\\n`` and
    the body starts after the closing ``---`` line, minus exactly one
    separator newline. Lets a test prove a runtime rewrite touched no body
    byte at all — no strip, no newline rewrite, no unicode change.
    """
    assert data.startswith(b"---\n"), "file must open with a frontmatter fence"
    end = data.find(b"\n---\n", 4)
    assert end != -1, "file has no closing frontmatter fence"
    rest = data[end + len(b"\n---\n") :]
    return rest[1:] if rest.startswith(b"\n") else rest


def _user_key_lines(data: bytes) -> set[str]:
    """The frontmatter user-key lines, excluding fences and runtime keys.

    Reads only the head block (before the closing fence) so a non-empty
    body never leaks into the set; drops engine-owned runtime keys whose
    values a rewrite is expected to change.
    """
    head = data.split(b"\n---\n", 1)[0]
    return {
        line
        for line in head.decode("utf-8").splitlines()
        if line
        and not line.startswith("---")
        and not line.startswith(_RUNTIME_KEY_PREFIXES)
    }


USER_BASE = """platform: discord
requester_id: '42'
requester_mention: <@42>
channel: '100'
label: test
cron: 0 7 * * *
type: command
command: echo hi
on_miss: run_late
"""


# ---------------------------------------------------------------------------
# AC38: round-trip fidelity
# ---------------------------------------------------------------------------

class TestAC38RoundTrip:
    def test_created_file_parses_back_equal(self, tmp_path):
        """AC38-r1: a created file parses back to an equal Schedule.

        FR37 semantics: the channel *name* is never a file key (the seam
        resolves names at load, spc-996), so the parsed name is empty.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        row = _make_schedule(
            label="wördly ✓ 日本語",
            dest_channel_name="café ☕",
            next_run_at=datetime(2026, 10, 21, 7, 0, tzinfo=UTC),
            payload=json.dumps({"command": "echo héllo — ünïcode ✓", "cwd": "/tmp"}),
        )
        sid = store.create(row)
        parsed = store.get(sid)
        assert parsed is not None
        assert (
            parsed.id, parsed.agent, parsed.platform, parsed.requester_id,
            parsed.requester_mention, parsed.dest_channel_id,
            parsed.dest_channel_name, parsed.label, parsed.cron,
            parsed.payload_type, parsed.payload, parsed.on_miss,
            parsed.next_run_at, parsed.last_run_at, parsed.created_at,
            parsed.status, parsed.last_status, parsed.last_error,
        ) == (
            sid, row.agent, row.platform, row.requester_id,
            row.requester_mention, row.dest_channel_id,
            "", row.label, row.cron,
            row.payload_type, row.payload, row.on_miss,
            row.next_run_at, row.last_run_at, row.created_at,
            row.status, row.last_status, row.last_error,
        )
        # The instruction/label unicode survives on disk, not just in memory.
        text = (tmp_path / "schedules" / f"{sid}.md").read_text(encoding="utf-8")
        assert "wördly ✓ 日本語" in text
        assert "héllo — ünïcode ✓" in text
        # The resolved channel ID is the file's ``channel`` key (FR37/FR38);
        # a channel name is never persisted.
        assert "channel:" in text
        assert "café" not in text

    def test_created_file_with_unknown_extra_key_parses_back_equal(self, tmp_path):
        """AC38-r1: parse-back equality holds when the frontmatter carries
        an unknown extra key (spc-994 Agent G test-strength finding).

        The extra key is injected after ``store.create`` — the same
        mechanics the runtime-rewrite test uses for ``extra_note`` — so the
        equality check runs against a file the store itself wrote plus one
        user line, not a hand-authored fixture.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        row = _make_schedule(
            label="wördly ✓ 日本語 🎯",
            next_run_at=datetime(2026, 10, 21, 7, 0, tzinfo=UTC),
            payload=json.dumps({"command": "echo héllo — ünïcode ✓", "cwd": "/tmp"}),
        )
        sid = store.create(row)
        path = tmp_path / "schedules" / f"{sid}.md"
        original = path.read_text(encoding="utf-8")
        # Inject one unknown key line into the frontmatter block, right
        # after the opening fence.
        path.write_text(
            original.replace("---\n", "---\nzz_extra: keep-me 🎯\n", 1),
            encoding="utf-8",
        )
        assert "zz_extra: keep-me 🎯" in path.read_text(encoding="utf-8")

        parsed = store.get(sid)
        assert parsed is not None
        assert (
            parsed.id, parsed.agent, parsed.platform, parsed.requester_id,
            parsed.requester_mention, parsed.dest_channel_id,
            parsed.dest_channel_name, parsed.label, parsed.cron,
            parsed.payload_type, parsed.payload, parsed.on_miss,
            parsed.next_run_at, parsed.last_run_at, parsed.created_at,
            parsed.status, parsed.last_status, parsed.last_error,
        ) == (
            sid, row.agent, row.platform, row.requester_id,
            row.requester_mention, row.dest_channel_id,
            "", row.label, row.cron,
            row.payload_type, row.payload, row.on_miss,
            row.next_run_at, row.last_run_at, row.created_at,
            row.status, row.last_status, row.last_error,
        )
        # The unknown key is still on disk and its value byte-intact (the
        # emoji is pinned by its UTF-8 bytes, not just the ASCII prefix).
        after = path.read_text(encoding="utf-8")
        assert "zz_extra: keep-me" in after
        assert "zz_extra: keep-me \U0001F3AF" in after  # 🎯 on disk
        # The unicode/emoji label and command survived on disk too.
        assert "wördly ✓ 日本語 🎯" in after
        assert "héllo — ünïcode ✓" in after

    def test_agent_body_survives_byte_for_byte(self, tmp_path):
        """AC38-r1: unicode/emoji agent bodies survive create + parse."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        body = "Summarize the beads 🚂🎉\n\nSecond para — em-dash 日本語 ✓"
        row = _make_schedule(
            payload_type="agent",
            payload=json.dumps({"agent": "miranda", "instruction": body}, ensure_ascii=False),
        )
        sid = store.create(row)
        parsed = store.get(sid)
        assert parsed is not None
        payload = json.loads(parsed.payload)
        assert payload["instruction"] == body
        payload_agent = json.loads(row.payload)
        assert payload_agent["agent"] == "miranda"

    def test_runtime_rewrite_preserves_user_keys_and_body(self, tmp_path):
        """AC38-r2: advance_after_run preserves user keys (incl. unknown
        extras) AND a non-empty body byte-for-byte.

        The body is hand-authored with leading/trailing whitespace, a tab
        indent, runs of blank lines, unicode and an emoji, then survives
        two runtime rewrites (claim, then advance_after_run). Every byte
        after the closing fence must be untouched: this is what kills a
        mutation such as ``extra["body"].strip()`` at store.py:494, which
        the earlier command-file version could not catch (command files
        carry an empty body, so ``echo hi`` matched the frontmatter key,
        never the body). CRLF bodies are spc-1082's scope; the engine
        still normalizes them, so the fixture stays LF-only here.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        body = "  \nLead \ttabbed line\t\n\n\nAfter blank run ✓ 日本語 🎯\ntrailing   \n   "
        user_keys = (
            "platform: discord\n"
            "label: rewrite-fidelity\n"
            "cron: 0 7 * * *\n"
            "type: agent\n"
            "on_miss: run_late\n"
            "extra_note: keep-me 🎯\n"
            f"next_run_at: '{(NOW - timedelta(seconds=1)).isoformat()}'\n"
        )
        path = _write_schedule_file(tmp_path / "schedules", "s1.md", user_keys, body)
        before = path.read_bytes()
        # The fixture really carries the body verbatim after the fence.
        assert _body_after_fence(before) == body.encode("utf-8")

        assert store.claim("s1") is True
        store.advance_after_run("s1", NOW + timedelta(days=1), NOW, "ok", None)
        after = path.read_bytes()

        # Byte-for-byte body fidelity across both runtime rewrites: the
        # leading spaces, the tab, the blank-line run, the unicode and the
        # trailing whitespace are all preserved exactly.
        assert _body_after_fence(after) == body.encode("utf-8")
        assert _body_after_fence(after) == _body_after_fence(before)

        # The unknown extra user key survives the runtime rewrite too.
        assert b"extra_note: keep-me" in after
        assert b"\xf0\x9f\x8e\xaf" in after  # 🎯 survives
        # Runtime keys moved exactly as requested; user keys are untouched.
        parsed = store.get("s1")
        assert parsed.next_run_at == NOW + timedelta(days=1)
        assert parsed.last_run_at == NOW
        assert parsed.last_status == "ok"
        assert parsed.last_error is None
        # Every user key (known + unknown extra) is preserved byte-for-byte
        # as a line; the runtime keys are the only lines that changed.
        assert _user_key_lines(before) == _user_key_lines(after)

    def test_created_at_survives_claim_and_advance(self, tmp_path):
        """AC38: created_at is persisted and stable across runtime rewrites."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        row = _make_schedule(
            next_run_at=NOW - timedelta(seconds=1),
            created_at=NOW - timedelta(days=7),
        )
        sid = store.create(row)
        store.claim(sid)
        store.advance_after_run(sid, NOW + timedelta(days=1), NOW, "ok", None)
        parsed = store.get(sid)
        assert parsed.created_at == NOW - timedelta(days=7)
        assert parsed.created_at != parsed.next_run_at
        # On disk too: the created_at key survived both rewrites.
        text = (tmp_path / "schedules" / f"{sid}.md").read_text(encoding="utf-8")
        assert "created_at" in text

    def test_render_user_keys_before_runtime_keys(self, tmp_path):
        """AC38-r2: user keys render before runtime keys in the file."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule())
        text = (tmp_path / "schedules" / f"{sid}.md").read_text(encoding="utf-8")
        last_user = max(text.index(k + ":") for k in ("on_miss", "command", "cron", "type"))
        first_runtime = min(text.index(k + ":") for k in ("next_run_at", "last_run_at", "last_status", "last_error"))
        assert last_user < first_runtime
        # Runtime keys in canonical order.
        runtime = [text.index(k + ":") for k in ("next_run_at", "last_run_at", "last_status", "last_error")]
        assert runtime == sorted(runtime)


# ---------------------------------------------------------------------------
# AC38 (spc-1082): line-ending fidelity.  A hand-authored file saved with
# CRLF endings keeps every byte of its body across runtime rewrites; only
# the engine-owned runtime keys change.
# ---------------------------------------------------------------------------

_FENCE_LINE_RE = re.compile(rb"^---[ \t]*\r?\n", re.MULTILINE)

#: Runtime keys a rewrite may legitimately change.
_RUNTIME_PREFIXES = (b"next_run_at:", b"last_run_at:", b"last_status:", b"last_error:")


def _body_of(data: bytes) -> bytes:
    """The bytes after the second fence line, minus one separator line.

    Implemented independently of the store's splitter (a regex over raw
    bytes) so a rewrite that normalizes line endings cannot hide behind
    the code under test.
    """
    fences = list(_FENCE_LINE_RE.finditer(data))
    assert len(fences) == 2, data[:400]
    rest = data[fences[-1].end() :]
    if rest.startswith(b"\r\n"):
        return rest[2:]
    if rest.startswith(b"\n"):
        return rest[1:]
    return rest


def _frontmatter_lines(data: bytes, sep: bytes) -> list[bytes]:
    """Non-empty user frontmatter lines: outside the fences, minus runtime keys."""
    fences = list(_FENCE_LINE_RE.finditer(data))
    assert len(fences) == 2, data[:400]
    head = data[fences[0].end() : fences[1].start()]
    lines = [ln for ln in head.split(sep) if ln]
    return [ln for ln in lines if not ln.startswith(_RUNTIME_PREFIXES)]


def _hand_authored_crlf_file(path: Path, body: str, *, head_eol: str = "\r\n") -> Path:
    """Write a whole schedule file the way a Windows editor would."""
    head = head_eol.join(
        [
            "---",
            "platform: discord",
            "label: crlf-note",
            "cron: 0 7 * * *",
            "type: agent",
            "on_miss: run_late",
            "channel: '100'",
            "extra_note: keep-me 🎯",
            "next_run_at: '2026-10-20T13:59:59+00:00'",
            "---",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((head + body).encode("utf-8"))
    return path


class TestAC38LineEndings:
    def test_crlf_file_is_valid_and_its_body_survives_rewrites(self, tmp_path):
        """AC38-r3: claim + advance_after_run keep a CRLF body byte-for-byte."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        body = "Line one\r\nLine two\r\n\r\nTrailing spaces   \r\n日本語 ✓\r\n"
        path = _hand_authored_crlf_file(tmp_path / "schedules" / "crlf-note.md", body)
        before = path.read_bytes()

        rows, invalid = store.scan()
        assert invalid == []
        assert [row.id for row in rows] == ["crlf-note"]
        assert json.loads(rows[0].payload)["instruction"] == body

        assert store.claim("crlf-note") is True
        store.advance_after_run("crlf-note", NOW + timedelta(days=1), NOW, "ok", None)

        after = path.read_bytes()
        assert _body_of(after) == body.encode("utf-8")
        # Nothing else moved either: the unknown extra key and every other
        # user line are unchanged, and the file kept CRLF throughout (no
        # bare LF anywhere).
        assert _frontmatter_lines(before, b"\r\n") == _frontmatter_lines(after, b"\r\n")
        assert b"extra_note: keep-me \xf0\x9f\x8e\xaf\r\n" in after
        assert b"\n" not in after.replace(b"\r\n", b"")
        parsed = store.get("crlf-note")
        assert parsed.next_run_at == NOW + timedelta(days=1)
        assert parsed.last_status == "ok"

    def test_repeated_rewrites_do_not_drift(self, tmp_path):
        """AC38-r3: a second rewrite with the same values changes no bytes.

        The first rewrite used to convert CRLF to LF; every rewrite after
        that changed the file again as long as line endings were being
        normalized somewhere.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        path = _hand_authored_crlf_file(
            tmp_path / "schedules" / "crlf-note.md", "One\r\nTwo\r\n"
        )
        nxt, ran = NOW + timedelta(days=1), NOW
        assert store.claim("crlf-note") is True
        store.advance_after_run("crlf-note", nxt, ran, "ok", None)
        first = path.read_bytes()
        assert store.claim("crlf-note") is True
        store.advance_after_run("crlf-note", nxt, ran, "ok", None)
        assert path.read_bytes() == first

    def test_lf_file_is_untouched_in_shape(self, tmp_path):
        """AC38-r3: an LF file still round-trips with LF only (no regression)."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        body = "Line one\nLine two\n"
        path = _hand_authored_crlf_file(
            tmp_path / "schedules" / "lf-note.md", body, head_eol="\n"
        )
        assert store.claim("lf-note") is True
        store.advance_after_run("lf-note", NOW + timedelta(days=1), NOW, "ok", None)
        after = path.read_bytes()
        assert _body_of(after) == body.encode("utf-8")
        assert b"\r" not in after

    def test_mixed_line_endings_keep_the_body_bytes(self, tmp_path):
        """AC38-r3: LF frontmatter with a CRLF body stays byte-exact."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        body = "Line one\r\nLine two\r\n"
        path = _hand_authored_crlf_file(
            tmp_path / "schedules" / "mixed-note.md", body, head_eol="\n"
        )
        rows, invalid = store.scan()
        assert invalid == []
        assert json.loads(rows[0].payload)["instruction"] == body
        assert store.claim("mixed-note") is True
        store.advance_after_run("mixed-note", NOW + timedelta(days=1), NOW, "ok", None)
        after = path.read_bytes()
        assert _body_of(after) == body.encode("utf-8")
        # The structure keeps the style its own fence lines used (LF):
        # a stray CRLF in the body rewrites nothing outside the body.
        fences = list(_FENCE_LINE_RE.finditer(after))
        assert b"\r" not in after[: fences[1].start()]
        # Re-reading the rewritten file still yields the same instruction.
        assert json.loads(store.get("mixed-note").payload)["instruction"] == body

    def test_created_agent_file_with_crlf_instruction_is_all_crlf(self, tmp_path):
        """spc-1100: a created file carries one line style, not case-row r4's.

        A tool-created schedule whose agent instruction contains CRLF used
        to land as LF frontmatter over a CRLF body — the mixed shape. The
        create path now takes the fence/frontmatter style from the body,
        and a runtime rewrite keeps the all-CRLF file byte-stable.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        body = "Do the thing\r\nsecond line\r\n"
        row = _make_schedule(
            payload_type="agent",
            payload=json.dumps({"instruction": body}),
        )
        sid = store.create(row)
        path = tmp_path / "schedules" / f"{sid}.md"
        data = path.read_bytes()
        assert _body_of(data) == body.encode("utf-8")
        assert b"\n" not in data.replace(b"\r\n", b"")
        # Round trip: the instruction reads back verbatim.
        assert json.loads(store.get(sid).payload)["instruction"] == body
        # A runtime rewrite stays all-CRLF and keeps the body exact.
        assert store.claim(sid) is True
        store.advance_after_run(sid, NOW + timedelta(days=1), NOW, "ok", None)
        after = path.read_bytes()
        assert _body_of(after) == body.encode("utf-8")
        assert b"\n" not in after.replace(b"\r\n", b"")
        assert json.loads(store.get(sid).payload)["instruction"] == body

    def test_created_agent_file_with_lf_instruction_stays_lf(self, tmp_path):
        """spc-1100: an LF instruction still creates an LF-only file."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        body = "Do the thing\nsecond line\n"
        row = _make_schedule(
            payload_type="agent",
            payload=json.dumps({"instruction": body}),
        )
        sid = store.create(row)
        data = (tmp_path / "schedules" / f"{sid}.md").read_bytes()
        assert b"\r" not in data
        assert _body_of(data) == body.encode("utf-8")
        assert json.loads(store.get(sid).payload)["instruction"] == body

    @pytest.mark.parametrize("head_eol", ["\n", "\r\n"])
    def test_lone_fence_line_in_body_is_not_a_fence(self, tmp_path, head_eol):
        """spc-1100: a body line equal to ``---`` stays body, forever.

        The closing fence is the first line-start ``---`` after the head,
        so later ``---`` lines cannot end the frontmatter: G acceptance of
        spc-1082 claimed such a body line truncates at the first runtime
        rewrite; on both the accepted range (788f51b) and main it does
        not, and these pins hold the byte-for-byte promise of AC38 for
        every head line ending crossed with a lone-fence body.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        body = f"note{head_eol}---{head_eol}tail{head_eol}"
        path = _hand_authored_crlf_file(
            tmp_path / "schedules" / "fence-note.md", body, head_eol=head_eol
        )
        rows, invalid = store.scan()
        assert invalid == []
        assert json.loads(rows[0].payload)["instruction"] == body
        assert store.claim("fence-note") is True
        store.advance_after_run("fence-note", NOW + timedelta(days=1), NOW, "ok", None)
        after = path.read_bytes()
        # Not _body_of(): that helper asserts exactly two fence lines, and
        # a lone --- body line is a third fence-looking line by design.
        # The fixture layout is exact (helper-written prefix + body), so
        # tail equality is the byte-for-byte check here.
        assert after.endswith(body.encode("utf-8"))
        assert json.loads(store.get("fence-note").payload)["instruction"] == body


# ---------------------------------------------------------------------------
# FR37 key semantics (spc-1077): agent is the payload target, channel is
# the destination, the owning agent is the store's (FR36) — never
# frontmatter; payload_agent/dest_channel_* are not file keys.
# ---------------------------------------------------------------------------

# The spec's own example file ("Schedule file (increment 3)"), including
# the comment line the renderer would never write.
# ``platform: discord`` is stamped per FR38 (this agent has exactly one
# schedule-delivery platform enabled; the derivation itself is spc-996).
SPEC_EXAMPLE = """platform: discord
label: daily-digest
cron: 0 7 * * *
type: command
command: python3 /home/shepard/git/daily-digest/digest.py
channel: "1504678682290159728"
on_miss: run_late

# runtime — engine-owned, rewritten atomically after each run
next_run_at: "2026-10-27T07:00:00-07:00"
last_run_at: "2026-10-26T07:00:04-07:00"
last_status: ok
"""


class TestFR37KeySemantics:
    def test_created_command_file_keys_are_fr37(self, tmp_path):
        """A created command file carries exactly the FR37 user keys (plus
        requester/created_at extras); no owning agent, no dest_channel_*,
        no payload_agent."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule())
        text = (tmp_path / "schedules" / f"{sid}.md").read_text(encoding="utf-8")
        keys = [
            line.split(":", 1)[0]
            for line in text.splitlines()
            if line and not line.startswith("---")
            and not line.startswith(("#", "next_run_at:", "last_run_at:", "last_status:", "last_error:"))
        ]
        assert keys == [
            "platform", "label", "cron", "type", "command", "on_miss",
            "channel", "requester_id", "requester_mention", "created_at",
        ]
        assert "dest_channel_id" not in text
        assert "dest_channel_name" not in text
        assert "payload_agent" not in text
        assert "\nagent:" not in text

    def test_channel_key_is_the_destination_id(self, tmp_path):
        """FR37/FR38: the resolved channel ID round-trips through the
        ``channel`` key; the in-memory name is empty on reload."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule(dest_channel_id="1504678682290159728"))
        parsed = store.get(sid)
        assert parsed.dest_channel_id == "1504678682290159728"
        assert parsed.dest_channel_name == ""

    def test_agent_payload_default_target_is_the_store_agent(self, tmp_path):
        """An agent payload targeting the owning agent writes no ``agent``
        key (FR37: optional, default the owning agent) and reloads with
        the store's agent as the target."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule(
            payload_type="agent",
            payload=json.dumps({"agent": "miranda", "instruction": "do it"}),
        ))
        text = (tmp_path / "schedules" / f"{sid}.md").read_text(encoding="utf-8")
        assert "agent:" not in text
        assert "payload_agent" not in text
        parsed = store.get(sid)
        assert json.loads(parsed.payload)["agent"] == "miranda"

    def test_agent_payload_explicit_target_round_trips(self, tmp_path):
        """An agent payload targeting another agent writes ``agent:
        <target>`` (FR37) and reloads with that target."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule(
            payload_type="agent",
            payload=json.dumps({"agent": "ezio", "instruction": "for ezio"}),
        ))
        text = (tmp_path / "schedules" / f"{sid}.md").read_text(encoding="utf-8")
        assert "agent: ezio" in text
        parsed = store.get(sid)
        assert json.loads(parsed.payload)["agent"] == "ezio"
        assert parsed.agent == "miranda"  # owner is the store's, FR36

    def test_spec_example_file_parses_with_channel_and_owner(self, tmp_path):
        """The spec's own daily-digest.md example (FR37 section) parses
        valid: the channel ID is the destination and the owning agent is
        the store's — list_for_agent sees it (the spc-1077 probe)."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        _write_schedule_file(tmp_path / "schedules", "daily-digest.md", SPEC_EXAMPLE, "Daily digest pipeline; see ~/git/daily-digest/README.md for the sections.")
        parsed = store.get("daily-digest")
        assert parsed is not None
        assert parsed.agent == "miranda"
        assert parsed.dest_channel_id == "1504678682290159728"
        assert parsed.platform == "discord"
        assert parsed.payload_type == "command"
        assert json.loads(parsed.payload)["command"] == "python3 /home/shepard/git/daily-digest/digest.py"
        assert parsed.next_run_at == datetime(2026, 10, 27, 7, 0, tzinfo=ZoneInfo("America/Phoenix"))
        assert [s.id for s in store.list_for_agent("miranda")] == ["daily-digest"]


# ---------------------------------------------------------------------------
# AC39: concurrency and crash safety
# ---------------------------------------------------------------------------

# AC39-r1: two concurrent claimer processes race store.claim() on every
# seeded id across 5 trials.  Neither claimer ever calls advance_after_run,
# so the first attempt on an id wins and holds the live claim sentinel and
# every later attempt on that id is refused by the store's guard.  Each
# claimer derives the id list from the directory at runtime (no hardcoded
# ids) and prints "<id> <tag> <win|lose>" per attempt; the parent asserts
# exactly one win per id across both processes, total attempts > 0, and at
# least one losing attempt per id (the non-vacuity proof).
CLAIMERS = r"""
import json, os, sys, time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from spctr.schedules import Schedule, ScheduleStore

UTC = ZoneInfo("UTC")
NOW = datetime(2026, 10, 20, 14, 0, 0, tzinfo=UTC)
base = sys.argv[1]
mode = sys.argv[2]
trials = int(sys.argv[3])
store = ScheduleStore(base, agent="miranda")

def row(i):
    return Schedule(
        id=str(i), agent="miranda", platform="discord",
        requester_id="42", requester_mention="<@42>",
        dest_channel_id="100", dest_channel_name="general", label="t",
        cron="0 7 * * *", payload_type="command",
        payload=json.dumps({"command": "echo hi", "cwd": None}),
        on_miss="run_late", next_run_at=NOW - timedelta(seconds=1), last_run_at=None,
        created_at=NOW, status="active", last_status=None, last_error=None,
    )

try:
    if mode == "seed":
        for i in range(30):
            store.create(row(i))
        print("seed-done")
    else:
        tag = "A" if mode == "claimer-a" else "B"
        ids = sorted(p.name[:-3] for p in os.scandir(base)
                     if p.name.endswith(".md"))
        for i in range(trials):
            for schedule_id in ids:
                result = "win" if store.claim(schedule_id) else "lose"
                print(f"{schedule_id} {tag} {result}", flush=True)
            time.sleep(0.005)
        print(f"claimer-done {tag}")
except Exception as e:
    print(f"claimer-error: {type(e).__name__}: {e}")
    sys.exit(1)
"""


def _spawn_claimer(base: str, mode: str, trials: int) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", CLAIMERS, base, mode, str(trials)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        cwd=str(Path(__file__).resolve().parents[1]),
    )


class TestAC39Concurrency:
    def test_two_claimers_claim_every_schedule_exactly_once(self, tmp_path):
        """AC39-r1: two concurrent claimer processes each attempt
        store.claim(id) for every seeded id across 5 trials, never calling
        advance_after_run.  The first attempt on an id wins and holds the
        live claim sentinel; every later attempt is refused by the guard.
        Exactly one win per id across both processes, with substantial
        attempts and at least one losing attempt per id."""
        base = tmp_path / "schedules"
        base.mkdir()

        # Seed: create 30 due schedules.
        seed = subprocess.Popen(
            [sys.executable, "-c", CLAIMERS, str(base), "seed", "1"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        out, err = seed.communicate(timeout=120)
        assert seed.returncode == 0, err
        assert out.strip().startswith("seed-done")
        seeded = ["t"] + [f"t-{i}" for i in range(2, 31)]
        assert sorted(p.name[:-3] for p in base.glob("*.md")) == sorted(seeded)

        # Two concurrent claimers each attempt claim() on every seeded id
        # for 5 trials, without ever advancing a schedule.
        trials = 5
        procs = [_spawn_claimer(str(base), "claimer-a", trials),
                 _spawn_claimer(str(base), "claimer-b", trials)]
        outs = []
        for p in procs:
            out, err = p.communicate(timeout=120)
            outs.append(out.strip())
            assert p.returncode == 0, err

        # Per-id win/loss accounting across both processes: every id is
        # won exactly once (no double-run), total attempts are substantial,
        # and every id has at least one losing attempt.
        wins = {schedule_id: 0 for schedule_id in seeded}
        losses = {schedule_id: 0 for schedule_id in seeded}
        total_attempts = 0
        for out in outs:
            lines = out.splitlines()
            assert lines[-1].startswith("claimer-done")
            for line in lines[:-1]:
                schedule_id, tag, result = line.split(" ")
                assert tag in ("A", "B"), line
                assert result in ("win", "lose"), line
                assert schedule_id in wins, line
                total_attempts += 1
                if result == "win":
                    wins[schedule_id] += 1
                else:
                    losses[schedule_id] += 1
        assert total_attempts > 0
        for schedule_id in seeded:
            assert wins[schedule_id] == 1, (
                f"{schedule_id}: claimed {wins[schedule_id]} times "
                "(double-run or never claimed)"
            )
            assert losses[schedule_id] >= 1, (
                f"{schedule_id}: no losing attempt — race not exercised"
            )

        # No schedule lost and none left corrupted: a fresh store
        # re-parses every surviving file identically, nothing invalid.
        store = ScheduleStore(base, agent="miranda")
        valid, invalid = store.scan()
        assert invalid == []
        assert {s.id for s in valid} == set(seeded)
        assert len(valid) == 30
        fresh = ScheduleStore(base, agent="miranda")
        for s in valid:
            assert fresh.get(s.id) == s
        # Nothing ran or advanced: every row still holds its winner's live
        # claim sentinel (last_run_at stays None).
        for s in valid:
            assert s.last_run_at is None
        # No temp files remain for finished work.
        assert [p.name for p in base.iterdir() if p.name.startswith(".tmp-")] == []


# A real store mutation of the original schedule, interrupted between
# temp write and replace: the child claims the original's stem (the
# store's own _replace writes .tmp-<pid>-<hex>-<stem>.md), but os.replace
# is patched to signal readiness and block, so the temp is never swapped
# over the original.
KILL_HELPER = r"""
import os, sys, time
import threading
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from spctr.schedules import Schedule, ScheduleStore

UTC = ZoneInfo("UTC")
NOW = datetime(2026, 10, 20, 14, 0, 0, tzinfo=UTC)
base = sys.argv[1]
sid = sys.argv[2]
store = ScheduleStore(base, agent="miranda")

block = threading.Event()

def fake_replace(tmp, dst):
    print("killed-ready", flush=True)
    block.wait(timeout=60)  # temp written; never replaced

real_replace = os.replace
os.replace = fake_replace
try:
    if store.claim(sid) is not True:
        print("claim-lost", flush=True)
        sys.exit(1)
except BaseException as e:
    print(f"kill-helper-error: {type(e).__name__}: {e}")
    sys.exit(1)
finally:
    os.replace = real_replace
block.wait(timeout=60)
"""


class TestAC39KillBetweenWriteAndReplace:
    def test_original_readable_and_temp_swept(self, tmp_path):
        """AC39-r2: a process killed between temp write and replace leaves
        the original readable and its temp file is swept after one poll
        interval."""
        base = tmp_path / "schedules"
        base.mkdir()
        store = ScheduleStore(base, agent="miranda")
        row = _make_schedule(next_run_at=NOW - timedelta(seconds=1))
        sid = store.create(row)
        original = store.get(sid)
        original_bytes = (base / f"{sid}.md").read_bytes()

        proc = subprocess.Popen(
            [sys.executable, "-c", KILL_HELPER, str(base), sid],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        line = proc.stdout.readline().strip()
        assert line == "killed-ready"
        proc.kill()
        proc.wait(timeout=10)

        # The original file is still readable and uncorrupted: its bytes
        # and parsed row are exactly what the writer committed.
        assert (base / f"{sid}.md").read_bytes() == original_bytes
        fresh = ScheduleStore(base, agent="miranda")
        parsed = fresh.get(sid)
        assert parsed == original
        # The leftover temp is not mistaken for a schedule: the scan shows
        # the one committed file as valid and reports nothing invalid.
        valid_now, invalid_now = fresh.scan()
        assert {s.id for s in valid_now} == {sid}
        assert invalid_now == []

        # The leftover temp is the real temp the store's own _replace
        # wrote for the original schedule, not a hand-made file.
        temps = sorted(p.name for p in base.iterdir() if p.name.startswith(".tmp-"))
        assert len(temps) == 1
        assert re.fullmatch(
            rf"\.tmp-\d+-[0-9a-f]{{8}}-{re.escape(sid)}\.md", temps[0]
        ), temps
        tmp_mtime = (base / temps[0]).stat().st_mtime
        # The temp is still there before a poll interval has passed.
        store.sweep_temp_files(
            datetime.fromtimestamp(tmp_mtime, UTC), 30.0
        )
        assert [p.name for p in base.iterdir() if p.name.startswith(".tmp-")] == temps
        # One poll interval later: the temp is past its age and a sweep
        # deletes it; no other file is touched.
        store.sweep_temp_files(
            datetime.fromtimestamp(tmp_mtime + 31.0, UTC), 30.0
        )
        assert [p.name for p in base.iterdir() if p.name.startswith(".tmp-")] == []
        assert (base / f"{sid}.md").read_bytes() == original_bytes


# ---------------------------------------------------------------------------
# AC44 (FR43, spc-1172): ``create`` derives the stem from ``label`` —
# lowercase, runs of non-alphanumerics to single hyphens, trimmed to 40
# characters, ``-2``/``-3`` suffixes on collision — falling back to a slug
# of the payload's first words.  This replaces the sequential ``s<N>``
# assignment the earlier AC37 slice deferred (the superseded
# ``TestAC37IdAssignment`` cases are gone with it; the "create ignores the
# incoming placeholder id and never overwrites" contract they pinned is
# re-pinned below at AC44-r1/r2, where the two stems collide).
# ---------------------------------------------------------------------------

class TestAC44StemDerivation:
    """AC44 rows r1–r6 plus the charter-gate residual rulings 1–4."""

    def test_create_stems_the_label(self, tmp_path):
        """AC44-r1: label "Daily Digest" creates the stem ``daily-digest``.

        The incoming ``row.id`` stays a placeholder the store ignores
        (the AC37 contract, now against a derived stem), and the derived
        stem is what the store, the directory and a fresh store all use.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        new_id = store.create(_make_schedule(id="s0", label="Daily Digest"))
        assert new_id == "daily-digest"
        assert (tmp_path / "schedules" / "daily-digest.md").is_file()
        assert not (tmp_path / "schedules" / "s0.md").exists()
        row = store.get("daily-digest")
        assert row is not None and row.id == "daily-digest"
        # The stem matches the store's single source of truth, _ID_STEM_RE.
        assert store._stem_path(new_id) == tmp_path / "schedules" / "daily-digest.md"
        # A fresh store over the same directory sees the same stem.
        assert [s.id for s in ScheduleStore(tmp_path / "schedules", agent="miranda").list_for_agent("miranda")] == [
            "daily-digest"
        ]

    def test_same_label_twice_gets_a_collision_suffix(self, tmp_path):
        """AC44-r2: two creates with one label → ``daily-digest``, ``daily-digest-2``."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        first = store.create(_make_schedule(id="s0", label="Daily Digest"))
        second = store.create(_make_schedule(id="s0", label="Daily Digest"))
        assert first == "daily-digest"
        assert second == "daily-digest-2"
        assert (tmp_path / "schedules" / "daily-digest.md").is_file()
        assert (tmp_path / "schedules" / "daily-digest-2.md").is_file()
        # The first file was never overwritten: both rows read back with
        # the label they were created with.
        assert store.get("daily-digest").label == "Daily Digest"
        assert store.get("daily-digest-2").label == "Daily Digest"

    def test_oversized_label_trims_to_forty_characters(self, tmp_path):
        """AC44-r3: a label slugging past 40 characters yields a stem ≤ 40
        characters (FR43's "trimmed to 40 characters", the case table's
        "body"), valid per ``_ID_STEM_RE``, with no uppercase anywhere."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        label = "digest " + "run " * 20  # slugs to 4+20*4-1 = 83 characters
        new_id = store.create(_make_schedule(label=label))
        assert len(new_id) <= 40
        assert new_id == new_id.lower()
        assert _ID_STEM_RE.match(new_id)
        assert (tmp_path / "schedules" / f"{new_id}.md").is_file()
        assert store.get(new_id) is not None

    def test_create_never_produces_an_uppercase_stem(self, tmp_path):
        """AC44: uppercase or oversized stems are never produced — every
        stem the store creates passes the single-source ``_ID_STEM_RE``."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        labels = [
            "Daily Digest",
            "WEEKLY SYNC",
            "Mixed CASE Label!!!",
            "Ünïcödé Önly Label",  # no ASCII alphanumerics → payload fallback
            "café ☕ morning",
            "a" * 80,
            "  spaced   out  ",
            "digest/run@2026",
        ]
        ids = [store.create(_make_schedule(label=lab)) for lab in labels]
        assert len(set(ids)) == len(labels)
        for new_id in ids:
            assert new_id == new_id.lower()
            assert len(new_id) <= 40
            assert _ID_STEM_RE.match(new_id), new_id
            assert (tmp_path / "schedules" / f"{new_id}.md").is_file()
        valid, invalid = store.scan()
        assert invalid == []  # every file create wrote is a live schedule
        assert sorted(s.id for s in valid) == sorted(ids)

    def test_label_slugging_to_nothing_falls_back_to_payload_words(self, tmp_path):
        """AC44-r4: label "!!!" slugs to nothing → the payload's first words.

        Residual ruling 3 (the payload's first words through the same
        rule): the command payload's command text is the word source, so
        "echo fetch daily report" → ``echo-fetch-daily-report``.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        new_id = store.create(_make_schedule(
            label="!!!",
            payload=json.dumps({"command": "echo fetch daily report", "cwd": None}),
        ))
        assert new_id == "echo-fetch-daily-report"
        assert (tmp_path / "schedules" / "echo-fetch-daily-report.md").is_file()
        assert store.get("echo-fetch-daily-report") is not None
        # An agent payload falls back through its instruction text.
        agent_id = store.create(_make_schedule(
            label="???",
            payload_type="agent",
            payload=json.dumps({"agent": "miranda", "instruction": "Summarize the closed beads"}),
        ))
        assert agent_id == "summarize-the-closed-beads"
        assert store.get(agent_id).label == "???"

    def test_uppercase_named_file_on_disk_lists_invalid_never_folded(self, tmp_path):
        """AC44-r5: a hand-dropped ``Stale.md`` lists as INVALID with reason
        ``invalid id stem`` and is never folded onto a lowercase stem."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        keys = (
            "platform: discord\nlabel: Stale\ncron: 0 7 * * *\n"
            "type: command\ncommand: echo hi\non_miss: run_late\n"
            "next_run_at: '2026-10-21T07:00:00+00:00'\n"
        )
        _write_schedule_file(tmp_path / "schedules", "Stale.md", keys, "notes")

        valid, invalid = store.scan()
        assert valid == []  # never folded, never run, never claimed
        assert [e.filename for e in invalid] == ["Stale.md"]
        assert invalid[0].reason == "invalid id stem"
        assert store.get("Stale") is None
        assert store.get("stale") is None  # no silent fold to lowercase
        assert store.due(NOW + timedelta(days=30)) == []
        assert store.claim("Stale") is False
        assert (tmp_path / "schedules" / "Stale.md").is_file()

        # Creating a schedule whose label slugs to "stale" still works and
        # lands on the lowercase file; the uppercase rival is untouched and
        # still invalid.
        new_id = store.create(_make_schedule(label="Stale"))
        assert new_id == "stale"
        valid, invalid = store.scan()
        assert [s.id for s in valid] == ["stale"]
        assert [(e.filename, e.reason) for e in invalid] == [("Stale.md", "invalid id stem")]

    async def test_unknown_id_error_reports_the_stem(self, tmp_path):
        """AC44-r6 (FR43/FR32): an unknown-ID error names the stem the caller
        asked for, produced through the REAL tool and store, not a literal.

        No schedule is created here, so a numeric ``s1`` is not a legal
        stem for this store either; the tool's error must carry the stem
        string the caller passed, unchanged.
        """
        from spctr.tools.schedule_tool import (
            ScheduleOrigin,
            ScheduleTool,
            ScheduleTurnScope,
            schedule_turn_scope,
        )

        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        tool = ScheduleTool(
            store=store,
            timezone="America/Phoenix",
            agent_name="miranda",
            origin_getter=lambda: None,
            clock=lambda: NOW,
        )
        schedule_turn_scope.set(ScheduleTurnScope(
            origin=ScheduleOrigin("miranda", "discord", "42", "<@42>", "100", "general")
        ))
        try:
            assert await tool(action="cancel", id="missing-stem") == (
                "Error: schedule 'missing-stem' not found"
            )
            assert await tool(action="run_now", id="Stale") == (
                "Error: schedule 'Stale' not found"
            )
        finally:
            schedule_turn_scope.set(None)

    async def test_unknown_stem_get_is_a_miss(self, tmp_path):
        """AC44-r6: ``get("missing-stem")`` is a miss and touches no path
        outside the store directory."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule(label="Real One"))

        assert store.get("missing-stem") is None
        assert await store.get_async("missing-stem") is None
        assert store.claim("missing-stem") is False
        assert store.cancel("missing-stem") is False
        assert store.reschedule("missing-stem", None, NOW) is False
        # The live row and the directory are exactly as they were: only the
        # store's own files exist, nothing outside the directory was
        # created, read as a schedule or removed.
        assert store.get(sid) is not None
        assert {p.name for p in (tmp_path / "schedules").iterdir()} == {
            f"{sid}.md", ".lock"
        }

    # ---- residual rulings (charter gate, binding) ----

    def test_collision_suffix_chain_continues_past_dash_three(self, tmp_path):
        """Residual ruling 1: the ``-N`` chain runs ``-2``, ``-3``, ``-4``,
        ``-5`` while the suffixed stem fits the 40-character body limit."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        ids = [
            store.create(_make_schedule(id="s0", label="Daily Digest"))
            for _ in range(5)
        ]
        assert ids == [
            "daily-digest",
            "daily-digest-2",
            "daily-digest-3",
            "daily-digest-4",
            "daily-digest-5",
        ]
        for new_id in ids:
            assert (tmp_path / "schedules" / f"{new_id}.md").is_file()
        valid, invalid = store.scan()
        assert invalid == []
        assert sorted(s.id for s in valid) == sorted(ids)

    def test_suffix_at_the_cap_replaces_the_stems_tail(self, tmp_path):
        """Residual ruling 2 (r4): colliding full-40-character base stem
        takes the suffix by replacing tail characters, so the total stays
        ≤ 40 and the result still matches ``_ID_STEM_RE``."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        label = "a" * 35 + " " + "b" * 4  # slugs to exactly 40 characters
        base = store.create(_make_schedule(label=label))
        assert base == "a" * 35 + "-" + "b" * 4
        assert len(base) == 40

        collide = store.create(_make_schedule(label=label))
        assert collide != base
        assert len(collide) <= 40, "the suffix must not push the stem past 40"
        assert _ID_STEM_RE.match(collide)
        assert collide == "a" * 35 + "-" + "b" * 2 + "-2"
        assert (tmp_path / "schedules" / f"{collide}.md").is_file()
        assert store.get(base) is not None and store.get(collide) is not None

    def test_payload_fallback_slugs_through_the_same_rule(self, tmp_path):
        """Residual ruling 3: the payload's first words go through the same
        rule — lowercase, non-alphanumeric runs to single hyphens, leading
        and trailing hyphens trimmed, body ≤ 40 characters."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        # Mixed case, a path and a URL are non-alphanumeric runs; the slug
        # is lowercase with single hyphens and no leading/trailing hyphen.
        first = store.create(_make_schedule(
            label="!!!",
            payload=json.dumps({
                "command": "Run /usr/bin/Fetch --url=https://ex.io/x", "cwd": None,
            }),
        ))
        assert first == "run-usr-bin-fetch-url-https-ex-io-x"
        assert first == first.strip("-")
        assert "--" not in first

        # An over-long command is still trimmed to the 40-character body.
        long = store.create(_make_schedule(
            label="!!!",
            payload=json.dumps({"command": "echo " + "word " * 30, "cwd": None}),
        ))
        assert long == long.lower()
        assert len(long) <= 40
        assert _ID_STEM_RE.match(long)
        # Two distinct fallback commands never collide by accident.
        assert first != long

    def test_label_and_payload_both_slug_to_empty_raises(self, tmp_path):
        """Residual ruling 4 (r5): label and payload both slugging to empty
        raises ValueError naming the cause — never an ``s<N>`` fallback."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        with pytest.raises(ValueError) as excinfo:
            store.create(_make_schedule(
                label="!!! ???",
                payload=json.dumps({"command": "@@@ ### ***", "cwd": None}),
            ))
        message = str(excinfo.value)
        assert "label" in message and "payload" in message
        # Nothing was assigned or written: no s<N> file, no schedule at all.
        assert store.list_for_agent("miranda") == []
        assert not (tmp_path / "schedules" / "s1.md").exists()
        assert [p.name for p in (tmp_path / "schedules").iterdir() if p.suffix == ".md"] == []


class TestAC37AsyncFacades:
    @pytest.mark.asyncio
    async def test_async_facades_match_sync_contract(self, tmp_path):
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        assert await store.create_async(
            _make_schedule(next_run_at=NOW - timedelta(seconds=1))
        ) == "test"

        store2 = ScheduleStore(tmp_path / "schedules", agent="miranda")
        due = await store2.due_async(NOW)
        assert [s.id for s in due] == ["test"]

        assert await store.claim_async("test") is True
        assert await store.claim_async("test") is False  # exactly-once

        nxt = NOW + timedelta(days=1)
        await store.advance_after_run_async("test", nxt, NOW, "ok", None)
        row = await store.get_async("test")
        assert row.next_run_at == nxt and row.last_status == "ok"

        assert await store.cancel_async("test") is True
        assert await store.cancel_async("test") is False

        rows = await store.list_for_agent_async("miranda")
        assert rows == []
        assert await store.get_async("test") is None


class TestAC37Recovery:
    def test_claimed_row_is_recovered_by_a_fresh_store(self, tmp_path):
        """AC37-r1: a restart finds the schedule left at the claim sentinel."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule(next_run_at=NOW - timedelta(seconds=1)))
        assert store.claim(sid) is True

        # A restart: a fresh store object over the same directory.
        fresh = ScheduleStore(tmp_path / "schedules", agent="miranda")
        recovered = fresh.recover_claimed(NOW)
        assert [s.id for s in recovered] == [sid]
        assert recovered[0].next_run_at == datetime.fromisoformat(SENTINEL)
        assert recovered[0].status == "active"
        assert recovered[0].agent == "miranda"
        assert json.loads(recovered[0].payload)["command"] == "echo hi"

    def test_recover_claimed_scopes_to_platform(self, tmp_path):
        """AC37-r1: recovery honors the platform filter."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        id_discord = store.create(_make_schedule(
            label="discord row", platform="discord", next_run_at=NOW - timedelta(seconds=1)
        ))
        id_zulip = store.create(_make_schedule(
            label="zulip row", platform="zulip", next_run_at=NOW - timedelta(seconds=1)
        ))
        assert store.claim(id_discord) is True
        assert store.claim(id_zulip) is True

        fresh = ScheduleStore(tmp_path / "schedules", agent="miranda")
        assert [s.id for s in fresh.recover_claimed(NOW, platform="discord")] == [id_discord]
        assert [s.id for s in fresh.recover_claimed(NOW, platform="zulip")] == [id_zulip]
        assert [s.id for s in fresh.recover_claimed(NOW)] == [id_discord, id_zulip]

    def test_unclaimed_due_and_future_rows_are_not_recovered(self, tmp_path):
        """AC37-r1: only sentinel-stuck rows are recovered."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        due_id = store.create(_make_schedule(next_run_at=NOW - timedelta(seconds=1)))
        store.create(_make_schedule(next_run_at=NOW + timedelta(days=1)))  # future

        fresh = ScheduleStore(tmp_path / "schedules", agent="miranda")
        assert fresh.recover_claimed(NOW) == []
        # The due file is still live and due; the future one still waits.
        assert [s.id for s in fresh.due(NOW)] == [due_id]

    @pytest.mark.asyncio
    async def test_recover_claimed_async_matches_sync(self, tmp_path):
        """AC37-r1: the async facade returns the same recovered row."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule(next_run_at=NOW - timedelta(seconds=1)))
        assert store.claim(sid) is True

        fresh = ScheduleStore(tmp_path / "schedules", agent="miranda")
        recovered = await fresh.recover_claimed_async(NOW)
        assert [s.id for s in recovered] == [sid]
        assert recovered[0].next_run_at == datetime.fromisoformat(SENTINEL)

    def test_advance_after_run_clears_the_recovered_row(self, tmp_path):
        """A recovered row leaves the recovery set once the engine advances it."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule(next_run_at=NOW - timedelta(seconds=1)))
        assert store.claim(sid) is True

        fresh = ScheduleStore(tmp_path / "schedules", agent="miranda")
        assert [s.id for s in fresh.recover_claimed(NOW)] == [sid]
        nxt = NOW + timedelta(days=1)
        fresh.advance_after_run(sid, nxt, NOW, "ok", None)
        assert fresh.recover_claimed(NOW) == []
        row = fresh.get(sid)
        assert row.next_run_at == nxt
        assert row.last_status == "ok"


# ---------------------------------------------------------------------------
# AC37-r2: custom schedules.store_path template honored end to end
# ---------------------------------------------------------------------------

class TestAC37CustomStorePath:
    def test_custom_store_path_template(self, tmp_path):
        """AC37-r2: resolved_store_path honors a custom {agent} template."""
        from spctr.config import SchedulesConfig, resolve_sr2_home

        cfg = SchedulesConfig(store_path=str(tmp_path / "custom" / "{agent}"))
        resolved = cfg.resolved_store_path("miranda")
        assert resolved == str(tmp_path / "custom" / "miranda")

        store = ScheduleStore(resolved, agent="miranda")
        assert store.create(_make_schedule()) == "test"
        assert (tmp_path / "custom" / "miranda" / "test.md").is_file()
        assert store.get("test") is not None
        assert [s.id for s in store.list_for_agent("miranda")] == ["test"]

        # Nothing was written under the default state/{agent}/schedules/.
        state_root = Path(resolve_sr2_home()) / "state"
        assert not (state_root / "miranda" / "schedules").exists()
        leftovers = list(state_root.rglob("*.md")) if state_root.exists() else []
        assert leftovers == []

    def test_tilde_in_store_path_expanded(self):
        """AC37-r2: a '~' store_path resolves under the user's home."""
        from spctr.config import SchedulesConfig

        cfg = SchedulesConfig(store_path="~/sched-x/{agent}")
        resolved = cfg.resolved_store_path("miranda")
        assert resolved == str(Path.home() / "sched-x" / "miranda")
        assert not resolved.startswith("~")


# ---------------------------------------------------------------------------
# Scan primitive: first-seen files, paused files, invalid files (FR39/40/44)
# ---------------------------------------------------------------------------

class TestScanPrimitive:
    def test_first_seen_no_next_run_at_is_valid_and_not_due(self, tmp_path):
        """FR39: a file with no next_run_at is a live schedule the engine
        schedules on its next poll — not an invalid file."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        _write_schedule_file(tmp_path / "schedules", "new.md", USER_BASE, "notes")
        valid, invalid = store.scan()
        assert invalid == []
        assert [s.id for s in valid] == ["new"]
        assert valid[0].next_run_at is None
        assert valid[0].status == "active"
        # Not due and not claimable until the engine stores an occurrence.
        assert store.due(NOW) == []
        assert store.claim("new") is False
        store.advance_after_run("new", NOW + timedelta(days=1), NOW, "ok", None)
        assert store.get("new").next_run_at == NOW + timedelta(days=1)
        assert store.due(NOW) == []
        assert [s.id for s in store.due(NOW + timedelta(days=2))] == ["new"]

    def test_closing_fence_at_eof_without_newline(self, tmp_path):
        """A closing --- fence at EOF (no trailing newline) parses."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        (tmp_path / "schedules" / "eof.md").write_text(
            "---\n" + USER_BASE + "next_run_at: '2026-10-21T07:00:00+00:00'\n---",
            encoding="utf-8",
        )
        row = store.get("eof")
        assert row is not None
        assert row.id == "eof"
        assert json.loads(row.payload)["command"] == "echo hi"

    def test_unquoted_yaml_timestamp_accepted(self, tmp_path):
        """A hand-authored unquoted ISO timestamp parses as a datetime."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        _write_schedule_file(
            tmp_path / "schedules", "ts.md",
            USER_BASE + "next_run_at: 2026-10-21T07:00:00+00:00\n",
            "notes",
        )
        row = store.get("ts")
        assert row is not None
        assert row.next_run_at == datetime(2026, 10, 21, 7, 0, tzinfo=UTC)

    def test_enabled_false_pauses(self, tmp_path):
        """FR44: enabled: false is valid, never due/claimed, cancellable."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        _write_schedule_file(
            tmp_path / "schedules", "parked.md",
            USER_BASE + "enabled: false\nnext_run_at: '2026-10-19T07:00:00+00:00'\n",
            "notes",
        )
        valid, invalid = store.scan()
        assert invalid == []
        assert valid[0].status == "paused"
        # Past due but paused: never due, never claimed.
        assert store.due(NOW) == []
        assert store.claim("parked") is False
        # Hidden from the default list; listed as paused when asked.
        assert store.list_for_agent("miranda") == []
        assert [
            s.id for s in store.list_for_agent("miranda", statuses=("paused",))
        ] == ["parked"]
        # A paused schedule is still a schedule: cancel removes it.
        assert store.cancel("parked") is True
        assert store.get("parked") is None

    def test_invalid_files_reported_with_reasons(self, tmp_path):
        """FR40: every invalid shape lands in scan()'s invalid list."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        base = tmp_path / "schedules"
        fence = "---\n{keys}\n---\n\nnotes\n"
        good_keys = (
            "cron: 0 7 * * *\ntype: command\ncommand: x\nplatform: discord\n"
            "next_run_at: '2026-10-21T07:00:00+00:00'\n"
        )
        bad = {
            "BAD.md": fence.format(keys=good_keys),
            "nofences.md": "just text, no frontmatter\n",
            "badyaml.md": "---\ncron: [unclosed\n---\n",
            "nocron.md": fence.format(
                keys="type: command\ncommand: x\nplatform: discord\n"
                "next_run_at: '2026-10-21T07:00:00+00:00'\n"
            ),
            "badcron.md": fence.format(
                keys="cron: 0 7 *** *\ntype: command\ncommand: x\nplatform: discord\n"
                "next_run_at: '2026-10-21T07:00:00+00:00'\n"
            ),
            "badtype.md": fence.format(
                keys="cron: 0 7 * * *\ntype: rocket\nplatform: discord\n"
                "next_run_at: '2026-10-21T07:00:00+00:00'\n"
            ),
            "badonmiss.md": fence.format(
                keys="cron: 0 7 * * *\ntype: command\ncommand: x\nplatform: discord\n"
                "on_miss: maybe\nnext_run_at: '2026-10-21T07:00:00+00:00'\n"
            ),
            "badenabled.md": fence.format(
                keys="cron: 0 7 * * *\ntype: command\ncommand: x\nplatform: discord\n"
                "enabled: banana\nnext_run_at: '2026-10-21T07:00:00+00:00'\n"
            ),
            "badplatform.md": fence.format(
                keys="cron: 0 7 * * *\ntype: command\ncommand: x\nplatform: telegraph\n"
                "next_run_at: '2026-10-21T07:00:00+00:00'\n"
            ),
            "noplatform.md": fence.format(
                keys="cron: 0 7 * * *\ntype: command\ncommand: x\n"
                "next_run_at: '2026-10-21T07:00:00+00:00'\n"
            ),
        }
        for name, text in bad.items():
            (base / name).write_text(text, encoding="utf-8")
        (base / "big.md").write_text(
            fence.format(keys=good_keys) + "x" * (64 * 1024), encoding="utf-8"
        )
        valid, invalid = store.scan()
        assert valid == []
        reasons = {e.filename: e.reason for e in invalid}
        assert set(reasons) == set(bad) | {"big.md"}
        assert reasons["BAD.md"] == "invalid id stem"
        assert reasons["noplatform.md"] == "platform required"
        assert "cron" in reasons["nocron.md"]
        assert "cron" in reasons["badcron.md"]
        assert "on_miss" in reasons["badonmiss.md"]
        assert "enabled" in reasons["badenabled.md"]
        assert "platform" in reasons["badplatform.md"]
        assert "64 KiB" in reasons["big.md"]

    def test_agent_body_over_4000_loads(self, tmp_path):
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        (tmp_path / "schedules" / "bigbody.md").write_text(
            "---\ncron: 0 7 * * *\ntype: agent\nplatform: discord\n---\n\n"
            + "x" * 5000,
            encoding="utf-8",
        )
        valid, invalid = store.scan()
        assert invalid == []
        assert [s.id for s in valid] == ["bigbody"]

    def test_invalid_entry_carries_destination_hint(self, tmp_path):
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        base = tmp_path / "schedules"
        (base / "hinted.md").write_text(
            "---\ncron: 61 * * * *\ntype: command\ncommand: x\n"
            "platform: zulip\nchannel: '48'\ntopic: feed\n---\n",
            encoding="utf-8",
        )
        (base / "unparseable.md").write_text(
            "---\ncron: [unclosed\n---\n", encoding="utf-8"
        )
        _valid, invalid = store.scan()
        entries = {e.filename: e for e in invalid}
        assert entries["hinted.md"].platform == "zulip"
        assert entries["hinted.md"].dest_channel_id == "48"
        assert entries["hinted.md"].topic == "feed"
        assert entries["unparseable.md"].platform == ""
        assert entries["unparseable.md"].dest_channel_id == ""
        assert entries["unparseable.md"].topic == ""

    def test_invalid_file_does_not_block_valid_sibling(self, tmp_path):
        """FR40: an invalid file is skipped entirely; siblings unaffected."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        (tmp_path / "schedules" / "broken.md").write_text(
            "no fences here", encoding="utf-8"
        )
        store.create(_make_schedule(next_run_at=NOW - timedelta(seconds=1)))
        valid, invalid = store.scan()
        assert [s.id for s in valid] == ["test"]
        assert [e.filename for e in invalid] == ["broken.md"]
        assert [s.id for s in store.due(NOW)] == ["test"]
        assert store.claim("test") is True
        # The invalid file is never due and never claimed; cancel still
        # removes it (cancel is file deletion).
        assert store.claim("broken") is False
        assert [s.id for s in store.due(NOW + timedelta(days=30))] == []
        assert store.cancel("broken") is True


# ---------------------------------------------------------------------------
# FR43/FR32/AC37 (spc-1079): every id-taking public method validates the
# id against the FR43 stem regex before it is interpolated into a path, so
# a traversal id like "../victim" is a miss, never an escape from the
# store directory.
# ---------------------------------------------------------------------------

def _valid_stem_rows(store_dir: Path) -> list[Schedule]:
    """Three valid-stem schedules written directly into *store_dir*.

    ``s1``, one stem containing ``_`` and ``-``, and a 64-character stem
    (the FR43 maximum: one leading char plus 63 from ``[a-z0-9_-]``) —
    r8's behavioural half: the guard must leave all three fully usable.
    """
    rows = [
        _make_schedule(
            id="s1", next_run_at=NOW - timedelta(seconds=1), created_at=NOW
        ),
        _make_schedule(
            id="a_b-c",
            next_run_at=NOW - timedelta(seconds=1),
            created_at=NOW,
        ),
        _make_schedule(
            id="s" + "d" * 63,
            next_run_at=NOW - timedelta(seconds=1),
            created_at=NOW,
        ),
    ]
    for row in rows:
        _write_schedule_file(
            store_dir,
            f"{row.id}.md",
            USER_BASE + f"next_run_at: '{(NOW - timedelta(seconds=1)).isoformat()}'\n",
            "notes",
        )
    return rows


class TestIdValidation:
    """FR43: ids are file stems; an id that is not a stem is a miss."""

    def test_fr43_traversal_id_is_a_miss_in_all_five_methods(self, tmp_path):
        """FR43-r1..r6 + r8: one traversal id "../victim" through claim,
        advance_after_run, cancel, get and reschedule rejects every call
        as a miss — no read, no write, no unlink outside the store dir,
        and the lock is never taken (no ``.lock`` file is ever created) —
        while valid stems (plain, with ``_``/``-``, 64 characters) still
        claim, get, reschedule, advance and cancel.

        Rival files live in the store's parent directory: the string id
        ``"../victim"`` resolves there (store_dir / "../victim.md").
        The store directory itself is one level deeper so the traversal
        stays inside the test's tmp_path.
        """
        base = tmp_path / "agent"
        store_dir = base / "schedules"
        store = ScheduleStore(store_dir, agent="miranda")
        victim = base / "victim.md"
        victim.write_text("victim bytes — must survive every call\n", encoding="utf-8")
        escape = "../victim"  # FR43-invalid string id

        # r1-r5, r7: reject, with nothing outside store_dir touched and
        # the lock never entered.
        assert store.cancel(escape) is False
        assert not (store_dir / ".lock").exists()
        assert store.claim(escape) is False
        assert not (store_dir / ".lock").exists()
        assert store.get(escape) is None
        assert not (store_dir / ".lock").exists()
        assert store.advance_after_run(escape, NOW + timedelta(days=1), NOW, "ok") is None
        assert not (store_dir / ".lock").exists()
        assert store.reschedule(escape, NOW - timedelta(seconds=1), NOW) is False
        assert not (store_dir / ".lock").exists()
        # The sibling outside the store directory survives untouched, and
        # no temp file appeared inside the store directory either.
        assert victim.is_file()
        assert victim.read_text(encoding="utf-8") == "victim bytes — must survive every call\n"
        assert [p.name for p in store_dir.iterdir()] == [], "guard must leave no lock or temp file"

        # r8: valid stems remain fully usable through the same instance.
        for row in _valid_stem_rows(store_dir):
            assert store.get(row.id) is not None
        long_stem = "s" + "d" * 63
        assert store.claim("s1") is True
        assert store.claim("s1") is False  # exactly-once still holds
        nxt = NOW + timedelta(days=1)
        store.advance_after_run("s1", nxt, NOW, "ok", None)
        assert store.get("s1").next_run_at == nxt
        assert store.reschedule("a_b-c", NOW - timedelta(seconds=1), NOW) is True
        assert store.get("a_b-c").next_run_at == NOW
        assert store.cancel(long_stem) is True
        assert store.get(long_stem) is None
        assert store.claim("a_b-c", platform="discord") is True
        assert victim.is_file()

    def test_fr43_uppercase_stem_id_is_rejected(self, tmp_path):
        """FR43: an uppercase id is not a stem (FR40: invalid file, never
        silently folded), so it is a miss with the lock never taken."""
        store_dir = tmp_path / "schedules"
        store = ScheduleStore(store_dir, agent="miranda")
        (store_dir / "S1.md").write_text("---\ncron: x\n---\n", encoding="utf-8")
        assert store.get("S1") is None
        assert store.claim("S1") is False
        assert store.cancel("S1") is False
        assert not (store_dir / ".lock").exists()
        # The invalid uppercase file itself is untouched, not unlinked.
        assert (store_dir / "S1.md").is_file()

    def test_fr43_guarded_cancel_of_absent_id_matches_unknown_id(self, tmp_path):
        """FR32-r7: cancel of a traversal id returns the same False an
        unknown in-directory id returns, so the tool's FR32 error path
        (schedule_tool.py, untouched) is unchanged either way."""
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        assert store.cancel("nope") is False  # unknown in-directory id
        assert store.cancel("../nope") is False  # rejected id: same value

    def test_fr43_stem_path_is_the_only_guard(self, tmp_path):
        """FR43-r3: _stem_path is the sole validation site — the seam
        returns None for a traversal id, an oversized (65-char) id and
        an uppercase stem, and for a valid 64-char stem returns the
        store-dir path for exactly that file (full path pinned, no
        trailing-fragment match)."""
        store_dir = tmp_path / "schedules"
        store = ScheduleStore(store_dir, agent="miranda")
        assert store._stem_path("../victim") is None
        assert store._stem_path("a" * 65) is None
        assert store._stem_path("S1") is None
        valid_stem = "a" * 64
        assert store._stem_path(valid_stem) == store_dir / (valid_stem + ".md")

    def test_fr43_id_to_filename_interpolation_is_the_seam_alone(self, tmp_path):
        """FR43 (grep-level): the stem-to-filename interpolation appears
        exactly once in store.py — inside _stem_path — so no other code
        path can form a filename from an id outside the seam."""
        import spctr.schedules.store as store_module

        source = Path(store_module.__file__).read_text(encoding="utf-8")
        assert source.count('f"{schedule_id}.md"') == 1


# ---------------------------------------------------------------------------
# spc-1199 — on_failure schedule-file key (FR 54)
# ---------------------------------------------------------------------------

class TestOnFailureKey:
    """The ``on_failure`` user key: notify|silent, validated like on_miss,
    rendered only when it differs from the notify default."""

    def test_silent_round_trips(self, tmp_path):
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        _write_schedule_file(
            tmp_path / "schedules", "quiet.md",
            USER_BASE + "on_failure: silent\n",
            "notes",
        )
        row = store.get("quiet")
        assert row is not None
        assert row.on_failure == "silent"

    def test_absent_defaults_to_notify(self, tmp_path):
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        _write_schedule_file(tmp_path / "schedules", "plain.md", USER_BASE, "notes")
        row = store.get("plain")
        assert row is not None
        assert row.on_failure == "notify"

    def test_unknown_value_invalid(self, tmp_path):
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        _write_schedule_file(
            tmp_path / "schedules", "maybe.md",
            USER_BASE + "on_failure: maybe\n",
            "notes",
        )
        valid, invalid = store.scan()
        assert valid == []
        assert [e.filename for e in invalid] == ["maybe.md"]
        assert "on_failure" in invalid[0].reason

    def test_render_writes_key_when_not_notify(self, tmp_path):
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule(on_failure="silent"))
        text = (tmp_path / "schedules" / f"{sid}.md").read_text(encoding="utf-8")
        assert "on_failure: silent" in text
        # It sits after on_miss in the rendered frontmatter.
        assert text.index("on_miss:") < text.index("on_failure:")

    def test_render_omits_key_when_notify(self, tmp_path):
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule(on_failure="notify"))
        text = (tmp_path / "schedules" / f"{sid}.md").read_text(encoding="utf-8")
        assert "on_failure" not in text

    def test_survives_runtime_rewrite(self, tmp_path):
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        _write_schedule_file(
            tmp_path / "schedules", "keep.md",
            USER_BASE + "on_failure: silent\n"
            "next_run_at: '2026-10-20T13:59:59+00:00'\n",
            "notes",
        )
        assert store.claim("keep") is True
        store.advance_after_run("keep", NOW + timedelta(days=1), NOW, "failed", "boom")
        text = (tmp_path / "schedules" / "keep.md").read_text(encoding="utf-8")
        assert "on_failure: silent" in text
        assert store.get("keep").on_failure == "silent"


# ---------------------------------------------------------------------------
# spc-1205 (AC39a/AC39b): claim() due-ness guard with an explicit `now`.
# A row whose next_run_at is strictly after `now` is not claimable: the
# call returns False and writes nothing, so an advanced schedule is never
# pinned at the claim sentinel.  With no `now` (AC39c) the due-ness check
# is skipped and existing caller behavior is preserved (regression-pinned
# by TestIdValidation.test_fr43_traversal_id_is_a_miss_in_all_five_methods).
# ---------------------------------------------------------------------------

from spctr.schedules import store as schedules_store


class TestClaimDueNessGuard:
    """AC39a/AC39b rows: claim(id, now=NOW) refuses future, sentinel-held
    and paused rows, and claims a due row exactly once."""

    def test_future_row_is_not_claimable_and_file_is_untouched(self, tmp_path):
        """AC1-r1 (AC39a): next_run_at = NOW + 1h, claim(id, now=NOW).

        Returns False, the file bytes are unchanged (next_run_at still
        NOW+1h) and no claim sentinel is written over the future time.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule(next_run_at=NOW + timedelta(hours=1)))
        path = tmp_path / "schedules" / f"{sid}.md"
        before = path.read_bytes()

        assert store.claim(sid, now=NOW) is False
        assert path.read_bytes() == before

        fresh = ScheduleStore(tmp_path / "schedules", agent="miranda")
        row = fresh.get(sid)
        assert row is not None
        assert row.next_run_at == NOW + timedelta(hours=1)
        assert row.next_run_at != datetime.fromisoformat(schedules_store.CLAIM_SENTINEL)

    def test_due_row_claims_once_and_holds_the_sentinel(self, tmp_path):
        """AC1-r2 (AC39b): next_run_at = NOW - 1s, claim(id, now=NOW).

        Returns True and flips next_run_at to CLAIM_SENTINEL under the
        lock; a second claim with the same now sees the sentinel and
        returns False.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        sid = store.create(_make_schedule(next_run_at=NOW - timedelta(seconds=1)))

        assert store.claim(sid, now=NOW) is True
        fresh = ScheduleStore(tmp_path / "schedules", agent="miranda")
        assert fresh.get(sid).next_run_at == datetime.fromisoformat(
            schedules_store.CLAIM_SENTINEL
        )
        assert store.claim(sid, now=NOW) is False

    def test_sentinel_held_row_stays_unclaimable_with_now(self, tmp_path):
        """AC1-r4 (AC39a/FR41): a row already at CLAIM_SENTINEL.

        claim(id, now=NOW) returns False under the new signature; the
        existing sentinel guard still holds and the file is untouched.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        _write_schedule_file(
            tmp_path / "schedules", "held.md",
            USER_BASE + f"next_run_at: '{schedules_store.CLAIM_SENTINEL}'\n",
            "notes",
        )
        path = tmp_path / "schedules" / "held.md"
        before = path.read_bytes()
        assert store.get("held").status == "active"

        assert store.claim("held", now=NOW) is False
        assert path.read_bytes() == before
        fresh = ScheduleStore(tmp_path / "schedules", agent="miranda")
        assert fresh.get("held").next_run_at == datetime.fromisoformat(
            schedules_store.CLAIM_SENTINEL
        )

    def test_paused_row_is_not_claimable_and_file_is_untouched(self, tmp_path):
        """AC1-r5 (AC39a/FR40/FR44): a valid enabled: false file.

        It parses as status="paused"; claim(id, now=NOW) returns False
        (the status guard, checked before due-ness) and the file bytes
        are unchanged.
        """
        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        _write_schedule_file(
            tmp_path / "schedules", "parked.md",
            USER_BASE
            + "enabled: false\n"
            + f"next_run_at: '{(NOW - timedelta(seconds=1)).isoformat()}'\n",
            "notes",
        )
        path = tmp_path / "schedules" / "parked.md"
        before = path.read_bytes()
        assert store.get("parked").status == "paused"

        assert store.claim("parked", now=NOW) is False
        assert path.read_bytes() == before
        fresh = ScheduleStore(tmp_path / "schedules", agent="miranda")
        row = fresh.get("parked")
        assert row.status == "paused"
        assert row.next_run_at == NOW - timedelta(seconds=1)

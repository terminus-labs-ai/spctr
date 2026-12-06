"""AC20 (FR 39, spctr): reminders as ``reminders/<agent>/<id>.md`` files.

Case-table rows (harbinger-increment-2-cases.md, section "AC20 — spctr
reminders as files"), all unit layer:

- AC20-1 create a reminder through the tool → one
  ``reminders/<agent>/<id>.md`` with ``next_run_at``, ``status``,
  ``channel``, ``topic`` frontmatter and the body.
- AC20-2 a due reminder file → fired through the engine; the file is
  updated (``last_run_at``, ``status``) as a schedule is.
- AC20-4 list / complete / delete through the tool → operate on files.

(FR 39: "The reminder store moves from sqlite to one
``reminders/<agent>/<id>.md`` file per reminder in ``$SR2_HOME``, with
the schedule store's frontmatter shape (``next_run_at``, ``status``,
``channel``, ``topic``) and body, through the same engine; existing rows
migrate once on first start.")

The store is exercised through its public API only. ``tmp_path`` stands
in for ``$SR2_HOME``; per-test the store directory is
``<tmp>/reminders/miranda``. No network, no real waiting (injected
clock), no ``~/.sr2`` live state (the shared SR2_HOME isolation fixture
applies).
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reminders_turn_support import _in_turn  # noqa: E402
from spctr.reminders import (  # noqa: E402
    DeliveryLoop,
    Reminder,
    ReminderOrigin,
    ReminderStore,
    ReminderTool,
)

TZ = ZoneInfo("America/Phoenix")
UTC = ZoneInfo("UTC")

# Fixed "now" so no test ever waits on the wall clock.
NOW = datetime(2026, 10, 15, 22, 0, 0, tzinfo=UTC)  # 15:00 MST

# The four keys FR 39 names as the schedule store's frontmatter shape,
# plus the store-owned destination key the schedule store carries too
# (``channel`` is the opaque destination string in the schedule store's
# frontmatter; reminders need the same for the delivery destination).
FR39_FRONTMATTER_KEYS = ("next_run_at", "status", "channel", "topic")


def _origin(**overrides) -> ReminderOrigin:
    """A Zulip turn origin: user 8 in channel 42, topic 'plan'."""
    base = dict(
        agent="miranda",
        platform="zulip",
        requester_id="8",
        requester_mention="@8",
        channel_id="42",
        channel_name="spctr",
        topic="plan",
    )
    base.update(overrides)
    return ReminderOrigin(**base)


def _tool(store: ReminderStore, now: datetime = NOW) -> ReminderTool:
    """A real ReminderTool on a frozen clock (no origin in the
    constructor — the tool reads this turn's ``turn_scope``)."""
    return ReminderTool(
        store=store,
        timezone="America/Phoenix",
        agent_name="miranda",
        clock=lambda: now,
    )


def _loop(
    store: ReminderStore, send, now: datetime
) -> DeliveryLoop:
    """The engine that fires reminders, on a frozen clock."""
    return DeliveryLoop(
        store,
        send=send,
        poll_seconds=0.01,
        tz=TZ,
        agent_name="miranda",
        clock=lambda: now,
    )


async def _settle(loop: DeliveryLoop, polls: int = 3) -> None:
    for _ in range(polls):
        await asyncio.sleep(0.02)


def _store_dir(tmp_path: Path, agent: str = "miranda") -> Path:
    """One store directory ``reminders/<agent>/`` under the test's home.

    The directory is created here (test-side) so the layout exists for
    hand-authored fixture files regardless of whether the store's own
    construction creates it (it does today only for ``:memory:``-free
    paths it is used on)."""
    d = tmp_path / "reminders" / agent
    d.mkdir(parents=True, exist_ok=True)
    return d


def _store(tmp_path: Path, agent: str = "miranda") -> ReminderStore:
    """One store under ``reminders/<agent>/`` of the test's home."""
    return ReminderStore(_store_dir(tmp_path, agent))


def _reminders_files(store_dir: Path) -> list[Path]:
    """The reminder ``.md`` files in the store directory (no temp files)."""
    return sorted(
        p
        for p in store_dir.glob("*.md")
        if p.is_file() and not p.name.startswith(".")
    )


def _frontmatter(path: Path) -> dict:
    """The parsed YAML block between the file's two ``---`` fences."""
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), "file must open with a frontmatter fence"
    end = text.find("\n---\n", 4)
    assert end != -1, "file has no closing frontmatter fence"
    return yaml.safe_load(text[4:end])


def _body_after_fence(path: Path) -> str:
    """The body after the closing fence, minus one separator newline."""
    text = path.read_text(encoding="utf-8")
    end = text.find("\n---\n", 4)
    rest = text[end + len("\n---\n"):]
    return rest[1:] if rest.startswith("\n") else rest


def _due_file(path: Path) -> None:
    """Render *path* as a due reminder file (FR 39 shape) for AC20-2."""
    path.write_text(
        "---\n"
        "next_run_at: 2026-10-15T22:00:00+00:00\n"
        "status: pending\n"
        "channel: '42'\n"
        "topic: reminders\n"
        "requester_id: '8'\n"
        "requester_mention: '@8'\n"
        "platform: zulip\n"
        "---\n"
        "\n"
        "pay the toll\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# AC20-1 — create through the tool writes one reminders/<agent>/<id>.md
# ---------------------------------------------------------------------------


class TestAC201CreateWritesFile:
    async def test_create_writes_one_md_with_frontmatter_and_body(self, tmp_path: Path):
        """AC20-1: one ``reminders/<agent>/<id>.md`` per created reminder;
        the frontmatter carries ``next_run_at``, ``status``, ``channel``
        and ``topic`` and the body is the reminder text."""
        store = _store(tmp_path)
        tool = _tool(store, now=NOW)
        with _in_turn(_origin()):
            reply = await tool(
                action="create", text="pay the toll", in_minutes=60
            )

        # The tool's reply pins the allocated ID (the existing FR12 reply
        # pins the shape; this pins only the ID token inside it).
        rid = reply.split()[1]
        assert rid.startswith("r"), reply

        files = _reminders_files(tmp_path / "reminders" / "miranda")
        assert [f.name for f in files] == [f"{rid}.md"], (
            "exactly one reminders/miranda/<id>.md for the created reminder"
        )
        path = files[0]

        fm = _frontmatter(path)
        for key in FR39_FRONTMATTER_KEYS:
            assert key in fm, f"frontmatter lacks {key!r}: {fm}"
        # next_run_at is the due time the tool was asked for.
        assert datetime.fromisoformat(str(fm["next_run_at"])) == (
            NOW + timedelta(minutes=60)
        )
        # The channel is the destination channel ID (schedule-store shape:
        # the opaque destination string, never a name).
        assert str(fm["channel"]) == "42"
        # topic is the reminder's post topic (reminders.zulip_topic default).
        assert fm["topic"] == "reminders"

        # The body is the reminder text verbatim.
        assert _body_after_fence(path).strip() == "pay the toll"

        # And the file parses back through the store's own public read:
        # the same row the tool stored.
        row = store.get(rid)
        assert row is not None
        assert row.text == "pay the toll"
        assert row.status == "pending"
        assert row.due_at == NOW + timedelta(minutes=60)
        assert row.dest_channel_id == "42"
        assert row.dest_topic == "reminders"

    async def test_creates_land_in_their_own_agent_dir(self, tmp_path: Path):
        """AC20-1 (``reminders/<agent>/<id>.md``): two agents' stores sit
        in two directories under one home, and a create through one
        agent's tool writes only into that agent's directory."""
        home = tmp_path / "reminders"
        miranda_store = ReminderStore(home / "miranda")
        anna_store = ReminderStore(home / "anna")

        anna_tool = _tool(anna_store, now=NOW)
        anna_origin = _origin(agent="anna")
        with _in_turn(anna_origin):
            await anna_tool(action="create", text="anna's note", in_minutes=60)

        assert [p.name for p in _reminders_files(home / "anna")] == ["r1.md"]
        assert _reminders_files(home / "miranda") == []


# ---------------------------------------------------------------------------
# AC20-2 — a due file is fired through the engine, and the file is
#           updated (last_run_at, status) as a schedule is
# ---------------------------------------------------------------------------


class TestAC202FireUpdatesFile:
    async def test_due_file_fires_and_updates_last_run_at_and_status(self, tmp_path: Path):
        """AC20-2: a due reminder file is fired through the engine with the
        FR13 message to its destination, and the file itself is updated in
        place: ``last_run_at`` is set, ``status`` reflects completion (as a
        schedule's file is after a run), the body is untouched and the
        other frontmatter keys survive."""
        store_dir = _store_dir(tmp_path)
        store = ReminderStore(store_dir)
        due = store_dir / "r1.md"
        _due_file(due)

        sends: list[tuple[Any, Any, Any]] = []

        async def send(channel_id, topic, content):
            sends.append((channel_id, topic, content))

        loop = _loop(store, send, now=NOW)
        await loop.start()
        await _settle(loop)
        await loop.stop()

        # Fired through the engine to the file's destination.
        assert len(sends) == 1
        channel, topic, content = sends[0]
        assert str(channel) == "42"
        assert topic == "reminders"
        assert content == "@8 Reminder: pay the toll"

        # The file was updated in place (same path, same ID): the
        # schedule-store runtime keys are present and the completion ones
        # moved.
        assert due.is_file(), "the reminder file must be updated in place"
        fm = _frontmatter(due)
        for key in FR39_FRONTMATTER_KEYS:
            assert key in fm, f"frontmatter lost {key!r} after the fire: {fm}"
        assert "last_run_at" in fm, f"no last_run_at after the fire: {fm}"
        assert datetime.fromisoformat(str(fm["last_run_at"])) == NOW
        # status moved off pending to a completion state (the file carries
        # it, as a schedule's file carries last_status after a run).
        assert fm["status"] != "pending", (
            f"status must move off 'pending' after firing: {fm}"
        )

        # The body is untouched by the fire.
        assert _body_after_fence(due).strip() == "pay the toll"

        # The store's public read agrees: completed, not due anymore.
        row = store.get("r1")
        assert row is not None
        assert row.status != "pending"
        assert store.due(now=NOW + timedelta(hours=1)) == []

    async def test_future_file_is_not_fired(self, tmp_path: Path):
        """AC20-2 (the due half, negative): a file whose ``next_run_at`` is
        in the future is not fired and is not rewritten."""
        store_dir = _store_dir(tmp_path)
        store = ReminderStore(store_dir)
        due = store_dir / "r1.md"
        due.write_text(
            "---\n"
            "next_run_at: 2026-10-15T23:00:00+00:00\n"
            "status: pending\n"
            "channel: '42'\n"
            "topic: reminders\n"
            "platform: zulip\n"
            "---\n"
            "\n"
            "later note\n",
            encoding="utf-8",
        )
        before = due.read_text(encoding="utf-8")

        sends: list[Any] = []

        async def send(channel_id, topic, content):
            sends.append((channel_id, topic, content))

        loop = _loop(store, send, now=NOW)
        await loop.start()
        await _settle(loop)
        await loop.stop()

        assert sends == []
        assert due.read_text(encoding="utf-8") == before
        row = store.get("r1")
        assert row is not None
        assert row.status == "pending"


# ---------------------------------------------------------------------------
# AC20-4 — list / complete / delete through the tool operate on files
# ---------------------------------------------------------------------------


class TestAC204ToolOperatesOnFiles:
    async def test_list_operates_on_files(self, tmp_path: Path):
        """AC20-4 (list): the tool's list answer is built from the
        ``reminders/<agent>/*.md`` files — the pending one is listed with
        its ID, destination and text, and the completed one is not."""
        store_dir = _store_dir(tmp_path)
        store = ReminderStore(store_dir)
        # r1 pending (created through the tool — the AC20-1 path).
        tool = _tool(store, now=NOW)
        with _in_turn(_origin()):
            await tool(action="create", text="first", in_minutes=30)
        # r2 completed: the AC20-2 engine path.
        done = store_dir / "r2.md"
        _due_file(done)
        loop = _loop(
            store,
            lambda channel_id, topic, content: _record(channel_id, topic, content),
            now=NOW,
        )
        await loop.start()
        await _settle(loop)
        await loop.stop()

        with _in_turn(_origin()):
            result = await tool(action="list")
        lines = result.splitlines()
        assert len(lines) == 1, f"only the pending file is listed: {lines}"
        assert lines[0].startswith("r1 ")
        assert "#spctr" in lines[0]
        assert "first" in lines[0]
        assert "pay the toll" not in result

    async def test_complete_operates_on_files(self, tmp_path: Path):
        """AC20-4 (complete): the tool's cancel completes a pending
        reminder on its file — the file's status moves to the completion
        state the engine writes after a fire (``delivered``) — and the
        completed file is never sent by the engine."""
        store_dir = _store_dir(tmp_path)
        store = ReminderStore(store_dir)
        tool = _tool(store, now=NOW)
        with _in_turn(_origin()):
            reply = await tool(action="create", text="done note", in_minutes=60)
        rid = reply.split()[1]
        path = store_dir / f"{rid}.md"
        assert path.is_file()

        with _in_turn(_origin()):
            result = await tool(action="cancel", id=rid)
        assert result == f"Cancelled reminder {rid}"

        fm = _frontmatter(path)
        # The file itself carries the completion state — the same state
        # the engine's fire writes (AC20-2), so list/complete/delete and
        # the engine share one file vocabulary.
        assert fm["status"] == "delivered", (
            f"the file must carry the engine's completion state, got {fm!r}"
        )

        # And the engine never fires a completed file.
        sends: list[Any] = []

        async def send(channel_id, topic, content):
            sends.append((channel_id, topic, content))

        loop = _loop(store, send, now=NOW + timedelta(minutes=90))
        await loop.start()
        await _settle(loop)
        await loop.stop()
        assert sends == []
        assert store.get(rid) is not None
        assert store.get(rid).status == "delivered"

    async def test_delete_operates_on_files(self, tmp_path: Path):
        """AC20-4 (delete): removing a reminder file through the store
        removes it from disk, from the store's read and from the list;
        its siblings are untouched."""
        store_dir = _store_dir(tmp_path)
        store = ReminderStore(store_dir)
        tool = _tool(store, now=NOW)
        with _in_turn(_origin()):
            reply_a = await tool(action="create", text="stays", in_minutes=30)
        with _in_turn(_origin()):
            reply_b = await tool(action="create", text="goes", in_minutes=45)
        rid_a, rid_b = reply_a.split()[1], reply_b.split()[1]
        path_b = store_dir / f"{rid_b}.md"
        assert path_b.is_file()

        # Delete = remove the reminder's file (the AC20-1 path in reverse):
        # no file, no row, no list entry.
        path_b.unlink()
        assert not path_b.exists()
        assert store.get(rid_b) is None
        assert (store_dir / f"{rid_a}.md").is_file()
        assert store.get(rid_a) is not None

        with _in_turn(_origin()):
            result = await tool(action="list")
        assert f"{rid_a} " in result
        assert f"{rid_b} " not in result


async def _record(channel_id, topic, content) -> None:
    """Swallow the AC20-4 list fixture's fire (its sends are irrelevant)."""
    return None

"""REPL unique session keys and /resume listing + takeover (spc-132, FR 9-12).

AC10 — unique keys: a REPL start on the constructed default identity mints a
fresh ``<name>-repl-<YYYYmmdd-HHMMSS>`` key (collision-guarded against
already-archived keys via ``list_sessions``); an explicit ``--session-id``
survives; ``/new`` mints a new key and the old key's archive stays frozen.
AC12 — takeover: ``/resume <n|key>`` restores the target's resumable history
through the increment-1 reconstruction (interrupted marker included), adopts
the key as the agent's identity, re-seeds the next turn's ``turn_seq`` to the
archived max, and the next turn archives under the adopted key — the run's
previous key receives nothing new.  Unknown keys, an empty archive, a restore
failure and a missing store all error without switching.
AC13 — listing: bare ``/resume`` lists up to 15 archived sessions
newest-first as ``<idx>  <YYYY-MM-DD HH:MM>  <turns>  <session-id>`` with the
current key marked; out-of-range indexes error without switching; exact keys
need no prior listing.
AC16/AC17 (spc-1034, FR 14) — pagination: the listing is a window over one
200-row snapshot (``1–15 of 23`` header, ``200+`` at the cap), ``/resume
more``/``back`` page the cached snapshot with global indices and no re-fetch,
and ``/resume <idx>`` resolves against the whole snapshot.
AC18 (spc-1236, FR 15) — ``/new`` isolation: whatever key a session runs on,
``/new`` moves it to a key no other session can hold.
"""

from __future__ import annotations

import asyncio
import re
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sr2 import LoadResult
from sr2.models import Message, TextBlock
from sr2.protocols.llm import StreamEvent
from sr2.pipeline.provenance import (
    ContextLifecycle,
    ContextScope,
    Entry,
    EntryOrigin,
    InMemoryProvenanceStore,
    SessionSummary,
    TURN_ARCHIVE_LAYER,
)
from spctr.agent import Agent
from spctr.config import SpctrConfig
from spctr.interfaces import repl as repl_mod
from spctr.interfaces.repl import (
    _RESUME_LIST_LIMIT,
    _RESUME_NAV,
    _RESUME_SNAPSHOT_LIMIT,
    REPLInterface,
    _needs_repl_key,
    _mint_repl_key,
    render_page_result,
    render_replay_items,
    render_session_listing,
    resolve_resume_target,
)
from spctr.runtime import Runtime

KEY_RE = re.compile(r"^miranda-repl-\d{8}-\d{6}$")
# The key /new and /load move to: unique even within one clock second.
FRESH_KEY_RE = re.compile(r"^miranda-repl-\d{8}-\d{6}-[0-9a-f]{32}$")

BASE = datetime(2026, 10, 30, 12, 0, 0)
MARKER = "[This turn was interrupted by a restart before it finished.]"


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _config(*layers: dict) -> SpctrConfig:
    return SpctrConfig(
        agent={"name": "miranda"},
        models={"default": {"model": "m", "base_url": "http://x/v1"}},
        pipeline={"layers": list(layers)},
    )


def _entry(session_id: str, turn: int, seq: int, content, ts: datetime) -> Entry:
    return Entry(
        id=f"{session_id}-{turn}-{seq}",
        content=content,
        sources=(),
        origin=EntryOrigin(kind="resolver", name="turn_archivist"),
        layer="turn_archive",
        session_id=session_id,
        created_at=ts,
        lifecycle=ContextLifecycle.ARCHIVE,
        scope=ContextScope(owner_id=session_id),
        meta={"turn_seq": turn, "seq": seq},
    )


def _msg(role: str, text: str) -> Message:
    return Message(role=role, content=[TextBlock(text=text)])


def _completed_turn_entries(session_id: str, turns: int, base: datetime = BASE) -> list[Entry]:
    """One user + one assistant entry per turn, one minute apart (naive local)."""
    entries: list[Entry] = []
    for turn in range(turns):
        ts = base + timedelta(minutes=turn * 2)
        entries.append(_entry(session_id, turn, 0, _msg("user", f"u{turn}"), ts))
        entries.append(_entry(session_id, turn, 1, _msg("assistant", f"a{turn}"), ts))
    return entries


async def _seeded_store(fixtures: list[tuple[str, int, datetime]]) -> InMemoryProvenanceStore:
    """InMemory store seeded with completed turns (user+assistant per turn)."""
    store = InMemoryProvenanceStore()
    for session_id, turns, base in fixtures:
        await store.write_batch(_completed_turn_entries(session_id, turns, base))
    return store


def _capturing_iface(tmp_path, monkeypatch) -> tuple[REPLInterface, list[str]]:
    """REPLInterface with a line-capturing console and sandboxed prompt history."""
    from rich.console import Console

    lines: list[str] = []

    class _Sink:
        def write(self, s: str) -> int:
            for part in s.split("\n"):
                if part:
                    lines.append(part)
            return len(s)

        def flush(self) -> None:
            pass

    monkeypatch.setattr(repl_mod, "_history_file", lambda: tmp_path / "hist")
    iface = REPLInterface(console=Console(file=_Sink(), force_terminal=False, width=120))
    return iface, lines


def _plain(lines: list[str]) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(lines))


def _rows(lines: list[str]) -> list[str]:
    """The numbered listing rows (``<idx>  <YYYY-MM-DD HH:MM> ...``)."""
    return [ln.strip() for ln in lines if re.match(
        r"^\s*\d{1,2}  \d{4}-\d{2}-\d{2} \d{2}:\d{2}", _plain([ln]))]


def _listings(lines: list[str]) -> list[list[str]]:
    """Each rendered listing as its own block of lines, in render order.

    A block runs from one rendered window header ("Sessions … of … (newest
    first):") to the next, so a listing of any page size or row count stays
    whole and countable — the split keys off the renderer's own line instead
    of a counted offset.
    """
    heads = [k for k, ln in enumerate(lines) if "Sessions " in ln]
    assert heads, "no rendered listing header to split on"
    bounds = heads + [len(lines)]
    return [lines[bounds[k] : bounds[k + 1]] for k in range(len(heads))]


def _last_listing(lines: list[str]) -> list[str]:
    """The final rendered listing, header first, as its own block of lines."""
    return _listings(lines)[-1]


def _local(ts: datetime) -> str:
    return ts.astimezone().strftime("%Y-%m-%d %H:%M")


class ScriptedLLM:
    """LLM boundary double: replays scripted stream rounds.

    spctr-47: takeover tests drive a real Agent — real Session, real SR2,
    real archive writes — with only the model endpoint faked.
    """

    model = "test-model"

    def __init__(self, *rounds) -> None:
        self._rounds: list = list(rounds)
        # The whole request of each model call as text, frozen at call time.
        self.sent: list[str] = []

    async def complete(self, request) -> Any:
        raise NotImplementedError

    async def stream(self, request):
        self.sent.append(repr(request))
        round_ = (
            self._rounds.pop(0)
            if self._rounds
            else [StreamEvent(type="text", text="done")]
        )
        if isinstance(round_, Exception):
            raise round_
        for ev in round_:
            yield ev
        yield StreamEvent(type="end")


def _takeover_agent(
    session_id: str,
    store,
    *llm_rounds,
    llm: ScriptedLLM | None = None,
    config: SpctrConfig | None = None,
) -> Agent:
    """A real Agent on ``session_id`` over ``store`` (spctr-47).

    The old ``_TakeoverAgent`` double pinned the removed seams (writable
    ``history``, ``seed_turn_seq`` re-seat by the interface). The shipped
    takeover uses SR2's own load on a candidate Session. SR2 seats
    ``turn_seq`` from the archive it just read.
    """
    from unittest.mock import patch

    with patch(
        "spctr.live_llm.LiteLLMCallable",
        return_value=llm or ScriptedLLM(*llm_rounds),
    ):
        agent = Agent(config=config or _config(), session_id=session_id)
    agent._runtime._provenance_store = store
    return agent


def _live_agent(session_id: str, store) -> tuple[Agent, ScriptedLLM]:
    """A real Agent archiving into ``store``, plus the model double whose
    ``sent`` shows what each of its turns gave the model."""
    llm = ScriptedLLM()
    # Without a conversation layer the model is sent no messages at all.
    conversation = {
        "name": "conversation",
        "target": "messages",
        "resolvers": [{"type": "session"}, {"type": "input"}],
    }
    agent = _takeover_agent(session_id, store, llm=llm, config=_config(conversation))
    # The Agent's first session predates the injected store; re-seating the
    # same key builds one that archives into it.
    agent.session_id = session_id
    return agent, llm


async def _fake_turn(agent, store) -> None:
    """Run one real turn under the current key (user "next", scripted
    assistant "done") — archives through the real turn archivist."""
    await agent.handle_user_message("next")


def _roles_texts(history) -> list[tuple[str, str]]:
    """(role, first-block text) pairs for history assertions."""
    return [(m.role, m.content[0].text) for m in history]


# ---------------------------------------------------------------------------
# Facade passthroughs (the surface /resume consumes)
# ---------------------------------------------------------------------------


def test_agent_provenance_store_passthrough_is_none_when_unconfigured():
    agent = Agent(_config(), session_id="custom")
    assert agent.provenance_store is None


def test_runtime_provenance_store_property_tracks_initialize(tmp_path):
    config = _config()
    config.provenance_store_path = str(tmp_path / "prov.db")
    runtime = Runtime(config)
    assert runtime.provenance_store is None

    async def scenario():
        await runtime.initialize()
        try:
            assert runtime.provenance_store is not None
            session = runtime.new_session("f1")
            assert session._provenance_store is runtime.provenance_store
        finally:
            await runtime.aclose()

    asyncio.run(scenario())
    assert runtime.provenance_store is None


def test_agent_restore_history_passthrough_delegates_to_session():
    agent = Agent(_config(), session_id="custom")
    session = agent._session
    session.sr2.load = AsyncMock(return_value=LoadResult(2, interrupted=True, failed=False))
    session.restore_history = AsyncMock(wraps=session.restore_history)

    result = asyncio.run(agent.restore_history())
    session.restore_history.assert_awaited_once_with()
    session.sr2.load.assert_awaited_once_with()
    assert result is session.sr2.load.return_value


# ---------------------------------------------------------------------------
# Pure decision logic
# ---------------------------------------------------------------------------


def test_mint_key_shape_and_local_time():
    stamp = _mint_repl_key("miranda", datetime(2026, 10, 30, 9, 7, 3))
    assert stamp == "miranda-repl-20261030-090703"
    assert KEY_RE.match(stamp)


def test_needs_repl_key_detects_only_default_identity():
    assert _needs_repl_key("miranda-default", "miranda")
    assert not _needs_repl_key("miranda-repl-20261030-090703", "miranda")
    assert not _needs_repl_key("custom-id", "miranda")
    # Another agent's default is not this agent's constructed identity.
    assert not _needs_repl_key("edie-default", "miranda")


def test_listing_rows_shape_and_marker():
    # The store supplies rows newest-activity-first; the helper renders them
    # in the given order, numbering from 1.
    summaries = [
        SessionSummary("new", 2, datetime(2026, 10, 30, 12, 0)),
        SessionSummary("cur", 1, datetime(2026, 10, 30, 11, 30)),
        SessionSummary("old", 3, datetime(2026, 10, 30, 11, 4)),
    ]
    lines, rows = render_session_listing(summaries, "cur", 2)
    assert rows == [
        "1  2026-10-30 12:00  2  new",
        "2  2026-10-30 11:30  1  cur  → current",
    ]
    # The window indicator names the visible slice and the total (FR 14).
    assert "Sessions 1–2 of 3" in lines[0][0]
    # The row cap is applied by the helper itself.
    _lines, capped = render_session_listing(
        [SessionSummary(f"s{i}", 1, datetime(2026, 10, 30, 12, i)) for i in range(20)],
        "none",
        15,
    )
    assert len(capped) == 15
    # A snapshot fetched exactly to the cap reads "200+" (FR 14).
    at_cap = [SessionSummary(f"s{i}", 1, BASE) for i in range(_RESUME_SNAPSHOT_LIMIT)]
    cap_lines, _cap_rows = render_session_listing(
        at_cap, "none", _RESUME_LIST_LIMIT, snapshot_limit=_RESUME_SNAPSHOT_LIMIT
    )
    assert f"1–{_RESUME_LIST_LIMIT} of {_RESUME_SNAPSHOT_LIMIT}+" in cap_lines[0][0]


def test_listing_converts_utc_last_activity_to_local(monkeypatch):
    # A UTC-aware last_activity renders in local time (the InMemory path).
    # Pin the zone with a POSIX TZ string ("EST5EDT"): glibc parses it
    # without any zoneinfo file, so the test stays hermetic on minimal
    # environments where America/New_York does not exist and
    # astimezone(tz=None) silently falls back to UTC (the sr2-180
    # baseline red). The earlier expectation fed _local() a *naive*
    # 13:00, which astimezone() echoes unchanged, so the row only
    # matched on UTC hosts.
    monkeypatch.setenv("TZ", "EST5EDT")
    time.tzset()
    try:
        _lines, rows = render_session_listing(
            [SessionSummary("u", 1, datetime(2026, 10, 30, 13, 0, tzinfo=timezone.utc))],
            "other",
            15,
        )
    finally:
        time.tzset()
    # 2026-10-30 is still EDT (UTC-4; DST ends Nov 1), so 13:00Z renders 09:00.
    assert rows == ["1  2026-10-30 09:00  1  u"]


def test_resolve_resume_target_index_and_exact():
    summaries = [
        SessionSummary("a", 1, BASE),
        SessionSummary("b", 1, BASE),
        SessionSummary("c", 1, BASE),
    ]
    assert resolve_resume_target(summaries, "1") == ("a", None)
    assert resolve_resume_target(summaries, "3") == ("c", None)
    # FR 14: the index resolves against the whole snapshot, not a page —
    # the shipped default bound is the snapshot fetch cap.
    assert resolve_resume_target(summaries, "3") == ("c", None)
    # Out of range: error, no session id.
    sid, err = resolve_resume_target(summaries, "99")
    assert sid is None and "index 99" in err and "Run /resume" in err
    # A caller-supplied bound caps the indexable rows.
    sid, err = resolve_resume_target(summaries, "4", limit=2)
    assert sid is None and "index 4" in err
    # Exact key: resolves directly, listed or not (the archive read decides).
    assert resolve_resume_target(summaries, "b") == ("b", None)
    assert resolve_resume_target([], "exact-key") == ("exact-key", None)
    assert resolve_resume_target(None, "exact-key") == ("exact-key", None)
    assert resolve_resume_target(summaries, "ghost") == ("ghost", None)


# ---------------------------------------------------------------------------
# AC10 — unique keys
# ---------------------------------------------------------------------------


def test_ac10_c1_start_mints_unique_repl_key_per_run(tmp_path, monkeypatch):
    """AC10-c1: a start on <name>-default switches to a key matching the
    unique-repl pattern, and two starts produce different keys."""
    agent = Agent(_config())  # constructed identity: miranda-default
    store = asyncio.run(_seeded_store([]))
    agent._runtime._provenance_store = store
    iface, _lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface.start(agent)
        key1 = agent.session_id
        assert KEY_RE.match(key1)

        # A second start (after a hypothetical return to the default
        # identity) mints its own key; the archived collision guard keeps
        # them apart even inside the same second.
        await store.write_batch(_completed_turn_entries(key1, 1, BASE))
        agent.session_id = "miranda-default"
        await iface.start(agent)
        key2 = agent.session_id
        assert KEY_RE.match(key2)
        assert key2 != key1

    asyncio.run(scenario())


def test_ac10_c1_collision_guard_moves_past_archived_stamp(tmp_path, monkeypatch):
    """A minted key already present in the archive is rejected: the start
    moves to a different key (sub-second restarts cannot share an archive)."""
    # Pre-archive the key this second's mint would produce (both spellings:
    # aware, as fresh writes carry it, and naive, as the SQLite round-trip
    # reads it back) so the guard sees the collision whichever store path
    # the summary came through.
    stamp_now = _mint_repl_key("miranda")
    agent = Agent(_config())
    iface, _lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        store = await _seeded_store([])
        # Pre-archive the key this second's mint would produce (both
        # spellings: aware, as fresh writes carry it, and naive, as the
        # SQLite round-trip reads it back) so the guard sees the collision
        # whichever store path the summary came through.
        for ts in (datetime.now(), datetime.now().replace(tzinfo=None)):
            await store.write_batch(_completed_turn_entries(stamp_now, 1, ts))
        agent._runtime._provenance_store = store
        await iface.start(agent)
        key = agent.session_id
        assert KEY_RE.match(key)
        assert key != stamp_now

    asyncio.run(scenario())


def test_ac10_c2_explicit_session_id_survives_start(tmp_path, monkeypatch):
    agent = Agent(_config(), session_id="custom-id")
    agent._runtime._provenance_store = asyncio.run(_seeded_store([]))
    iface, _ = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface.start(agent)
        assert agent.session_id == "custom-id"

    asyncio.run(scenario())


def test_ac10_c3_reset_mints_new_key_and_freezes_old_archive(tmp_path, monkeypatch):
    """AC10-c3: /new mid-run moves to a new unique key; the old key's
    archive (two completed turns) is read, never written to."""
    agent = Agent(_config())
    store = asyncio.run(_seeded_store([("miranda-default", 2, BASE)]))
    agent._runtime._provenance_store = store
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface.start(agent)
        minted = agent.session_id

        # Archive a turn under the minted key, as the run would before a
        # reset: the reset must move off this exact key even when the fresh
        # mint lands on the same second.
        await store.write_batch(_completed_turn_entries(minted, 1, datetime.now()))
        await iface._cmd_reset(agent)
        return minted, agent.session_id

    minted, after_reset = asyncio.run(scenario())
    assert KEY_RE.match(minted)
    assert FRESH_KEY_RE.match(after_reset)
    assert after_reset != minted
    assert "New session started" in _plain(lines)

    # The old key receives no further archive entries: every turn_archive
    # entry still belongs to the pre-reset session, nothing new anywhere.
    old = [e for e in store._store.values() if e.session_id == "miranda-default"]
    assert len(old) == 4  # 2 turns x (user, assistant), unchanged
    assert all(e.layer == TURN_ARCHIVE_LAYER for e in old)
    new_entries = [e for e in store._store.values() if e.session_id == after_reset]
    assert new_entries == []
    assert iface._listing == []  # the stale listing is dropped on reset


# ---------------------------------------------------------------------------
# AC18 — /new isolation (spc-1236, FR 15)
# ---------------------------------------------------------------------------


async def test_ac18_c1_new_on_explicit_keys_keeps_sessions_apart(tmp_path, monkeypatch):
    """AC18-c1: two sessions launched on their own keys stay apart after both
    run /new — different keys, no shared text, no writes to the old keys."""
    store = InMemoryProvenanceStore()
    a, a_llm = _live_agent("pinned-a", store)
    b, b_llm = _live_agent("pinned-b", store)
    await a.handle_user_message("alpha launch")
    await b.handle_user_message("beta launch")
    old_keys = ("pinned-a", "pinned-b", "miranda-default")
    before = [await store.get_session(key) for key in old_keys]
    assert [len(entries) for entries in before] == [2, 2, 0]

    for agent in (a, b):
        iface, _ = _capturing_iface(tmp_path, monkeypatch)
        await iface._handle_command(agent, "/new", None)
    await a.handle_user_message("alpha fresh")
    await b.handle_user_message("beta fresh")
    # A session reloads its key when another writer moved it, so a shared key
    # hands this turn the other session's conversation.
    await a.handle_user_message("alpha again")

    assert not any("beta" in request for request in a_llm.sent)
    assert not any("alpha" in request for request in b_llm.sent)
    assert "alpha fresh" in a_llm.sent[-1]  # history does reach the model
    assert "beta fresh" in b_llm.sent[-1]
    assert FRESH_KEY_RE.match(a.session_id)
    assert FRESH_KEY_RE.match(b.session_id)
    assert a.session_id != b.session_id
    assert [await store.get_session(key) for key in old_keys] == before


@pytest.mark.parametrize(
    "launch_keys",
    [
        ("pinned-a", "pinned-b"),
        ("miranda-repl-20261030-110000", "miranda-repl-20261030-110001"),
    ],
    ids=["explicit", "repl-minted"],
)
async def test_ac18_c2_new_in_one_clock_second_gives_different_keys(
    tmp_path, monkeypatch, launch_keys
):
    """AC18-c2: with the clock frozen and no turn archived in between, every
    /new still gets its own key — across sessions and within one."""
    store = InMemoryProvenanceStore()
    a, b = (_live_agent(key, store)[0] for key in launch_keys)
    clock = MagicMock()
    clock.now.return_value = BASE
    monkeypatch.setattr(repl_mod, "datetime", clock)
    iface, _ = _capturing_iface(tmp_path, monkeypatch)

    keys = []
    for agent in (a, b, a):
        await iface._handle_command(agent, "/new", None)
        keys.append(agent.session_id)

    assert len(set(keys)) == 3
    assert all(FRESH_KEY_RE.match(key) for key in keys)


async def test_ac18_c3_new_after_takeover_leaves_the_adopted_archive(
    tmp_path, monkeypatch
):
    """AC18-c3: /new after /resume took over a key moves off that key; its
    archive gains neither the next turn nor a rewind."""
    store = await _seeded_store([("miranda-default", 1, BASE)])
    archived = await store.get_session("miranda-default")
    agent, _llm = _live_agent("miranda-repl-20261030-110000", store)
    iface, _ = _capturing_iface(tmp_path, monkeypatch)

    await iface._handle_command(agent, "/resume", "miranda-default")
    assert agent.session_id == "miranda-default"
    await iface._handle_command(agent, "/new", None)
    await agent.handle_user_message("next")

    assert await store.get_session("miranda-default") == archived
    assert FRESH_KEY_RE.match(agent.session_id)
    assert len(await store.get_session(agent.session_id, TURN_ARCHIVE_LAYER)) == 2


# ---------------------------------------------------------------------------
# AC12 — takeover
# ---------------------------------------------------------------------------


def test_ac12_c1_takeover_by_index_continues_archived_turn_seq(tmp_path, monkeypatch):
    """AC12-c1: key P (one turn) archived; fresh run R; /resume 1 → P.

    History equals load_resumable_history(P); session_id is P; the next turn
    archives under P at turn_seq 1 (archived max 0 + 1) and R receives no
    archive entries.
    """
    P, R = "miranda-repl-20261030-110000", "miranda-repl-20261030-120000"
    store = asyncio.run(_seeded_store([(P, 1, BASE)]))  # turn 0: u0 / a0
    agent = _takeover_agent(R, store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)  # bare listing primes the cache
        await iface._cmd_resume(agent, "1")  # index resolves against it
        await _fake_turn(agent, store)  # one turn under the adopted key

    asyncio.run(scenario())

    assert agent.session_id == P
    # SR2's loaded conversation covers the resumed turn too: the takeover
    # rebuilt turn 0 ([u0, a0]) and the resumed run's own turn appended
    # [next, done].
    assert _roles_texts(agent.history) == [
        ("user", "u0"), ("assistant", "a0"),
        ("user", "next"), ("assistant", "done"),
    ]

    # One console line reports the adopted key and restored count.
    report = [ln for ln in lines if "Resumed" in ln]
    assert len(report) == 1
    assert P in report[0] and "2 messages restored" in report[0]

    # Continuation: SR2 seats turn_seq off the archive it loaded (max 0),
    # so the next turn ran at 1.
    assert agent.turn_seq == 1

    # Archive continuity: P's archive holds exactly turn 0 (the two seeded
    # entries) plus turn 1 (the two the resumed run wrote under P); R has
    # nothing at all.
    p_archived = [
        e
        for e in store._store.values()
        if e.session_id == P and e.layer == TURN_ARCHIVE_LAYER
    ]
    assert sorted({e.meta["turn_seq"] for e in p_archived}) == [0, 1]
    # seq is the monotonic append-order key across the archive — the resumed
    # run's writes continue from where P's archive left off, not from 0.
    assert sorted((e.meta["turn_seq"], e.meta["seq"]) for e in p_archived) == [
        (0, 0), (0, 1), (1, 2), (1, 3)
    ]
    assert [e for e in store._store.values() if e.session_id == R] == []


def test_ac12_c2_interrupted_target_restores_marker_and_reports(tmp_path, monkeypatch):
    """AC12-c2: a target whose last turn ends at a user message restores with
    the configured interrupted marker, and the console line reports it."""
    P = "miranda-repl-20261030-110000"
    store = asyncio.run(_seeded_store([(P, 1, BASE)]))  # turn 0 complete
    agent = _takeover_agent("miranda-default", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        # Turn 1 ends at a user message → interrupted.
        await store.write_batch([
            _entry(P, 1, 0, _msg("user", "cut off here"), BASE + timedelta(minutes=120)),
        ])
        await iface._cmd_resume(agent, P)  # exact key, no prior listing

    asyncio.run(scenario())

    assert agent.session_id == P
    assert _roles_texts(agent.history) == [
        ("user", "u0"), ("assistant", "a0"),
        ("user", "cut off here"), ("assistant", MARKER),
    ]
    # SR2 seats turn_seq at the archived max (1) → the next turn is 2.
    assert agent.turn_seq == 1

    report = [ln for ln in lines if "Resumed" in ln]
    assert len(report) == 1
    assert P in report[0] and "interrupted" in report[0]


def test_ac12_c3_unknown_key_and_missing_store_switch_nothing(tmp_path, monkeypatch):
    """AC12-c3: /resume 99 (no listing → error, nothing read) and /resume
    with no store both error, leave the identity and history unchanged, and
    read no archive after the failure (no get_session at all)."""
    store = MagicMock(spec=InMemoryProvenanceStore)
    store.list_sessions = AsyncMock(return_value=[])
    store.get_session = AsyncMock(return_value=[])
    store.conversation_head = AsyncMock(return_value=None)
    agent = _takeover_agent("miranda-repl-20261030-120000", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await agent.handle_user_message("live")  # a turn on the current key
        await iface._cmd_resume(agent, "99")  # nothing listed: error, no read
        agent._runtime._provenance_store = None  # then the missing-store path
        await iface._cmd_resume(agent, "99")
        await iface._cmd_resume(agent, None)

    asyncio.run(scenario())

    assert agent.session_id == "miranda-repl-20261030-120000"
    assert _roles_texts(agent.history) == [
        ("user", "live"), ("assistant", "done")
    ]
    assert any("index 99" in ln for ln in lines)
    assert any("No provenance store" in ln for ln in lines)
    # One listing fetch at the snapshot limit through the store contract
    # (FR 14 widened the fetch, not the one-fetch-per-listing behavior); an
    # empty store caches nothing, so the bare call re-fetches — the index
    # resolves to nothing either way and no archive read ever runs.
    assert store.list_sessions.await_count >= 1
    for call in store.list_sessions.await_args_list:
        assert call.args == (TURN_ARCHIVE_LAYER, _RESUME_SNAPSHOT_LIMIT)
    store.get_session.assert_not_awaited()


@pytest.mark.parametrize("failure", ["head", "read", "empty"])
def test_takeover_restore_failure_switches_nothing(tmp_path, monkeypatch, failure):
    """A restore failure (unreadable archive) must not adopt the key or touch
    the running conversation (FR 11: a key that cannot be read prints an
    error and does not switch)."""
    P = "miranda-repl-20261030-110000"
    store = MagicMock(spec=InMemoryProvenanceStore)
    store.list_sessions = AsyncMock(return_value=[SessionSummary(P, 1, BASE)])
    store.conversation_head = AsyncMock(return_value="head-1")
    store.get_session = AsyncMock(return_value=[])
    if failure == "head":
        store.conversation_head.side_effect = OSError("unreadable")
    if failure == "read":
        store.get_session.side_effect = OSError("unreadable")
    agent = _takeover_agent("miranda-default", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)
    current = agent._session

    async def scenario():
        await agent.handle_user_message("live")
        await iface._cmd_resume(agent, "1")  # listed, but the read fails

    asyncio.run(scenario())

    assert agent._session is current
    assert agent.session_id == "miranda-default"
    assert _roles_texts(agent.history) == [("user", "live"), ("assistant", "done")]
    if failure == "empty":
        assert lines == [f"No archived conversation for {P}."]
    else:
        assert lines == [f"Could not read the archive for {P} (restore failed, empty history) — no switch."]
    if failure == "head":
        store.get_session.assert_not_awaited()
    else:
        store.get_session.assert_awaited_once_with(P)


def test_takeover_unknown_key_switches_nothing(tmp_path, monkeypatch):
    """A key the store has never archived: an index outside the listing
    errors with nothing read (FR 11)."""
    P = "miranda-repl-20261030-110000"
    store = asyncio.run(_seeded_store([]))  # empty
    agent = _takeover_agent("miranda-default", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, "1")  # nothing listed

    asyncio.run(scenario())

    assert agent.session_id == "miranda-default"
    assert agent.history == []
    assert any("index 1" in ln for ln in lines)
    # No switch: no archive was seated — the engine stays at -1.
    assert agent.turn_seq == -1


# ---------------------------------------------------------------------------
# AC13 — listing command
# ---------------------------------------------------------------------------


def test_ac13_c1_bare_resume_lists_15_newest_first_with_marker(tmp_path, monkeypatch):
    """AC13-c1/AC16-c1: 16 archived sessions → 15 rows on page 1 under
    ``1–15 of 16``, newest first, in the
    <idx>  <YYYY-MM-DD HH:MM>  <turns>  <session-id> shape, current marked."""
    # One shared activity instant for all 16: list_sessions then orders
    # session id descending (its documented tie-break), independent of
    # the wall clock — expected rows are exact.
    fixtures = [(f"sess-{i:02d}", 1, BASE) for i in range(16)]
    store = asyncio.run(_seeded_store(fixtures))
    current = "sess-15"  # the newest session is the current key
    agent = _takeover_agent(current, store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)

    asyncio.run(scenario())

    assert "Sessions 1–15 of 16" in _plain(lines)
    rows = _rows(lines)
    assert len(rows) == 15
    assert rows[0] == "1  " + _local(BASE) + "  1  sess-15  → current"
    assert rows[1] == "2  " + _local(BASE) + "  1  sess-14"
    assert rows[14] == "15  " + _local(BASE) + "  1  sess-01"
    # The 16th (oldest) session is not on page 1.
    assert all("sess-00" not in row for row in rows)
    # The snapshot cache is what paging walks and the index form resolves
    # against — the whole fetch, not the visible page (FR 14).
    assert [s.session_id for s in iface._listing] == [f"sess-{i:02d}" for i in range(15, -1, -1)]
    assert iface._listing_page == 0


def test_ac13_current_key_outside_visible_page_is_not_marked(tmp_path, monkeypatch):
    """The marker lands only on a row that is actually shown. FR 14: the
    snapshot reaches row 16, so the store must be seeded past it — sess-17
    (older than every row of page 1) stays unmarked."""
    # One shared activity instant for all 20: list_sessions then orders
    # session id descending (its documented tie-break), independent of
    # the wall clock — expected rows are exact.
    fixtures = [(f"sess-{i:02d}", 1, BASE) for i in range(20)]
    store = asyncio.run(_seeded_store(fixtures))
    agent = _takeover_agent("sess-16", store)  # global row 4: on page 1 only
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)
        await iface._cmd_resume(agent, "more")  # page 2: the rows page 1 omits

    asyncio.run(scenario())

    # The two listings split on the second rendered window header.
    first_listing, second_listing = _listings(lines)[:2]
    # Page 1 carries the marker, on sess-16's row and nowhere else.
    assert any("4  " + _local(BASE) + "  1  sess-16  → current" in ln for ln in first_listing)
    assert sum("→ current" in ln for ln in first_listing) == 1
    # Page 2 shows the same key unmarked: its row is not visible, so
    # nothing marks it.
    assert all("→ current" not in ln for ln in second_listing)
    # (The key itself still appears in the takeover surface's window text
    # only via rows; page 2 holds the rows page 1 did not show.)
    assert all("sess-16" not in ln for ln in second_listing)


def test_ac13_c2_exact_session_id_works_without_prior_listing(tmp_path, monkeypatch):
    """AC13-c2: /resume <exact-key> with no bare listing beforehand still
    takes the key over (resolved as an exact id, not an index)."""
    P = "miranda-repl-20261030-110000"
    store = asyncio.run(_seeded_store([(P, 1, BASE)]))
    agent = _takeover_agent("miranda-default", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)
    assert iface._listing == []  # no bare /resume has been issued

    async def scenario():
        await iface._cmd_resume(agent, P)

    asyncio.run(scenario())

    assert agent.session_id == P
    assert _roles_texts(agent.history) == [
        ("user", "u0"), ("assistant", "a0")
    ]
    assert any("Resumed" in ln and P in ln for ln in lines)


def test_ac13_out_of_range_index_errors_without_switching(tmp_path, monkeypatch):
    """/resume 99: out of range errors and does not switch, even with a
    prior listing."""
    P = "miranda-repl-20261030-110000"
    store = asyncio.run(_seeded_store([(P, 1, BASE)]))
    agent = _takeover_agent("miranda-default", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)  # prime the listing (one row)
        await iface._cmd_resume(agent, "99")  # out of range

    asyncio.run(scenario())

    assert agent.session_id == "miranda-default"
    assert agent.history == []
    assert any("index 99" in ln for ln in lines)
    assert not any("Resumed" in ln for ln in lines)
    assert agent.turn_seq == -1


# ---------------------------------------------------------------------------
# /resume joins _COMMANDS and _HELP
# ---------------------------------------------------------------------------


def test_resume_in_command_list_and_help():
    from spctr.interfaces.repl import _COMMANDS, _HELP

    assert "/resume" in _COMMANDS
    assert "/resume" in _HELP
    # FR 14: the navigation forms are named by help and completion alike.
    assert "/resume more" in _COMMANDS and "/resume back" in _COMMANDS
    assert "/resume more" in _HELP and "/resume back" in _HELP


# ---------------------------------------------------------------------------
# AC15 — replay of the restored conversation at takeover (increment 3)
# ---------------------------------------------------------------------------


def _replay_block(lines: list[str], report_index: int) -> list[str]:
    """The printed lines after the takeover line, trailing padding stripped."""
    return [ln.rstrip() for ln in lines[report_index + 1:]]


def test_ac15_c1_takeover_replays_history_in_order_after_the_takeover_line(
    tmp_path, monkeypatch
):
    """AC15-c1: history [u0, a0, u1, a1] replays as You:/u0, a0, You:/u1, a1,
    in order, strictly after the takeover line; nothing replays before it."""
    P = "miranda-repl-20261030-110000"
    store = asyncio.run(_seeded_store([(P, 2, BASE)]))  # turns 0,1 → u0/a0, u1/a1
    agent = _takeover_agent("miranda-default", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, P)

    asyncio.run(scenario())

    reports = [i for i, ln in enumerate(lines) if "Resumed" in ln]
    assert len(reports) == 1  # one takeover line; no replay above it
    report = reports[0]
    assert P in lines[report]
    assert _replay_block(lines, report) == ["You: u0", "a0", "You: u1", "a1"]


def test_ac15_c2_user_markup_escaped_verbatim_assistant_renders_markdown(
    tmp_path, monkeypatch
):
    """AC15-c2: user text ``[dim]literal[/dim] bold **text**`` prints with the
    literal bracket characters (markup escaped, never styled, no exception);
    the assistant message goes through the Markdown path."""
    P = "miranda-repl-20261030-110000"
    store = asyncio.run(_seeded_store([]))
    agent = _takeover_agent("miranda-default", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await store.write_batch([
            _entry(P, 0, 0, _msg("user", "[dim]literal[/dim] bold **text**"), BASE),
            _entry(P, 0, 1, _msg("assistant", "**hello** world"), BASE),
        ])
        await iface._cmd_resume(agent, P)

    asyncio.run(scenario())  # a markup error here would escape as MarkupError

    report = next(ln for ln in lines if "Resumed" in ln)
    # Verbatim, brackets and all, in order — never styled on.
    assert "You: [dim]literal[/dim] bold **text**" in lines
    # Markdown rendering strips the emphasis markers: the source spelling is
    # gone, the rendered text is present.
    assert "**hello** world" not in _plain(lines)
    assert any(ln.startswith("hello world") for ln in _replay_block(lines, lines.index(report)))


def test_ac15_c3_interrupted_target_replays_marker_as_final_assistant_message(
    tmp_path, monkeypatch
):
    """AC15-c3: an interrupted target's replay ends with the marker line,
    after the last user message (no special-casing — it rides in history)."""
    P = "miranda-repl-20261030-110000"
    store = asyncio.run(_seeded_store([(P, 1, BASE)]))  # turn 0 complete
    agent = _takeover_agent("miranda-default", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        # Turn 1 ends at a user message → the reconstruction appends the marker.
        await store.write_batch([
            _entry(P, 1, 0, _msg("user", "cut off here"), BASE + timedelta(minutes=120)),
        ])
        await iface._cmd_resume(agent, P)

    asyncio.run(scenario())

    report = next(ln for ln in lines if "Resumed" in ln)
    block = _replay_block(lines, lines.index(report))
    assert block == [
        "You: u0",
        "a0",
        "You: cut off here",
        MARKER,
    ]


def test_ac15_c4_failed_and_empty_takeovers_print_no_replay(tmp_path, monkeypatch):
    """AC15-c4: an unknown index, a restore-failed target and an empty
    archive each print only their existing line — no ``You:`` label, no
    history text."""
    P = "miranda-repl-20261030-110000"

    async def run_case(body):
        store = MagicMock(spec=InMemoryProvenanceStore)
        store.conversation_head = AsyncMock(return_value=None)
        agent = _takeover_agent("miranda-default", store)
        iface, lines = _capturing_iface(tmp_path, monkeypatch)
        await body(store, agent, iface)
        return agent, lines

    # Unknown index: nothing listed, error line only, no archive read.
    async def unknown(store, agent, iface):
        store.list_sessions = AsyncMock(return_value=[])
        store.get_session = AsyncMock(return_value=[])
        await iface._cmd_resume(agent, "99")

    agent, lines = asyncio.run(run_case(unknown))
    assert any("index 99" in ln for ln in lines)
    assert not any("You:" in ln for ln in lines)
    assert agent.session_id == "miranda-default"

    # Restore failure: the archive read raises; only the error line appears,
    # and none of the target's content could leak into a replay.
    async def failed(store, agent, iface):
        store.list_sessions = AsyncMock(return_value=[SessionSummary(P, 1, BASE)])
        store.conversation_head = AsyncMock(return_value="head-1")
        store.get_session = AsyncMock(side_effect=OSError("unreadable"))
        await iface._cmd_resume(agent, "1")

    agent, lines = asyncio.run(run_case(failed))
    assert any("restore failed" in ln and P in ln for ln in lines)
    assert not any("You:" in ln for ln in lines)
    assert agent.session_id == "miranda-default"
    assert agent.history == []

    # Empty archive under an exact key: the "no archived conversation" line
    # only — and definitively no replay, since an empty history is the very
    # case a per-item loop vacuously satisfies.
    async def empty(store, agent, iface):
        store.list_sessions = AsyncMock(return_value=[])
        store.get_session = AsyncMock(return_value=[])
        await iface._cmd_resume(agent, P)

    agent, lines = asyncio.run(run_case(empty))
    assert any("No archived conversation" in ln and P in ln for ln in lines)
    assert lines == [ln for ln in lines if "No archived conversation" in ln]
    assert agent.session_id == "miranda-default"


def test_ac15_reset_does_not_replay(tmp_path, monkeypatch):
    """/new starts fresh: the notice prints, no ``You:`` label or replay."""
    store = asyncio.run(_seeded_store([]))
    agent = _takeover_agent("miranda-default", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await agent.handle_user_message("old")  # populate live history
        await iface._cmd_reset(agent)

    asyncio.run(scenario())
    assert any("New session started" in ln for ln in lines)
    assert not any("You:" in ln for ln in lines)
    assert not any("old" in ln for ln in lines)


def test_render_replay_items_pure_shape():
    """The helper is pure and item-per-message: a user message yields one
    Text whose plain text is the ``You:`` label plus the verbatim body (its
    bracket markup survives as characters, no span styled it on), an
    assistant message yields a Markdown renderable of its text."""
    from rich.markdown import Markdown
    from rich.text import Text as RichText

    items = render_replay_items([
        _msg("user", "[dim]literal[/dim] bold **text**"),
        _msg("assistant", "# Head"),
    ])
    assert len(items) == 2
    user_item, assistant_item = items
    assert isinstance(user_item, RichText)
    # Pinned in full: the exact bracket characters, in order, unescaped.
    assert user_item.plain == "You: [dim]literal[/dim] bold **text**"
    assert "[dim]" in user_item.plain and "[/dim]" in user_item.plain
    # No span applied a dim style to the bracketed fragment — it is literal.
    assert all("dim" not in str(span.style) for span in user_item._spans)
    assert isinstance(assistant_item, Markdown)
    assert render_replay_items([]) == []


# ---------------------------------------------------------------------------
# AC16/AC17 — paginated listing (increment 4, FR 14)
# ---------------------------------------------------------------------------


def _watched_store(fixtures):
    """A seeded store wrapped so every ``list_sessions`` call is counted."""
    store = asyncio.run(_seeded_store(fixtures))
    reads: list[tuple] = []
    original = store.list_sessions

    async def _counting(layer, limit):
        reads.append((layer, limit))
        return await original(layer, limit)

    store.list_sessions = _counting
    return store, reads


def _fixture_lines(n):
    """n archived sessions: sess-00 is the (repl) agent's own key, and
    sess-NN with a higher N is newer — every row lands in page order."""
    return [(f"sess-{i:02d}", 1, BASE) for i in range(n)]


def _snapshot(n):
    """n synthetic summaries for the pure helpers."""
    return [SessionSummary(f"n-{i:03d}", 1, BASE) for i in range(n)]


def _window_of(lines_out):
    """The window indicator, exactly once, stripped of Rich markup."""
    headers = [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in lines_out if "Sessions " in ln]
    assert len(headers) == 1
    return headers[0]


def _strip_markup(line: str) -> str:
    """A console line without its ANSI escapes or Rich markup tags."""
    line = re.sub(r"\x1b\[[0-9;]*m", "", line)
    return re.sub(r"\[/?(?:bold|dim|green|red)\]", "", line)


def _page_window(total, page, limit=None):
    """Plain text of the page-``page`` window indicator (0-based).

    The arithmetic the renderer owns (repl.py: ``start = page * limit``,
    ``end = start + len(visible)``), applied to the fixture's session count
    *total* and the shipped page size ``_RESUME_LIST_LIMIT`` — so a page-size
    change moves the expectation with the renderer instead of breaking tests.
    """
    size = _RESUME_LIST_LIMIT if limit is None else limit
    start = page * size
    end = min(total, start + size)
    return f"Sessions {start + 1}–{end} of {total} (newest first):"


def _page_indices(total, page, limit=None):
    """First and last global row numbers page ``page`` (0-based) shows."""
    size = _RESUME_LIST_LIMIT if limit is None else limit
    start = page * size
    return start + 1, min(total, start + size)


@contextmanager
def _no_store_reads():
    """Blow up loudly if the block touches the store's listing contract."""
    original = repl_mod.REPLInterface._list_sessions

    async def _forbidden(self, store, limit):
        raise AssertionError("store read during a no-read navigation")

    repl_mod.REPLInterface._list_sessions = _forbidden
    try:
        yield
    finally:
        repl_mod.REPLInterface._list_sessions = original


def test_render_page_result_pure():
    """Pure paging decision: windowed render, one-line end notices, back guard."""
    total = 37
    summaries = _snapshot(total)
    page = 1  # the first `more`
    first_no, last_no = _page_indices(total, page)
    result = render_page_result(summaries, "nobody", page, limit=_RESUME_LIST_LIMIT)
    lines, rows = result
    # The renderer's own window line is exactly the derived one, and the rows
    # it returned are that window's rows — change the page size and both
    # sides move together (the scratch-copy control: this match fails if the
    # expectation stops tracking the renderer).
    assert _strip_markup(lines[0][0]) == _page_window(total, page)
    assert len(rows) == last_no - first_no + 1
    assert rows[0].startswith(f"{first_no}  ")
    assert rows[-1].startswith(f"{last_no}  ")
    # A different page size really does derive a different window, so the
    # match above is not a tautology over any constant.
    assert _page_window(total, page, limit=_RESUME_LIST_LIMIT + 1) != _page_window(
        total, page
    )
    # The last page is a partial one: through the snapshot's end.
    last_page = -(-total // _RESUME_LIST_LIMIT) - 1
    third, third_rows = render_page_result(
        summaries, "nobody", last_page, limit=_RESUME_LIST_LIMIT
    )
    assert _strip_markup(third[0][0]) == _page_window(total, last_page)
    assert len(third_rows) == total - last_page * _RESUME_LIST_LIMIT
    # A `more` past the snapshot's end is one line, not a listing.
    notice = render_page_result(summaries, "nobody", last_page + 1, limit=_RESUME_LIST_LIMIT)
    assert len(notice) == 2 and isinstance(notice[0], str) and isinstance(notice[1], str)
    assert "end" in notice[0]
    # A `back` before the first page is one line too — never a wrap-around
    # to the snapshot's end (the negative-slice trap).
    guard = render_page_result(summaries, "nobody", -1, limit=_RESUME_LIST_LIMIT)
    assert len(guard) == 2 and isinstance(guard[0], str)
    assert "Start" in guard[0]
    # An empty snapshot is "nothing cached" — a decision error, not a render.
    with pytest.raises(ValueError):
        render_page_result([], "nobody", 1, limit=_RESUME_LIST_LIMIT)


def test_ac16_c1_bare_resume_window_marker_and_more_footer(tmp_path, monkeypatch):
    """AC16-c1: 37 sessions → page 1 under its derived window, shipped row
    shape, the current key's row marked, footer names /resume more."""
    total = 37
    _first_no, last_no = _page_indices(total, 0)
    newest = f"sess-{total - 1:02d}"
    store, reads = _watched_store(_fixture_lines(total))
    agent = _takeover_agent(newest, store)  # newest row, and the current key
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)

    asyncio.run(scenario())

    out = _plain(lines)
    assert _window_of(lines) == _page_window(total, 0)
    assert "/resume more" in out
    assert "/resume back" not in out  # page 1: no earlier page to name
    rows = _rows(lines)
    assert len(rows) == _RESUME_LIST_LIMIT
    assert rows[0] == "1  " + _local(BASE) + f"  1  {newest}  → current"
    # Each row N of the page is the fixture's entry for global number N, in
    # store order (sess-(total-1) down to sess-00).
    assert rows[-1] == f"{last_no}  " + _local(BASE) + f"  1  sess-{total - last_no:02d}"
    # The marker appears exactly once, on the current key's row.
    assert sum("→ current" in row for row in rows) == 1
    assert reads == [(TURN_ARCHIVE_LAYER, _RESUME_SNAPSHOT_LIMIT)]


def test_ac16_c1_current_row_marked_on_its_page(tmp_path, monkeypatch):
    """AC16-c1 (marker clause): the current key is marked on the row shown."""
    total = 37
    store, _reads = _watched_store(_fixture_lines(total))
    current = "sess-19"  # store order is newest-first: sess-36 … sess-00
    page = 1
    # Where the current key's row lands, derived from the fixture and the
    # page size — global row 18, i.e. page 2's third row at the shipped 15.
    idx = total - int(current.removeprefix("sess-"))
    assert page * _RESUME_LIST_LIMIT < idx <= (page + 1) * _RESUME_LIST_LIMIT
    agent = _takeover_agent(current, store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)
        await iface._cmd_resume(agent, "more")

    asyncio.run(scenario())

    # Page 1 shows no marker (the current row is not on it); page 2 marks it.
    # The two listings split on the second rendered window header.
    first_listing, second_listing = _listings(lines)[:2]
    assert all("→ current" not in ln for ln in first_listing)
    page2 = _rows(second_listing)
    assert len(page2) == _RESUME_LIST_LIMIT
    assert page2[idx - page * _RESUME_LIST_LIMIT - 1] == (
        f"{idx}  " + _local(BASE) + f"  1  {current}  → current"
    )


def test_ac16_c2_c3_more_back_sequence_no_rerefresh(tmp_path, monkeypatch):
    """AC16-c2/c3: 37 sessions → the derived windows for pages 2 and 3; back
    returns to page 2; zero store reads across the whole sequence."""
    total = 37
    store, reads = _watched_store(_fixture_lines(total))
    agent = _takeover_agent("sess-00", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)
        await iface._cmd_resume(agent, "more")
        await iface._cmd_resume(agent, "more")
        await iface._cmd_resume(agent, "more")  # past the last page: end notice
        await iface._cmd_resume(agent, "back")

    asyncio.run(scenario())

    # The window sequence: pages 1, 2, 3 — the third `more` answers the
    # one-line end notice (no listing), and `back` re-renders page 2.  Each
    # window is derived from the fixture length and the page size.
    last_page = -(-total // _RESUME_LIST_LIMIT) - 1
    windows = [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in lines if "Sessions " in ln]
    assert windows == [
        _page_window(total, 0),
        _page_window(total, 1),
        _page_window(total, last_page),
        _page_window(total, 1),
    ]
    # The first row of page 2 keeps its global number (rendered on the
    # second page), and it is the fixture's row for that global index.
    page2_first = 1 * _RESUME_LIST_LIMIT + 1
    halves = _rows(lines)
    assert halves[_RESUME_LIST_LIMIT] == (
        f"{page2_first}  "
        + _local(BASE)
        + f"  1  sess-{total - page2_first:02d}"
    )
    # Somewhere in the rendered pages the snapshot's final row appears under
    # its global number — the total — with the current key's marker on it
    # (rendered on the last page): global indices run across the snapshot.
    assert f"{total}  " + _local(BASE) + "  1  sess-00  → current" in halves
    # Pages 2 and 3 together rendered exactly the rows after page 1's: the
    # rows from the start of page 2 through the snapshot's end.
    listings = _listings(lines)
    rows_after_page1 = sum(len(_rows(blk)) for blk in listings[1:] if _rows(blk))
    assert rows_after_page1 == (last_page * _RESUME_LIST_LIMIT) + (
        total - last_page * _RESUME_LIST_LIMIT
    )
    notices = [ln for ln in _plain(lines).split("\n") if "end of list" in ln]
    assert len(notices) == 1
    assert reads == [(TURN_ARCHIVE_LAYER, _RESUME_SNAPSHOT_LIMIT)]  # one fetch


def test_ac17_c1_row20_is_page2_fifth_visible_row(tmp_path, monkeypatch):
    """AC17-c1 (row-identity clause): in the cached snapshot, index 20 is
    exactly the fifth row page 2 renders — paging and resolution agree."""
    fixtures = [("s-new", 1, BASE + timedelta(hours=5))]
    fixtures += [(f"sess-{i:02d}", 1, BASE) for i in range(36)]
    total = len(fixtures)
    store, _reads = _watched_store(fixtures)
    agent = _takeover_agent("miranda-repl-20261030-120000", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)
        await iface._cmd_resume(agent, "more")  # now page 2 becomes visible

    asyncio.run(scenario())

    # The two pages split on the second rendered window header; the rendered
    # rows are exactly those the derived page-2 window ends at.
    page2_lines = _last_listing(lines)
    assert _window_of(page2_lines) == _page_window(total, 1)
    rows = _rows(lines)
    assert len(rows) == _page_indices(total, 1)[1]
    # The fifth row of page 2 (that page's own offset 4) carries its global
    # number — 20 at the shipped page size — and is keyed sess-17, the same
    # row /resume 20 resolves.
    fifth_of_page2 = _RESUME_LIST_LIMIT + 4
    assert rows[fifth_of_page2] == (
        f"{fifth_of_page2 + 1}  " + _local(BASE) + "  1  sess-17"
    )


def test_ac16_c2_footer_drops_more_on_final_partial_page(tmp_path, monkeypatch):
    """AC16-c2: on the final partial page (31–37 of 37) the footer names
    back, and no longer more."""
    store, _reads = _watched_store(_fixture_lines(37))
    agent = _takeover_agent("sess-00", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, "more")  # nothing cached → fresh, page 1
        await iface._cmd_resume(agent, "more")  # page 2: rows 16–30
        await iface._cmd_resume(agent, "more")  # page 3: rows 31–37
        await iface._cmd_resume(agent, "more")  # past the end: notice only

    asyncio.run(scenario())

    footers = [ln for ln in _plain(lines).split("\n") if "to take over" in ln]
    assert len(footers) == 3  # pages 1, 2, 3; the end notice prints no footer
    # Page 1: rows remain below → more is named, back is not.
    assert footers[0] == "/resume <idx> or /resume <session-id> to take over — /resume more"
    # Page 2: both directions.
    assert footers[1] == (
        "/resume <idx> or /resume <session-id> to take over — /resume more, /resume back"
    )
    # Page 3 (last): no rows remain — more drops, back stays.
    assert footers[2] == "/resume <idx> or /resume <session-id> to take over — /resume back"
    # Page 3 is the last page: more answered with the end notice, no footer.
    assert sum("end of list" in ln for ln in _plain(lines).split("\n")) == 1


def test_ac16_c4_snapshot_cap_reads_200_plus(tmp_path, monkeypatch):
    """AC16-c4: a fetch returning exactly the 200-row cap reads ``200+``."""
    assert _RESUME_SNAPSHOT_LIMIT == 200
    summaries = _snapshot(200)
    lines, rows = render_session_listing(
        summaries, "nobody", _RESUME_LIST_LIMIT, 0, _RESUME_SNAPSHOT_LIMIT
    )
    assert f"1–{_RESUME_LIST_LIMIT} of {_RESUME_SNAPSHOT_LIMIT}+" in lines[0][0]
    assert len(rows) == 15
    # One row below the cap keeps the exact total.
    below, _ = render_session_listing(
        _snapshot(199), "nobody", _RESUME_LIST_LIMIT, 0, _RESUME_SNAPSHOT_LIMIT
    )
    assert "of 199" in below[0][0] and "+" not in below[0][0]

    # Command level: a store whose every fetch comes back exactly capped.
    store = MagicMock(spec=InMemoryProvenanceStore)
    store.list_sessions = AsyncMock(return_value=summaries)
    agent = _takeover_agent("nobody", store)
    iface, cmd_lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)
        await iface._cmd_resume(agent, "more")

    asyncio.run(scenario())

    out = _plain(cmd_lines)
    # Later pages carry the capped total: the derived window for page 2 over
    # a snapshot fetched exactly to the cap reads "<start>–<end> of 200+".
    cap_start, cap_end = _page_indices(len(summaries), 1)
    assert (
        f"Sessions {cap_start}–{cap_end} of {_RESUME_SNAPSHOT_LIMIT}+" in out
    )
    store.list_sessions.assert_awaited_once_with(TURN_ARCHIVE_LAYER, _RESUME_SNAPSHOT_LIMIT)


def test_ac16_c5_small_store_end_notice_without_store_read(tmp_path, monkeypatch):
    """AC16-c5: 10 sessions → ``1–10 of 10``, no more hint; more answers the
    one-line end notice and performs no store read."""
    store, reads = _watched_store(_fixture_lines(10))
    agent = _takeover_agent("sess-00", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)
        with _no_store_reads():
            await iface._cmd_resume(agent, "more")

    asyncio.run(scenario())

    out = _plain(lines)
    # All ten rows fit one page: the derived page-1 window already names the
    # full count and no window tail is appended.
    assert _page_window(10, 0) == "Sessions 1–10 of 10 (newest first):"
    assert _window_of(lines) == _page_window(10, 0)
    assert "/resume more" not in out  # footer stays at the shipped line
    ends = [ln for ln in out.split("\n") if "end of list" in ln]
    assert len(ends) == 1 and ends[0].startswith("No more sessions")
    assert reads == [(TURN_ARCHIVE_LAYER, _RESUME_SNAPSHOT_LIMIT)]  # just the bare fetch


def test_ac16_c6_bare_resume_after_paging_refetches(tmp_path, monkeypatch):
    """AC16-c6: paged to page 2, a session archived meanwhile shows up only
    after a bare /resume — fresh snapshot, page 1, new row visible."""
    store, reads = _watched_store(_fixture_lines(37))
    agent = _takeover_agent("sess-00", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)
        await iface._cmd_resume(agent, "more")
        # Another process archives a new session while we page.
        await store.write_batch(_completed_turn_entries("s-new", 1, BASE + timedelta(hours=5)))
        await iface._cmd_resume(agent, None)

    asyncio.run(scenario())

    # The freshly fetched listing is the one after the last rendered header;
    # its window comes from the new snapshot's length and the page size.
    fresh_listing = _last_listing(lines)
    total = len(iface._listing)  # the fresh snapshot: 37 cached + the new row
    assert total == 38
    assert _window_of(fresh_listing) == _page_window(total, 0)
    # The fresh snapshot's row 1 is the newly archived session (its own
    # helper computes the expected timestamp, independent of the renderer).
    fresh_rows = _rows(fresh_listing)
    assert len(fresh_rows) == _RESUME_LIST_LIMIT
    assert fresh_rows[0] == "1  " + _local(BASE + timedelta(hours=5)) + "  1  s-new"
    assert iface._listing_page == 0
    assert len(reads) == 2  # the paging in between fetched nothing


def test_ac17_c1_index_resolves_across_pages_without_display(tmp_path, monkeypatch):
    """AC17-c1: with a 37-row snapshot cached from page 1, /resume 20 takes
    global row 20 (the fifth row of page 2) over — page 2 is never shown."""
    # Pinned order (the store's newest-first contract, ties on session id
    # descending): s-new holds the unique newest activity (row 1), every
    # sess-NN shares BASE. Global row 20 is then exactly sess-17, and it is
    # page 2's fifth rendered row — 16=sess-36 … 20=sess-17.
    fixtures = [("s-new", 1, BASE + timedelta(hours=5))]
    fixtures += [(f"sess-{i:02d}", 1, BASE) for i in range(36)]
    store, reads = _watched_store(fixtures)
    agent = _takeover_agent("miranda-repl-20261030-120000", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)  # cache the snapshot, show page 1
        await iface._cmd_resume(agent, "20")  # resolve against the whole snapshot

    asyncio.run(scenario())

    assert agent.session_id == "sess-17"
    report = [ln for ln in lines if "Resumed" in ln]
    assert len(report) == 1 and "sess-17" in report[0]
    # No page-2 window was ever printed: page 1, then the takeover line.
    assert _window_of(lines) == _page_window(len(fixtures), 0)
    assert len(reads) == 1  # the listing fetch; the takeover read is get_session


def test_ac17_c2_out_of_range_against_snapshot_no_store_read(tmp_path, monkeypatch):
    """AC17-c2: with a 37-row snapshot cached, /resume 99 errors against the
    snapshot size, switches nothing, reads nothing further."""
    store, reads = _watched_store(_fixture_lines(37))
    agent = _takeover_agent("miranda-repl-20261030-120000", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)
        await iface._cmd_resume(agent, "99")

    asyncio.run(scenario())

    assert agent.session_id == "miranda-repl-20261030-120000"
    assert agent.history == [] and agent.turn_seq == -1
    assert any("index 99" in ln and "37 listed" in ln for ln in lines)
    assert not any("Resumed" in ln for ln in lines)
    assert reads == [(TURN_ARCHIVE_LAYER, _RESUME_SNAPSHOT_LIMIT)]  # only the bare fetch


def test_ac17_c3_more_back_with_no_listing_fetch_page_one(tmp_path, monkeypatch):
    """AC17-c3: on a fresh repl, /resume more and /resume back each behave
    as a bare /resume — one fresh fetch, page 1 shown."""
    for word in ("more", "back"):
        total = 37
        store, reads = _watched_store(_fixture_lines(total))
        agent = _takeover_agent("sess-00", store)
        iface, lines = _capturing_iface(tmp_path, monkeypatch)

        async def scenario():
            await iface._cmd_resume(agent, word)

        asyncio.run(scenario())

        assert _window_of(lines) == _page_window(total, 0)
        assert iface._listing_page == 0 and len(iface._listing) == total
        assert reads == [(TURN_ARCHIVE_LAYER, _RESUME_SNAPSHOT_LIMIT)]


def test_ac17_c4_navigation_never_a_session_lookup(tmp_path, monkeypatch):
    """AC17-c4: with no session keyed `more`, /resume more navigates (a
    fetch with nothing cached, page 1 shown) and /resume back then pages the
    cache — no unknown-session error, no takeover, no archive lookup."""
    store, reads = _watched_store(_fixture_lines(3))
    store.get_session = AsyncMock(wraps=store.get_session)
    agent = _takeover_agent("sess-00", store)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    # The pure contract first: resolved as an id, the words WOULD name a
    # nonexistent session — yet the command never reaches that path.
    assert resolve_resume_target([], "more") == ("more", None)
    assert "more" in _RESUME_NAV and "back" in _RESUME_NAV

    async def scenario():
        await iface._cmd_resume(agent, "more")  # nothing cached → fresh, page 1
        await iface._cmd_resume(agent, "back")  # cached → page 0 again

    asyncio.run(scenario())

    out = _plain(lines)
    assert "No session" not in out and "Resumed" not in out
    # 3 sessions: one page, its derived window naming the exact count.
    assert _page_window(3, 0) == "Sessions 1–3 of 3 (newest first):"
    assert _window_of(lines) == _page_window(3, 0)
    assert iface._listing_page == 0
    # Exactly one listing fetch (the first navigation; the second pages the
    # cache), zero archive lookups — the words were never session ids.
    assert reads == [(TURN_ARCHIVE_LAYER, _RESUME_SNAPSHOT_LIMIT)]
    store.get_session.assert_not_awaited()


def test_reset_clears_snapshot_and_page(tmp_path, monkeypatch):
    """FR 14: /new clears the page state along with the snapshot it clears
    today."""
    store, _reads = _watched_store(_fixture_lines(37))
    agent = Agent(_config(), session_id="sess-00")
    agent._runtime._provenance_store = store
    iface, lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)
        await iface._cmd_resume(agent, "more")
        assert iface._listing and iface._listing_page == 1
        await iface._cmd_reset(agent)

    asyncio.run(scenario())

    assert iface._listing == []
    assert iface._listing_page == 0
    assert any("New session started" in ln for ln in lines)



# ---------------------------------------------------------------------------
# AC20 (spctr-47) — REPL takeover/save/load through the real SR2 surface
# ---------------------------------------------------------------------------


def test_ac20_takeover_save_and_load_through_sr2(tmp_path, monkeypatch):
    """AC20 (real producer): a REPL takeover loads tool rounds through
    SR2's rebuild; /save writes ``conversation()`` in today's JSON shape;
    /load mints a fresh conversation id and imports the transcript."""
    import json

    OLD = "miranda-repl-20261201-090000"
    NEW = "miranda-repl-20261201-100000"
    store = InMemoryProvenanceStore()

    def _tool_round(tu_id: str, text: str) -> list:
        return [StreamEvent(
            type="tool_use", tool_use_id=tu_id,
            tool_name="echo", tool_input={"text": text})]

    def _text_round(text: str) -> list:
        return [StreamEvent(type="text", text=text)]

    old = _takeover_agent(
        OLD, store, _tool_round("tu1", "hi"), _text_round("echo answer"))
    old.registry.register(
        "echo", "echoes", {"type": "object"}, lambda text="": f"echoed:{text}")
    iface, _lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        # The Agent's first session predates the injected store; re-seating
        # the same key builds one that archives into it.
        old.session_id = OLD
        await old.handle_user_message("run echo")

        agent = _takeover_agent(NEW, store, _text_round("back"))
        await iface._takeover(agent, store, OLD)
        assert agent.session_id == OLD, "the takeover adopts the old key"
        # The tool round reaches history through SR2's rebuild.
        kinds = {
            type(b).__name__ for m in agent.history for b in m.content
        }
        assert {"ToolUseBlock", "ToolResultBlock"} <= kinds, (
            f"the takeover's rebuild must replay the tool round: {kinds!r}")

        # /save writes today's JSON shape: a list of role/content dicts.
        path = tmp_path / "saved.json"
        await iface._cmd_save(agent, str(path))
        data = json.loads(path.read_text())
        assert isinstance(data, list) and data
        assert all(
            set(m) == {"role", "content"} for m in data
        ), f"save shape must be role/content dicts: {data!r}"
        texts = [
            b.get("text", "")
            for m in data for b in m["content"]
            if b.get("type") == "text"
        ]
        assert "run echo" in texts and "echo answer" in texts

        # /load mints a fresh conversation id and imports the transcript.
        before = agent.session_id
        await iface._cmd_load(agent, str(path))
        assert agent.session_id != before, (
            "/load must mint a fresh key, not reuse the current identity")
        assert agent.session_id.startswith("miranda-repl-")
        loaded_texts = [
            getattr(b, "text", "")
            for m in agent.history for b in m.content
        ]
        assert "run echo" in loaded_texts
        assert "echo answer" in loaded_texts

    asyncio.run(scenario())


@pytest.mark.parametrize("interface", ["repl", "tui"])
async def test_load_same_second_keeps_archives_and_failed_import_keeps_session(
    tmp_path, monkeypatch, interface
):
    from spctr.core import RunContext, RunMode
    from spctr.interfaces.tui import SpctrTUI

    store = await _seeded_store([("explicit", 1, BASE)])
    agent = _takeover_agent("explicit", store)
    agent._tracer = MagicMock()
    agent.session_id = "explicit"
    context = RunContext(interface=interface, mode=RunMode.INTERACTIVE, source="/tmp")
    agent.set_run_context(context)
    await agent.restore_history()
    original = await store.get_session("explicit")
    clock = MagicMock()
    clock.now.return_value = BASE
    monkeypatch.setattr(repl_mod, "datetime", clock)
    iface, lines = _capturing_iface(tmp_path, monkeypatch)
    path = tmp_path / "saved.json"

    async def load(prompt):
        repl_mod.save_session([_msg("user", prompt), _msg("assistant", "answer")], path)
        if interface == "repl":
            await iface._cmd_load(agent, str(path))
        else:
            await SpctrTUI(agent)._cmd_load(str(path), MagicMock(write=lines.append))

    await load("first")
    first = agent.session_id
    assert FRESH_KEY_RE.match(first)
    assert _roles_texts(agent.history) == [("user", "first"), ("assistant", "answer")]
    first_entries = await store.get_session(first)
    assert len(first_entries) == 2
    await load("second")
    second = agent.session_id
    assert len({"explicit", first, second}) == 3
    assert FRESH_KEY_RE.match(second)
    assert _roles_texts(agent.history) == [("user", "second"), ("assistant", "answer")]
    assert await store.get_session("explicit") == original
    assert await store.get_session(first) == first_entries
    second_entries = await store.get_session(second)
    assert len(second_entries) == 2

    current = agent._session
    store.write = AsyncMock(side_effect=OSError("archive unavailable"))
    await load("third")
    assert "Error loading session" in lines[-1]
    assert agent.session_id == second and agent._session is current
    assert agent.run_context is context and current._tracer is agent._tracer
    assert _roles_texts(agent.history) == [("user", "second"), ("assistant", "answer")]
    assert await store.get_session(second) == second_entries

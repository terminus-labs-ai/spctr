"""Public turn-seq accessors on Session and Agent (obsidian-qaf0).

spctr previously read and seeded the archive turn number through the private
``SR2._engine`` from three interface call sites (Discord first-turn carry and
channel resume, REPL takeover re-seat). Those sites now go through the public
accessors added here:

  - ``Session.turn_seq`` / ``Session.seed_turn_seq(n)``
  - ``Agent.turn_seq`` / ``Agent.seed_turn_seq(n)`` (delegating to the
    facade's current Session, the same idiom as ``history``/``sr2``)

Covers the AC3 pinning requirements:
  1. A value seeded through the new surface is returned by the read
     (Session-level and Agent-level), against the REAL SR2 engine.
  2. The Agent-level and Session-level forms agree with each other: same
     read value on the facade frame, and a seed through either form is
     visible to both.
  3. The accessors reach the SR2 engine state itself — an engine-side change
     (the real ``turn_seq`` advance during a turn) is visible through the
     accessors, and a seed through the accessors lands on the engine, so the
     old private path and the new public one are one piece of state.
  4. The interface call sites use only the public surface: the accessors are
     properties/callables on the classes, and the leak-closed grep is pinned.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import sys
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from discord_resume_support import _seed_resume_doubles  # noqa: E402
from sr2.protocols.llm import StreamEvent  # noqa: E402
from spctr.agent import Agent  # noqa: E402
from spctr.config import AgentConfig, ModelConfig, SpctrConfig  # noqa: E402
from spctr.interfaces.repl import REPLInterface  # noqa: E402
from spctr.session import Session  # noqa: E402

SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "spctr"


def _config() -> SpctrConfig:
    """Minimal valid config — same shape as the other resume-test modules."""
    return SpctrConfig(
        agent=AgentConfig(name="test"),
        models={
            "default": ModelConfig(model="test-model", base_url="http://test:8000")
        },
        pipeline={
            "layers": [
                {
                    "name": "system",
                    "target": "system",
                    "resolvers": [
                        {"type": "static", "config": {"text": "You are helpful."}}
                    ],
                },
                {
                    "name": "conversation",
                    "target": "messages",
                    "resolvers": [{"type": "session"}, {"type": "input"}],
                },
            ]
        },
    )


class _StubLLM:
    """LLM boundary double: one plain-text round, so no network call happens.

    ``_stream_turn`` needs a real awaitable boundary to complete a turn;
    this ends it with a single text delta.
    """

    model = "test-model"

    async def complete(self, request: Any) -> Any:  # pragma: no cover
        raise AssertionError("complete() must not be called in these tests")

    async def stream(self, request: Any) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(type="text", text="ok")
        yield StreamEvent(type="end")


def _make_session(frame_id: str = "frame-a") -> Session:
    """A real Session (real SR2, real engine) with the LLM boundary faked."""
    return Session(
        frame_id=frame_id,
        config=_config(),
        llm=_StubLLM(),
        registry=_config_registry(),
    )


def _config_registry():
    from spctr.tools.registry import ToolRegistry

    return ToolRegistry()


# ---------------------------------------------------------------------------
# 1. Seed through the new surface, read it back (AC3, first clause)
# ---------------------------------------------------------------------------


def test_session_seed_turn_seq_is_returned_by_session_turn_seq():
    """A value seeded via ``Session.seed_turn_seq`` reads back via
    ``Session.turn_seq`` — a number no default could coincidentally hold."""
    session = _make_session()
    session.seed_turn_seq(41)
    assert session.turn_seq == 41

    # Re-seeding moves the same state; the read follows, not a cached copy.
    session.seed_turn_seq(0)
    assert session.turn_seq == 0
    session.close()


def test_agent_seed_turn_seq_is_returned_by_agent_turn_seq():
    """A value seeded via ``Agent.seed_turn_seq`` reads back via
    ``Agent.turn_seq`` on a real Agent (real Runtime + Session + SR2)."""
    agent = Agent(_config(), session_id="accessor-agent")
    agent.seed_turn_seq(7)
    assert agent.turn_seq == 7
    agent.seed_turn_seq(-1)
    assert agent.turn_seq == -1


# ---------------------------------------------------------------------------
# 2. Agent-level and Session-level forms agree (AC3, second clause)
# ---------------------------------------------------------------------------


def test_agent_and_session_forms_agree_on_read_and_seed():
    """``agent.turn_seq`` IS ``agent._session.turn_seq``; a seed through
    either form is visible through both — one shared piece of state."""
    agent = Agent(_config(), session_id="agree-frame")
    inner = agent._session  # the facade's current Session

    # Same object reached by both surfaces.
    assert agent.sr2 is inner.sr2

    # Read agrees before any seeding.
    assert agent.turn_seq == inner.turn_seq

    # Seed through the Session form; the Agent form sees it.
    inner.seed_turn_seq(13)
    assert agent.turn_seq == 13
    assert inner.turn_seq == 13

    # Seed through the Agent form; the Session form sees it.
    agent.seed_turn_seq(29)
    assert agent.turn_seq == 29
    assert inner.turn_seq == 29


def test_agent_turn_seq_follows_the_facade_session_switch():
    """After ``new_session()`` swaps the facade's Session, the Agent-level
    read reflects the NEW frame's number, not the old one's."""
    agent = Agent(_config(), session_id="old-frame")
    agent.seed_turn_seq(9)
    assert agent.turn_seq == 9

    agent.new_session("fresh-frame")
    inner = agent._session
    assert inner.frame_id == "fresh-frame"
    # A fresh frame's engine has not run: the accessor reports the fresh
    # frame's number, independent of the replaced frame's 9.
    assert agent.turn_seq == inner.turn_seq
    assert agent.turn_seq != 9

    agent.seed_turn_seq(3)
    assert agent.turn_seq == inner.turn_seq == 3


# ---------------------------------------------------------------------------
# 3. The accessors reach the real SR2 engine state
# ---------------------------------------------------------------------------


def test_accessors_reach_the_sr2_engine_state():
    """The public accessors alias the same engine the private path touched.

    Expected values are stated independently of the accessor under test:
    the engine number is changed through the engine itself, and through
    the accessor, and each side observes the other.
    """
    session = _make_session(frame_id="engine-state")
    engine = session.sr2._engine  # read-only verification through the OLD path

    # Engine -> accessor: seeding through the engine (the pre-refactor
    # private route) is visible through the new public read.
    engine.seed_turn_seq(17)
    assert session.turn_seq == 17

    # Accessor -> engine: seeding through the new public route lands on the
    # engine the pipeline numbers its next turn from.
    session.seed_turn_seq(23)
    assert engine.turn_seq == 23
    session.close()


def test_session_seed_and_read_survive_an_sr2_rebuild():
    """The accessor reads the CURRENT ``self.sr2``, not a captured engine.

    A config reload marks the SR2 stale and the next turn rebuilds it; the
    accessor must follow the rebuild rather than pin the old engine. Seeds
    before a rebuild live on the old SR2 (same as the old private path);
    after the rebuild the accessor aliases the fresh engine.
    """
    session = _make_session(frame_id="rebuild-frame")
    old_sr2 = session.sr2
    session.seed_turn_seq(5)
    assert session.turn_seq == 5

    # Mark stale and let the next turn rebuild (the rebuild happens at the
    # top of _stream_turn under the lock, before the LLM boundary is used).
    session.apply_config(_config(), rebuild_sr2=True)

    async def _one_turn() -> int:
        async for _ in session._stream_turn("hi"):
            pass
        return session.sr2._engine.turn_seq

    after_turn = asyncio.run(_one_turn())

    assert session.sr2 is not old_sr2
    # The rebuilt engine numbered its turn from the fresh frame state: turn 0.
    assert after_turn == 0
    # Fresh engine: the accessor aliases it, and seeding still round-trips.
    assert session.turn_seq == session.sr2._engine.turn_seq
    session.seed_turn_seq(11)
    assert session.turn_seq == 11
    session.close()


# ---------------------------------------------------------------------------
# 4. The call sites and the surface shape
# ---------------------------------------------------------------------------

_LEAK = re.compile(r"sr2\._engine|_engine\.turn_seq|_engine\.seed_turn_seq")

_CALL_SITES = [
    SRC_ROOT / "interfaces" / "discord" / "interface.py",
    SRC_ROOT / "interfaces" / "repl.py",
]


def test_interfaces_no_longer_reach_through_sr2_engine():
    """AC1 grep pinned over all of ``spctr/src``: the only ``_engine``
    turn-numbering access left is the accessor body in ``session.py``.

    Before this bead the pattern had three interface call sites and no
    owned chokepoint; after it, every read/seed of the archive turn number
    outside ``Session``'s own two accessors is a leak, and this test fails.
    """
    findings = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        findings.extend(
            (str(path.relative_to(SRC_ROOT)), number, line.rstrip())
            for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            )
            if _LEAK.search(line)
        )
    assert findings == [
        ("session.py", number, line.rstrip())
        for number, line in enumerate(
            (SRC_ROOT / "session.py").read_text(encoding="utf-8").splitlines(),
            start=1,
        )
        if "sr2._engine.turn_seq" in line or "sr2._engine.seed_turn_seq" in line
    ], findings


def _agent_double_with_takeover_surface(store) -> Any:
    """A stand-in facade shaped like the new public surface, for the
    takeover path's happy case.

    ``repl._cmd_resume`` takes the facade's ``session_id`` setter, history
    slice, config, provenance store and (since obsidian-qaf0) the public
    ``seed_turn_seq`` — no ``sr2._engine`` walk. This double carries the new
    surface only, so the takeover code is exercised through it. The
    repo's older ``_TakeoverAgent`` double in ``test_repl_resume.py`` predates
    the accessor and still teaches the private shape; that test module is
    outside this bead's scope.
    """

    class _TakeoverFacade:
        def __init__(self, session_id: str) -> None:
            self.config = _config()
            self.provenance_store = store
            self.history: list = []
            self.seeded: list[int] = []
            self._session_id = session_id

        @property
        def session_id(self) -> str:
            return self._session_id

        @session_id.setter
        def session_id(self, value: str) -> None:
            self._session_id = value
            self.history = []

        @property
        def turn_seq(self) -> int:
            return self.seeded[-1] if self.seeded else -1

        def seed_turn_seq(self, turn_seq: int) -> None:
            self.seeded.append(turn_seq)

    return _TakeoverFacade


def test_interfaces_call_sites_use_the_public_surface():
    """The three ex-private call sites now drive the public accessor names.

    (The takeover through the new surface is covered behaviourally in
    ``test_repl_takeover_reseats_through_the_public_accessor``.)
    """
    discord = (SRC_ROOT / "interfaces" / "discord" / "interface.py").read_text(
        encoding="utf-8"
    )
    assert "session.turn_seq = self._agent.turn_seq" in discord
    assert "session.turn_seq = restored.turn_seq" in discord
    repl = (SRC_ROOT / "interfaces" / "repl.py").read_text(encoding="utf-8")
    assert "agent.seed_turn_seq(_max_archived_turn(result.history))" in repl


def test_repl_takeover_reseats_through_the_public_accessor(tmp_path, monkeypatch):
    """The REPL takeover call site seeds the archived max through
    ``Agent.seed_turn_seq`` and never touches the private engine path."""
    import asyncio

    from sr2.models import Message, TextBlock  # noqa: F401  (parity with sibling suite)
    from test_repl_resume import BASE, _capturing_iface, _seeded_store

    P = "miranda-repl-20261030-110000"
    store = asyncio.run(_seeded_store([(P, 1, BASE)]))  # archived turn 0
    make = _agent_double_with_takeover_surface(store)
    agent = make("miranda-repl-20261030-120000")
    iface, _lines = _capturing_iface(tmp_path, monkeypatch)

    async def scenario():
        await iface._cmd_resume(agent, None)  # prime the listing cache
        await iface._cmd_resume(agent, "1")  # take over P by index

    asyncio.run(scenario())

    assert agent.session_id == P
    assert agent.turn_seq == 0  # seeded exactly once, at the archived max
    assert len(agent.history) == 2


def test_repl_takeover_code_holds_no_private_engine_walk():
    """Source-level pin next to the behaviour test: the takeover path
    (``_cmd_resume`` dispatching to ``_takeover``) contains the public call
    and no ``_engine`` reference."""
    src = inspect.getsource(REPLInterface._cmd_resume)
    src += inspect.getsource(REPLInterface._takeover)
    assert "agent.seed_turn_seq(" in src
    assert "_engine" not in src


def test_public_surface_shapes():
    """The accessor names exist on both classes with the right shapes:
    ``turn_seq`` is a read-only property; ``seed_turn_seq`` takes one int."""
    for cls in (Agent, Session):
        turn_seq = inspect.getattr_static(cls, "turn_seq")
        assert isinstance(turn_seq, property), cls
        assert turn_seq.fset is None, f"{cls.__name__}.turn_seq must be read-only"

        seed = inspect.getattr_static(cls, "seed_turn_seq")
        assert callable(seed), cls
        params = list(inspect.signature(seed).parameters)
        assert params == ["self", "turn_seq"], (cls, params)


def test_agent_created_session_exposes_the_accessor():
    """``Agent.create_session`` returns a Session whose turn numbering is
    reachable through the public surface only (the Discord resume shape)."""

    class _Holder(Agent):
        pass  # real Agent; only create_session() is exercised

    agent = _Holder(_config(), session_id="holder-frame")
    created = agent.create_session("child-frame")
    try:
        created.seed_turn_seq(4)
        assert created.turn_seq == 4
        # The child frame's number is independent of the facade frame's.
        agent.seed_turn_seq(8)
        assert created.turn_seq == 4
        assert agent.turn_seq == 8
    finally:
        created.close()


# ---------------------------------------------------------------------------
# 5. The shared Discord resume double carries the real accessor pair (spc-1162)
# ---------------------------------------------------------------------------


def test_shared_discord_resume_double_pins_the_turn_seq_pair():
    """The shared Discord resume double (``_seed_resume_doubles``) pins the
    accessor pair on BOTH doubles, not just the real classes.

    spc-1160's case row r4 — "seed_turn_seq(n) updates what turn_seq
    reads" on the created-session double and the facade agent — and the
    fresh-double initial values were previously checked only by an
    acceptance driver, so a future edit could make ``seed_turn_seq`` a
    no-op (mutant M1) or drop the initial ``obj.turn_seq = turn_seq``
    assignment (mutant M2) and leave the documented suite green. The
    equality assertions below kill both: a MagicMock child never equals an
    int, so an unset store fails the assertion.
    """
    agent = _seed_resume_doubles(MagicMock())
    restored = agent.create_session.return_value

    # AC3: the initial values are pinned before any seed call (kills M2).
    assert agent.turn_seq == 0
    assert restored.turn_seq == -1

    # AC1: facade agent — a seed updates what turn_seq reads (kills M1).
    agent.seed_turn_seq(7)
    assert agent.turn_seq == 7

    # AC2: created-session double — same contract (kills M1).
    restored.seed_turn_seq(9)
    assert restored.turn_seq == 9


# ---------------------------------------------------------------------------
# 6. The Discord interface READS the pair at its two carry sites (spctr-17)
# ---------------------------------------------------------------------------

# Behavioural replacement for the source-string grep spc-1162's G pass left
# behind: ``test_interfaces_call_sites_use_the_public_surface`` pins the
# literal text of the two carry assignments, so ``pass`` in either spot
# survives every assertion-level test in the documented suite (mutants M3
# and M4). The two tests below read the assignment *semantics*: each fails
# deterministically when its carry line is replaced by ``pass``.


async def test_resume_channel_carries_the_restored_sessions_turn_seq():
    """AC1 (kills M4): ``_resume_channel`` copies the restored session's
    ``turn_seq`` — read through the public accessor — onto the channel.

    A fresh ``ChannelSession`` starts at the dataclass default -1. The
    created-session double, seeded through its public pair to a sentinel
    no default could coincide with, is what the real
    ``DiscordInterface._resume_channel`` reads under the carry line. Under
    mutant M4 (``session.turn_seq = restored.turn_seq`` replaced by
    ``pass``) the first assertion fails: the field stays at -1. The second
    clause pins the default-side carry (PROBE2): an unseeded pair double
    reads -1, so a fresh channel ends at -1.
    """
    from spctr.interfaces.discord.config import DiscordConfig
    from spctr.interfaces.discord.interface import DiscordInterface
    from spctr.interfaces.discord.session_map import ChannelSession

    agent = _seed_resume_doubles(MagicMock())
    restored = agent.create_session.return_value
    restored.seed_turn_seq(41)  # sentinel through the double's public pair

    iface = DiscordInterface(DiscordConfig(edit_stream_interval=0))
    iface._agent = agent

    session = ChannelSession(channel_id=10, session_id="discord-10")
    await iface._resume_channel(session)
    assert session.turn_seq == 41
    assert session.restored is True

    # Default clause: the freshly seeded pair double reads -1.
    agent2 = _seed_resume_doubles(MagicMock())
    iface._agent = agent2
    default_session = ChannelSession(channel_id=20, session_id="discord-20")
    await iface._resume_channel(default_session)
    assert default_session.turn_seq == -1
    assert default_session.restored is True


async def test_run_agent_carries_the_turn_seq_onto_the_channel(monkeypatch, tmp_path):
    """AC2 (kills M3): each real turn's end-of-turn carry lands the facade
    agent's ``turn_seq`` on the channel's ``ChannelSession``.

    Two turns through ``interface._run_agent`` against the real
    Agent + SQLite provenance harness (reused ``test_resume_discord.start``:
    real facade, FakeLLM, FakeAdapter). The expected numbers are stated
    independently of the interface: a fresh archive numbers its first turn
    0 and its second 1. The ``== 0`` clause pins the first turn; the
    ``== 1`` clause is what kills M3 (the ``finally:`` carry in
    ``_process_through_agent`` replaced by ``pass``): the session number
    then never leaves whatever the resume carried, so it fails
    deterministically no matter what a fresh child frame reads.
    """
    from test_resume_discord import start

    agent, interface, _llm = await start(monkeypatch, tmp_path / "provenance.db")
    try:
        session = interface._session_map.get_or_create(10)
        await interface._run_agent("first", 10)
        assert agent.turn_seq == 0
        assert session.turn_seq == 0
        await interface._run_agent("second", 10)
        assert agent.turn_seq == 1
        assert session.turn_seq == 1  # the M3 discriminator
    finally:
        await agent.aclose()

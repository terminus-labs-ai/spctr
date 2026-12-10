"""In-session SKILL.md freshness for the REPL (spc-1151).

Bug: the skills_dirs rescan (spc-110) lives in ``Runtime.apply_config``, and
the REPL called ``apply_config`` only from ``/model``.  A long-lived repl
session therefore served skill content exactly as of bootstrap — discord and
zulip pick up a mid-session ``SKILL.md`` rewrite on the next message because
they call ``apply_config`` per message; repl never did.

Fix shape (pinned here, not merely practised): the pickup goes through the
existing seam — ``REPLInterface`` hands ``agent.apply_config`` the agent's
UNCHANGED config before a turn, which runs
``Runtime._rescan_skills_if_changed`` and nothing else.  No second discovery
path, no new rescan machinery, nothing under ``skills/``.

The AC 1 test is the real-producer end of the seam: a REAL
``REPLInterface.run()`` loop driven by scripted prompt input against a REAL
``Agent``/``Runtime`` pointed at a temp ``skills_dirs`` entry.  Only the LLM
boundary is faked (``agent.stream_message`` yields scripted agent events), and
what the scripted LLM "reports" is produced by the real auto-injected
``load_skill`` tool over the real registry.

mtimes come from the synthetic future-clock ``os.utime`` technique in
``test_skills_rescan.py`` — see that module's docstring for why a timeline
based at 2030 is what makes the signature flip deterministic rather than
clock-lucky.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

import pytest

from spctr.config import AgentConfig, ModelConfig, SpctrConfig

RUNTIME_LOGGER = "spctr.runtime"

# Synthetic mtime clock, based at 1.9e9 ≈ 2030 — strictly above the real wall
# clock, so a later event (synthetic, or the real "now" that ``os.utime``
# leaves on the edited file's PARENT directory) is always newer than an
# earlier one and a (path, mtime_ns, size) signature stays monotonic.
_BASE_MTIME = 1_900_000_000.0

_SKILL = "galaxy-map-ops"

#: When this test module was first imported (i.e. when the test session
#: started). AC 5 compares production-file mtimes against it: only writes
#: inside the session window count as "touched by this change".
_SESSION_START = time.time()
_BODY_V1 = "Pre-rewrite body: drain the array before probing."
_BODY_V2 = "Post-rewrite body: probe first, drain only when it is red."


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pipeline_dict() -> dict:
    return {
        "layers": [
            {
                "name": "system",
                "target": "system",
                "resolvers": [{"type": "static", "config": {"text": "You are helpful."}}],
            },
            {
                "name": "tools",
                "target": "tools",
                "resolvers": [],
                "tool_providers": [{"type": "spctr_tools"}],
            },
            {
                "name": "conversation",
                "target": "messages",
                "resolvers": [{"type": "session"}, {"type": "input"}],
            },
        ]
    }


def _make_config(skills_dirs: list[str]) -> SpctrConfig:
    return SpctrConfig(
        agent=AgentConfig(
            name="repl-freshness",
            tools=[],
            skills=[],
            skills_dirs=skills_dirs,
            default_skills=True,
        ),
        models={"default": ModelConfig(model="test-model", base_url="http://test:8000")},
        pipeline=_pipeline_dict(),
    )


def _seed_skill(path: Path, *, body: str, mtime: float) -> Path:
    """Write a bundled ``<dir>/<name>/SKILL.md`` with an explicit mtime.

    The frontmatter ``name`` is the directory name, so the registry key the
    assertions below pin never depends on discovery's naming fallback.
    """
    text = (
        "---\n"
        f"name: {path.parent.name}\n"
        f"description: Skill {path.parent.name}\n"
        "version: 1.0.0\n"
        "---\n"
        f"{body}\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


class _LineSink:
    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, s: str) -> int:
        self.chunks.append(s)
        return len(s)

    def flush(self) -> None:
        pass


def _repl():
    """REPLInterface rendering into an in-memory console; returns (iface, sink)."""
    from rich.console import Console

    from spctr.interfaces.repl import REPLInterface

    sink = _LineSink()
    iface = REPLInterface(console=Console(file=sink, force_terminal=False, width=100))
    return iface, sink


def _patch_prompt(monkeypatch, inputs: list[str]) -> None:
    """Feed the repl run loop scripted prompt inputs, then EOF (no pty, no sleeps)."""
    sentinel = object()
    queue = iter([*inputs, sentinel])

    class FakeSession:
        def __init__(self, it) -> None:
            self._it = it

        async def prompt_async(self):
            value = next(self._it)
            if value is sentinel:
                raise EOFError
            return value

    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: FakeSession(queue),
    )


@pytest.fixture
def clock() -> Iterator[float]:
    """Hand out each synthetic mtime exactly once — no collisions, no clock races."""
    return iter([_BASE_MTIME + i for i in range(1, 1000)])


@pytest.fixture
def agent_factory():
    """Build REAL Agents with the LLM construction stubbed (test_agent.py pattern)."""

    def _build(config: SpctrConfig):
        from spctr.agent import Agent

        with patch("spctr.live_llm.LiteLLMCallable"):
            return Agent(config=config, session_id="repl-freshness-1")

    return _build


def _serving_agent(registry: object, replies: dict[str, str]):
    """Fake the LLM boundary: report the REAL load_skill output for this turn.

    Replaces only ``agent.stream_message``. The text delta it emits is built
    by awaiting the tool callable actually registered in the real
    ``ToolRegistry`` — that is the skill content the session is serving.
    """
    from spctr.events import AgentDone, AgentTextDelta

    async def _stream(text: str):
        tool = registry._tools["load_skill"].fn
        served = await tool(skill_name=_SKILL)
        yield AgentTextDelta(text=f"{replies.get(text, 'ack')}|{served}")
        yield AgentDone(tool_calls_executed=0)

    return _stream


# ---------------------------------------------------------------------------
# AC 1 — in-session freshness through the real repl turn path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skill_edit_between_turns_serves_post_edit_content(
    tmp_path, monkeypatch, clock, agent_factory
) -> None:
    """AC 1: an SKILL.md edit lands on the next normal turn, on served content.

    Drives the real ``REPLInterface.run()`` loop — a normal (non-slash) turn,
    then EOF — against a real ``Agent``/``Runtime`` whose ``skills_dirs``
    entry is a temp dir. Between the two turns the operator rewrites
    ``SKILL.md`` (future-clock mtime). The assertion reads the text delta the
    turn rendered, which carries what the real ``load_skill`` tool returned.
    RED at base: the pre-fix repl never calls ``apply_config`` inside a turn,
    so turn two serves the pre-edit body.
    """
    skills_dir = tmp_path / "skills"
    skill_file = skills_dir / _SKILL / "SKILL.md"
    _seed_skill(skill_file, body=_BODY_V1, mtime=next(clock))

    agent = agent_factory(_make_config([str(skills_dir)]))
    # The seam the assertion rides on really is the auto-injected tool over
    # the runtime's registry, holding the same registry object.
    runtime = agent._runtime
    assert "load_skill" in agent.registry
    assert agent.registry._tools["load_skill"].fn.__self__._registry is runtime.skill_registry

    agent.stream_message = _serving_agent(agent.registry, {"question": "TURN2"})

    iface, sink = _repl()
    await iface.start(agent)

    # Turn 1 baseline: the session starts with v1 visible, so the assertion
    # below can only be satisfied by the edit being picked up.
    assert runtime.skill_registry.get_content(_SKILL) is not None
    assert _BODY_V1 in runtime.skill_registry.get_content(_SKILL)

    # The operator rewrites the skill while the session is live.
    _seed_skill(skill_file, body=_BODY_V2, mtime=next(clock))

    _patch_prompt(monkeypatch, ["question"])
    await iface.run(agent)

    out = "".join(sink.chunks)
    assert "TURN2" in out, f"the turn never reached the LLM boundary: {out!r}"
    assert _BODY_V2 in out, (
        "the post-edit SKILL.md content never reached the next turn — the "
        f"live repl session is serving stale content; rendered: {out!r}"
    )
    assert _BODY_V1 not in out
    await agent.aclose()


# ---------------------------------------------------------------------------
# AC 2 — single seam: the pickup goes through Runtime.apply_config
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pickup_goes_through_apply_config_rescan(tmp_path, clock, agent_factory) -> None:
    """AC 2: the per-turn pickup is ``Runtime._rescan_skills_if_changed``.

    Wrapping that method is the narrowest way to pin "goes through the
    existing seam": the wrapper delegates to the real implementation, so the
    observable effect (post-edit content in the registry) requires the seam
    to have run, and a second discovery path elsewhere would leave the count
    at zero while still serving content.
    """
    skills_dir = tmp_path / "skills"
    skill_file = skills_dir / _SKILL / "SKILL.md"
    _seed_skill(skill_file, body=_BODY_V1, mtime=next(clock))

    agent = agent_factory(_make_config([str(skills_dir)]))
    runtime = agent._runtime
    calls: list[int] = []
    original = runtime._rescan_skills_if_changed

    def spy(config):
        calls.append(1)
        original(config)

    with patch.object(runtime, "_rescan_skills_if_changed", spy):
        calls.clear()  # don't count construction-time use, if any
        _seed_skill(skill_file, body=_BODY_V2, mtime=next(clock))
        iface, _sink = _repl()
        await iface.start(agent)
        await iface._run_turn(agent, "hello")

    assert calls, (
        "the repl turn did not run the existing Runtime rescan seam — the fix "
        "must go through Runtime.apply_config, not add another discovery path"
    )
    content = runtime.skill_registry.get_content(_SKILL)
    assert content is not None and _BODY_V2 in content
    await agent.aclose()


# ---------------------------------------------------------------------------
# AC 3 — steady state: one signature stat pass, no rebuild, no log output
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unchanged_disk_costs_no_rebuild_and_no_log(
    tmp_path, clock, agent_factory
) -> None:
    """AC 3: with nothing changed on disk, the added wiring rebuilds nothing.

    "No log output" is pinned at the seam that owns it — ``Runtime`` emits
    nothing for a steady-state rescan, and the pre-existing
    ``test_skills_rescan.py`` AC 4 test pins that at WARNING level with the
    runtime logger.  This test pins the half that matters for the added
    wiring: the rebuild entry point is never entered and the recorded
    filesystem signature is untouched.  (Asserting "zero records anywhere in
    the process" is not possible from here: ``Session`` logs a turn-complete
    DEBUG line of its own, and markdown-it is chatty at DEBUG.)
    """
    skills_dir = tmp_path / "skills"
    _seed_skill(skills_dir / _SKILL / "SKILL.md", body=_BODY_V1, mtime=next(clock))

    from spctr.runtime import Runtime

    agent = agent_factory(_make_config([str(skills_dir)]))
    runtime = agent._runtime
    rebuilds: list[int] = []
    stat_passes: list[int] = []
    original = type(runtime)._rebuild_skills
    original_sig = Runtime._skills_fs_signature_now

    @classmethod
    def sig_spy(cls, config):
        stat_passes.append(1)
        return original_sig(config)

    def spy(self, cfg):
        rebuilds.append(1)
        original(self, cfg)

    signature_before = runtime._skills_fs_signature
    runtime_records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            runtime_records.append(record)

    handler = _Capture()
    with (
        patch.object(type(runtime), "_rebuild_skills", spy),
        patch.object(Runtime, "_skills_fs_signature_now", sig_spy),
    ):
        runtime_logger = logging.getLogger(RUNTIME_LOGGER)
        runtime_logger.addHandler(handler)
        try:
            iface, _sink = _repl()
            await iface._run_turn(agent, "hello")
        finally:
            runtime_logger.removeHandler(handler)

    assert signature_before is not None, "bootstrap should have seeded a signature"
    assert rebuilds == [], "an unchanged skills_dirs must not trigger a rebuild"
    assert runtime._skills_fs_signature == signature_before
    # Cheap, not absent: the turn did recompute the signature exactly once
    # (one stat pass), which is the whole steady-state cost of the wiring.
    assert len(stat_passes) == 1, (
        f"expected exactly one signature stat pass per turn, saw {len(stat_passes)}"
    )
    assert runtime_records == [], (
        "the per-turn call must add no Runtime logging when nothing changed: "
        f"{[(r.levelname, r.getMessage()) for r in runtime_records]!r}"
    )
    await agent.aclose()


# ---------------------------------------------------------------------------
# AC 4 — last-good preserved: the per-turn call delegates, unchanged
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_per_turn_call_delegates_to_apply_config(tmp_path, clock, agent_factory) -> None:
    """AC 4: the turn hands the UNCHANGED config to ``Agent.apply_config``.

    That is what keeps the last-good contract intact: the call is the existing
    seam, receiving the very config object the agent already runs, so every
    non-rescan branch of ``Runtime.apply_config`` no-ops and a failed rescan
    keeps the previous catalog there (pinned by test_skills_rescan.py) rather
    than here.
    """
    skills_dir = tmp_path / "skills"
    _seed_skill(skills_dir / _SKILL / "SKILL.md", body=_BODY_V1, mtime=next(clock))

    agent = agent_factory(_make_config([str(skills_dir)]))
    seen: list[object] = []
    inside_agent_config: list[object] = []
    original = agent.apply_config

    def spy(config):
        seen.append(config)
        # Captured INSIDE the call: `agent.config` after the call can be a
        # different object entirely (an implementation that adopted a copy
        # would make a post-call `is` check pass while still violating the
        # unchanged-config contract).
        inside_agent_config.append(agent.config)
        return original(config)

    iface, _sink = _repl()
    await iface.start(agent)
    with patch.object(agent, "apply_config", spy):
        await iface._run_turn(agent, "hello")

    assert len(seen) == 1, f"expected exactly one apply_config per turn, saw {len(seen)}"
    assert len(inside_agent_config) == 1
    assert seen[0] is inside_agent_config[0], (
        "the per-turn call must pass the agent's unchanged config object, not a "
        "copy or a rebuilt model"
    )
    await agent.aclose()


@pytest.mark.asyncio
async def test_failing_apply_config_does_not_block_the_turn(tmp_path, clock, agent_factory) -> None:
    """AC 4: a raising freshness call must neither crash nor block the turn.

    The Runtime seam's own contract is to swallow rescan failures; this pins
    the interface-side half — even a failure that does escape the seam leaves
    the turn streaming and rendering normally.
    """
    skills_dir = tmp_path / "skills"
    _seed_skill(skills_dir / _SKILL / "SKILL.md", body=_BODY_V1, mtime=next(clock))

    agent = agent_factory(_make_config([str(skills_dir)]))
    agent.stream_message = _one_shot("TURN RAN")

    def _boom(_config):
        raise RuntimeError("rescan exploded")

    iface, sink = _repl()
    await iface.start(agent)
    with patch.object(agent, "apply_config", _boom):
        await iface._run_turn(agent, "hello")

    out = "".join(sink.chunks)
    assert "TURN RAN" in out, f"the turn was lost to a freshness failure: {out!r}"
    await agent.aclose()


def _one_shot(reply: str):
    """Minimal scripted LLM stream: one text delta and done."""
    from spctr.events import AgentDone, AgentTextDelta

    def _stream(_text: str):
        async def _gen():
            yield AgentTextDelta(text=reply)
            yield AgentDone(tool_calls_executed=0)

        return _gen()

    return _stream


# ---------------------------------------------------------------------------
# AC 5 — other interfaces unchanged: the change lives in repl.py
# ---------------------------------------------------------------------------


def test_only_repl_production_module_is_touched() -> None:
    """AC 5: the fix is a repl-local wiring change.

    Two pins, both independent of the diff itself:

    1. For every function on the repl turn path, the code object's source
       file is the module Git ships it in — so a new module inserted into
       the path, or logic relocated out of ``repl.py``, is named here.
    2. No production ``.py`` file under the changed path was modified while
       this test session ran. The window is taken at import time (before any
       test can patch anything) rather than being assumed.
    """
    import inspect
    import subprocess
    from datetime import datetime

    import spctr.agent as agent_mod
    import spctr.interfaces.discord.interface as discord_iface
    import spctr.interfaces.repl as repl_mod
    import spctr.runtime as runtime_mod
    import spctr.skills.core as skills_core

    from spctr.agent import Agent
    from spctr.interfaces.repl import REPLInterface
    from spctr.runtime import Runtime

    _start = _SESSION_START

    on_turn_path = {
        "REPLInterface._run_turn": (REPLInterface._run_turn, repl_mod.__file__),
        "REPLInterface._stream_turn": (REPLInterface._stream_turn, repl_mod.__file__),
        "Agent.apply_config": (Agent.apply_config, agent_mod.__file__),
        "Runtime.apply_config": (Runtime.apply_config, runtime_mod.__file__),
        "Runtime._rescan_skills_if_changed": (
            Runtime._rescan_skills_if_changed,
            runtime_mod.__file__,
        ),
        "skills discovery": (skills_core.discover_skills_in_dir, skills_core.__file__),
    }
    for label, (fn, expected) in on_turn_path.items():
        assert inspect.getsourcefile(fn) == expected, (
            f"{label} no longer lives in {expected} — the fix belongs in repl.py"
        )

    # One rescan entry point on the Runtime: no second discovery path.
    assert [n for n in vars(Runtime) if n.startswith("_rescan")] == [
        "_rescan_skills_if_changed"
    ]

    repo = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    changed = subprocess.run(
        ["git", "-C", repo, "status", "--porcelain", "--untracked-files=no", "--", "."],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    dirty: list[str] = []
    for line in changed:
        # Porcelain format: two status columns, then the path.
        path = repo / line[3:].strip()
        assert not path.samefile(Path(__file__)), (
            "the window scan must cover tracked files only; this test module "
            f"is untracked and would mask the check: {path}"
        )
        if path.suffix != ".py":
            continue  # only Python can carry this change
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue  # deleted — nothing of mine to pin
        if mtime >= _start:
            dirty.append(f"{line[3:].strip()} (mtime {datetime.fromtimestamp(mtime)})")
    assert dirty == [], f"production files modified during this test session: {dirty}"

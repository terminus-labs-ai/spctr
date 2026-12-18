"""Zulip handoff display and topic-scoped ``!stop`` behavior (spc-1051)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from spctr.events import (
    AgentDone,
    AgentHandoffEnd,
    AgentHandoffStart,
    AgentTextDelta,
    AgentToolResult,
    AgentToolStart,
)
from spctr.interfaces.zulip.config import ZulipConfig
from spctr.interfaces.zulip.interface import (
    ZulipInterface,
    _HandoffState,
    _ProgressView,
    is_stop_command,
    topic_frame_id,
)


class FakeClient:
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.updated: list[tuple[int, str]] = []

    async def send_message(self, **kwargs):
        self.sent.append(kwargs)
        return len(self.sent)

    async def update_message(self, message_id, content):
        self.updated.append((message_id, content))


class FakeSession:
    def __init__(self, events=(), active_handoff=None) -> None:
        self.events = events
        self.active_handoff = active_handoff
        self.prompts: list[str] = []

    async def stream_message(self, prompt):
        self.prompts.append(prompt)
        for event in self.events:
            yield event
            await asyncio.sleep(0)


class FakeHandoff:
    agent = "role-c"

    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


def make_interface(**overrides) -> ZulipInterface:
    clock = overrides.pop("clock", None)
    config = ZulipConfig(
        zuliprc="unused",
        api_url="https://zulip.example",
        edit_stream_interval=1.0,
        **overrides,
    )
    interface = ZulipInterface(config, clock=clock)
    interface._client = FakeClient()
    interface._agent = SimpleNamespace(
        config=SimpleNamespace(agent=SimpleNamespace(name="miranda"))
    )
    interface._sync_reminders = AsyncMock()
    return interface


def message(topic="Build", content="hello", sender_id=8, message_id=1):
    return {
        "id": message_id,
        "type": "stream",
        "stream_id": 2,
        "subject": topic,
        "sender_id": sender_id,
        "content": content,
    }


async def forever() -> None:
    await asyncio.Event().wait()


async def test_handoff_lines_and_foreign_events_stay_out_of_progress():
    """AC6-r1/r2 (amended, spctr-44 AC2): lines post in order; the caller's
    events edit progress, and while the handoff runs the placeholder shows
    the aggregate running-role indicator instead — individual foreign tool
    and text lines still never render.

    The pre-spctr-44 expectation was that the placeholder kept the caller
    text untouched while foreign events passed by. Under spctr-44 the
    forwarded tool event counts toward the indicator, the caller's own
    text reverts the placeholder mid-handoff, and the final edit lands
    after the one-shot return line posts.
    """
    interface = make_interface()
    session = FakeSession([
        AgentHandoffStart(frame_id="fid", agent="role-c"),
        AgentTextDelta(text="foreign", frame_id="fid"),
        AgentToolStart(name="read", frame_id="fid"),
        AgentTextDelta(text="mine"),
        AgentHandoffEnd(
            frame_id="fid", agent="role-c", status="done", duration_s=1412.3
        ),
        AgentDone(),
    ])

    await interface._run_turn(session, 2, "Build", message(), interface._config)

    assert interface._client.sent == [
        {
            "type": "stream",
            "to": 2,
            "topic": "Build",
            "content": "⏳ Thinking...",
        },
        {
            "type": "stream",
            "to": 2,
            "topic": "Build",
            "content": "→ role-c took over (fid)",
        },
        {
            "type": "stream",
            "to": 2,
            "topic": "Build",
            "content": "← role-c: done in 23m 32s",
        },
    ]
    assert interface._client.updated == [
        (1, "⚙ role-c running · 0 · 0m 0s"),  # indicator enters on takeover
        (1, "⚙ role-c running · 1 · 0m 0s"),  # forwarded tool event ticks it
        (1, "⚙ role-c running · 1 · 0m 0s"),  # caller text renders late,
        (1, "mine..."),                        # then the caller text lands
        (1, "mine"),                           # caller's final answer
    ]


async def test_configured_handoff_templates_are_used():
    """AC6-r3: distinguishable YAML values drive both handoff posts."""
    interface = make_interface(
        handoff_start_message="START {agent}/{frame_id}",
        handoff_end_message="END {agent}/{status}/{duration}",
    )
    session = FakeSession([
        AgentHandoffStart(frame_id="frame-x", agent="role-g"),
        AgentHandoffEnd(
            frame_id="frame-x", agent="role-g", status="failed", duration_s=61
        ),
    ])

    await interface._run_turn(session, 2, "Build", message(), interface._config)

    contents = [call["content"] for call in interface._client.sent]
    assert contents[1:] == ["START role-g/frame-x", "END role-g/failed/1m 1s"]


async def test_progress_placeholder_shows_running_handoff_and_reverts():
    """AC2-r1/r2 (spctr-44): mid-handoff the placeholder shows the running
    role, the forwarded tool-event count and elapsed; after the handoff
    returns the placeholder carries the caller text and the return message
    posts as today.

    The interface's injected clock stands in for monotonic time: the
    handoff starts at 0 and the last forwarded tool event arrives at 90s,
    so the elapsed field pins at ``1m 30s`` on every later render.  The
    clock rides the constructor seam (spctr-59 F1), never a post-hoc swap.
    """
    clock = [0.0]
    interface = make_interface(clock=lambda: clock[0])

    class ClockSteppingSession(FakeSession):
        def __init__(self, events, marks) -> None:
            super().__init__(events)
            self._marks = marks  # event index -> clock value

        async def stream_message(self, prompt):
            self.prompts.append(prompt)
            for index, event in enumerate(self.events):
                if index in self._marks:
                    clock[0] = self._marks[index]
                yield event
                await asyncio.sleep(0)

    session = ClockSteppingSession([
        AgentHandoffStart(frame_id="fid", agent="role-c"),
        AgentToolStart(name="read", frame_id="fid"),
        AgentToolResult(name="read", content="ok", frame_id="fid"),
        AgentToolStart(name="write", frame_id="fid"),
        AgentTextDelta(text="foreign narration", frame_id="fid"),
        AgentHandoffEnd(
            frame_id="fid", agent="role-c", status="done", duration_s=90.0
        ),
        AgentTextDelta(text="mine"),
    ], marks={2: 30.0, 3: 90.0})

    await interface._run_turn(session, 2, "Build", message(), interface._config)

    # One-shot takeover and return lines post as today, in order.
    contents = [call["content"] for call in interface._client.sent]
    assert contents[1] == "→ role-c took over (fid)"
    assert contents[2] == "← role-c: done in 1m 30s"

    updates = [content for _id, content in interface._client.updated]
    # Indicator enters on takeover and ticks with each forwarded tool
    # event; elapsed re-renders from the injected clock each time.
    assert updates[0] == "⚙ role-c running · 0 · 0m 0s"
    assert updates[1] == "⚙ role-c running · 1 · 0m 0s"
    # The clock moved to 30s before this event; the next render reports it.
    assert updates[2] == "⚙ role-c running · 2 · 0m 30s"
    assert updates[3] == "⚙ role-c running · 3 · 1m 30s"
    # The foreign text never renders; the caller's own text drives the
    # placeholder again after the handoff, and the answer lands last.
    assert "foreign narration" not in "\n".join(updates)
    assert updates[-2] == "mine..."
    assert updates[-1] == "mine"
    # Every mid-handoff edit is the aggregate indicator: no individual
    # foreign tool line ever renders.
    mid = updates[:4]
    assert all(content.startswith("⚙ role-c running") for content in mid)


async def test_configured_handoff_indicator_template_is_used():
    """AC4-r2 (Zulip): a configured indicator template drives the placeholder."""
    interface = make_interface(
        handoff_indicator_message="RUN {agent} {tool_count} {elapsed}"
    )
    session = FakeSession([
        AgentHandoffStart(frame_id="frame-x", agent="role-g"),
        AgentToolStart(name="read", frame_id="frame-x"),
        AgentTextDelta(text="answer"),
    ])

    await interface._run_turn(session, 2, "Build", message(), interface._config)

    updates = [content for _id, content in interface._client.updated]
    assert "RUN role-g 1 0m 0s" in updates
    assert not any("running" in content for content in updates)


async def test_stop_command_cancels_handoff_without_cancelling_turn():
    """AC7-r1: active handoff wins and the containing turn keeps running."""
    interface = make_interface(stop_handoff_message="HALT {agent}")
    frame_id = topic_frame_id("miranda", "https://zulip.example", 2, "Build")
    handoff = FakeHandoff()
    interface._sessions[frame_id] = (FakeSession(active_handoff=handoff), [])
    turn = asyncio.create_task(forever())
    interface._topic_tasks[frame_id] = {turn}
    interface._topic_tails[frame_id] = turn

    text = await interface._stop_topic(2, "Build")

    assert text == "HALT role-c"
    assert handoff.cancelled
    assert not turn.cancelled()
    assert interface._client.sent[-1]["content"] == "HALT role-c"
    turn.cancel()
    await asyncio.gather(turn, return_exceptions=True)


async def test_stop_cancels_only_the_topic_turn_and_queue():
    """AC7-r2: current and queued tasks stop without touching another topic."""
    interface = make_interface(stop_turn_message="TURN HALTED")
    first = topic_frame_id("miranda", "https://zulip.example", 2, "Build")
    second = topic_frame_id("miranda", "https://zulip.example", 2, "Other")
    first_tasks = {asyncio.create_task(forever()) for _ in range(2)}
    other_tasks = {asyncio.create_task(forever()) for _ in range(2)}
    interface._topic_tasks = {first: first_tasks, second: other_tasks}
    interface._topic_tails = {
        first: next(iter(first_tasks)), second: next(iter(other_tasks))
    }

    text = await interface._stop_topic(2, "Build")
    await asyncio.sleep(0)

    assert text == "TURN HALTED"
    assert all(task.cancelled() for task in first_tasks)
    assert all(not task.done() for task in other_tasks)
    assert first not in interface._topic_tails
    assert interface._topic_tails[second] in other_tasks
    assert interface._client.sent[-1]["content"] == "TURN HALTED"
    for task in other_tasks:
        task.cancel()
    await asyncio.gather(*other_tasks, return_exceptions=True)


async def test_stop_with_nothing_running_posts_idle_reply():
    """AC7-r3: idle stop is handled without entering a model turn."""
    interface = make_interface(stop_idle_message="IDLE")

    await interface._handle_message(message(content="!stop"), reload=False)
    assert interface._client.sent[-1]["content"] == "IDLE"
    assert interface._sessions == {}


async def test_dispatch_recognizes_exact_stop_before_model_queue():
    """AC7-r3: exact command dispatches stop and never queues a model turn."""
    interface = make_interface()
    interface._stop_topic = AsyncMock(return_value="nothing running")

    interface._dispatch(message(content="  !stop\n"), {1}, interface._config)
    await asyncio.sleep(0)

    interface._stop_topic.assert_awaited_once_with(2, "Build")
    assert interface._topic_tasks == {}
    assert is_stop_command("!stop")
    assert not is_stop_command("!stop now")


async def test_disallowed_stop_is_ignored():
    """AC7-r4: the ordinary allowlist gate precedes command handling."""
    interface = make_interface(users=[8])
    interface._stop_topic = AsyncMock(return_value="nothing running")

    interface._dispatch(message(content="!stop", sender_id=9), {1}, interface._config)
    await asyncio.sleep(0)

    interface._stop_topic.assert_not_awaited()
    assert interface._client.sent == []


def test_handoff_and_stop_message_defaults_and_documentation():
    """AC6-r3: every new message has the specified default and is documented."""
    expected = {
        "handoff_start_message": "→ {agent} took over ({frame_id})",
        "handoff_end_message": "← {agent}: {status} in {duration}",
        "handoff_indicator_message": (
            "⚙ {agent} running · {tool_count} · {elapsed}"
        ),
        "stop_handoff_message": "⏹ stopped {agent}",
        "stop_turn_message": "⏹ stopped",
        "stop_idle_message": "nothing running",
    }
    config = ZulipConfig(zuliprc="unused")
    root = Path(__file__).resolve().parents[1]
    example = (root / "config.example.yaml").read_text()
    reference = (root / "docs/CONFIG-REFERENCE.md").read_text()

    for name, default in expected.items():
        assert getattr(config, name) == default
        assert f"#   {name}: \"{default}\"" in example
        assert f"| `zulip.{name}` |" not in reference
        assert f"| `{name}` |" in reference
        assert f'`"{default}"`' in reference


async def test_progress_view_keeps_handoff_state_off_the_event():
    """F2-r1 (spctr-59): ``_ProgressView`` keeps its running-indicator
    bookkeeping on a private ``_HandoffState``, never on the
    ``AgentHandoffStart`` event.  A foreign-frame tool event ticks the
    state's count and the render reads agent / tool_count / elapsed from
    that state; the received event gains no attributes.
    """
    client = FakeClient()
    event = AgentHandoffStart(frame_id="fid", agent="role-c")
    view = _ProgressView(client, 1, ZulipConfig(zuliprc="unused"), lambda: 5.0)

    view.handoff_start(event)
    view.handoff_tool_event()
    assert isinstance(view._handoff, _HandoffState)
    assert view._handoff.tool_events == 1
    await view._pending
    await asyncio.sleep(0)  # let the superseded pending edit unwind

    assert client.updated == [(1, "⚙ role-c running · 1 · 0m 0s")]
    assert not hasattr(event, "started_at")
    assert not hasattr(event, "tool_events")

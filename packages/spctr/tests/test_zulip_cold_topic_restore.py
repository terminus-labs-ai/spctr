"""spc-1137 FR 37 (AC19-1 … AC19-5) — cold-topic restoration from Zulip.

A frame with no provenance archive and a topic that already holds messages
is no longer refused: the interface builds the Session's history from the
topic's newest ``history_restore_limit`` messages, in chronological order —
a human's message as a user turn prefixed with the sender's name, another
bot's message as a user turn prefixed with that bot's name, this agent's own
messages as assistant turns — and the trigger answers from it. The
unsupported-history refusal is retired; a failed history fetch keeps the
probe-failure reply and still blocks the turn.

Rows (the case table of
``topics/harbinger/specs/harbinger-increment-2-cases.md``, AC19):

- AC19-1 ``test_ac19_1_...``: human/other-bot/human history answers with
  attributed user turns and no refusal text.
- AC19-2 ``test_ac19_2_...``: this agent's own messages are assistant turns.
- AC19-3 ``test_ac19_3_...`` and ``test_ac19_3_fetch_is_a_bounded_window``:
  only the newest ``history_restore_limit`` messages are restored,
  chronological, fetched as one bounded window carrying the cap.
- AC19-4 ``test_ac19_4_...``: an archive restores as today, with no fetch.
- AC19-5 ``test_ac19_5_...``: the fetch failure sends the probe-failure
  text and runs no turn, with every other fetch continuing to restore.

Config-surface pins for the two new keys (``history_restore_limit``,
``owner_window``) sit at the foot of this file.

Real: ``ZulipInterface``'s own route — admission, the owner gate, the
mention gate, the Session probe and cold-topic build, the turn.
Substituted only at the two system boundaries the module has always
substituted: the Zulip API (an in-process fake answering the topic fetch,
the send and the edit) and the Agent/Session (scripted stream, recording
history). The sender names the prefixes carry are the ``sender_full_name``
of the protocol message, exactly as the Zulip API delivers it.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from spctr.events import AgentDone, AgentTextDelta
from spctr.interfaces.zulip import ZulipConfig, ZulipInterface
from spctr.interfaces.zulip.client import ZulipCredentials, ZulipTransportError
from sr2 import LoadResult

# Identities: Diego (human), Miranda-bot (this process) and EDI (another bot).
DIEGO_ID = 5
DIEGO_NAME = "Diego"
MIRANDA_ID = 102
MIRANDA_NAME = "Miranda"
EDI_ID = 101
EDI_NAME = "EDI"
CHANNEL = 2
TOPIC = "restore"

# The retired refusal and the retained probe-failure reply, matched on the
# vocabulary the frozen journey tests use for each.
REFUSAL_VOCABULARY = ("history", "earlier", "saved conversation", "new topic")
PROBE_FAILURE_VOCABULARY = ("could not check", "history", "try again")


# ---------------------------------------------------------------------------
# Harness — fake Zulip API + fake agent/Session around the real interface
# ---------------------------------------------------------------------------


class _FakeSession:
    """A Session with a list history and a scripted reply stream.

    ``history`` is captured at the moment the turn's stream starts, which is
    what the trigger answers from. ``sr2.import_history`` mirrors the real
    seam (spctr-47): imported messages land on the Session's history.
    """

    def __init__(self) -> None:
        self.history: list[Any] = []
        self.turns: list[str] = []
        self.context: Any = None
        self.sr2 = SimpleNamespace(import_history=self._import_history)

    async def _import_history(self, messages: list[Any]) -> None:
        self.history.extend(messages)

    async def restore_history(self) -> LoadResult:
        return LoadResult(0, interrupted=False, failed=False)

    def set_run_context(self, context: Any) -> None:
        self.context = context

    async def stream_message(self, text: str):
        self.turns.append(text)
        yield AgentTextDelta(text=f"reply to {text}")
        yield AgentDone(tool_calls_executed=0)

    def close(self) -> None:
        pass


class _FakeStore:
    """Provenance-store fake: records which frames have a conversation head."""

    def __init__(self) -> None:
        self.heads: set[str] = set()

    async def conversation_head(self, frame_id: str) -> str | None:
        return f"head:{frame_id}" if frame_id in self.heads else None


class _FakeAgent:
    def __init__(self) -> None:
        self.config = SimpleNamespace(agent=SimpleNamespace(name=MIRANDA_NAME))
        self.sessions: list[_FakeSession] = []
        self.provenance_store = _FakeStore()

    def create_session(self, frame_id: str) -> _FakeSession:
        session = _FakeSession()
        self.sessions.append(session)
        return session

    def apply_config(self, config: Any) -> None:
        pass


class _FakeZulip:
    """The in-process fake Zulip API: topic fetch, send, edit.

    Every topic fetch is recorded, so "no fetch" and "one fetch" are both
    assertable. Sends are numbered from 1, the way the transport's reply IDs
    behave, so an edit lands on the recorded send.
    """

    def __init__(self, *, messages: list[dict], fail: bool = False) -> None:
        self._messages = messages
        self._fail = fail
        self.fetch_calls: list[dict] = []
        self.sends: list[dict] = []

    async def register(self) -> dict:
        return {"queue_id": "q", "last_event_id": 0}

    async def get_events(self, queue_id: str, last_event_id: int) -> dict:
        return {"events": []}

    async def get_topic_messages(self, channel_id: int, topic: str,
                                 **query: Any) -> dict:
        # ONE recorded fetch regardless of how the implementation names its
        # window arguments (keywords, or the response-shape-preserving
        # variant of the existing call): the rows pin what is restored, and
        # the fake applies whichever bound the read carries.
        self.fetch_calls.append({"channel_id": channel_id, "topic": topic,
                                 **query})
        if self._fail:
            raise ZulipTransportError("synthetic history fetch failure")
        messages = list(self._messages)
        bound = next((query[name] for name in
                      ("num_before", "owner_window", "history_restore_limit")
                      if isinstance(query.get(name), int)), None)
        if bound is not None:  # as the server: the newest ``bound`` ids, in fetch order
            newest = {m["id"] for m in sorted(messages, key=lambda m: m["id"])[-bound:]}
            messages = [m for m in messages if m["id"] in newest] if bound > 0 else []
        return {"messages": messages}

    async def send_message(self, **kwargs: Any) -> int:
        self.sends.append(kwargs)
        return len(self.sends)

    async def update_message(self, message_id: int, content: str) -> None:
        self.sends[message_id - 1] = {**self.sends[message_id - 1],
                                      "content": content}

    async def aclose(self) -> None:
        pass


_next_id = [2000]


def _entry(sender_id: int, sender_full_name: str, content: str) -> dict:
    _next_id[0] += 1
    return {"id": _next_id[0], "type": "stream", "stream_id": CHANNEL,
            "subject": TOPIC, "sender_id": sender_id,
            "sender_full_name": sender_full_name, "content": content}


def _diego(content: str) -> dict:
    return _entry(DIEGO_ID, DIEGO_NAME, content)


def _edi(content: str) -> dict:
    return _entry(EDI_ID, EDI_NAME, content)


def _miranda(content: str) -> dict:
    return _entry(MIRANDA_ID, MIRANDA_NAME, content)


def _trigger(content: str = "TRIGGER") -> dict:
    return _entry(DIEGO_ID, DIEGO_NAME, content)


def _turn(history: list[Any], text: str) -> list[tuple[str, str]]:
    """The turn's conversation as ``(role, text)`` pairs: the history the
    Session held when the turn started, then the trigger as the input."""
    return ([(m.role, "".join(b.text for b in m.content)) for m in history]
            + [("input", text)])


def _reply_texts(client: _FakeZulip) -> list[str]:
    return [str(s.get("content", "")) for s in client.sends]


def _blocking_texts(replies: list[str]) -> list[str]:
    """Every reply that is one of the two blocking texts: the retired
    unsupported-history refusal, or the retained probe-failure reply. An
    admitted topic sends neither — its only send is the answer."""
    blocking = []
    for reply in replies:
        text = reply.lower()
        if any(phrase in text for phrase in REFUSAL_VOCABULARY) or any(
                phrase in text for phrase in PROBE_FAILURE_VOCABULARY):
            blocking.append(reply)
    return blocking


async def _run_topic(prior: list[dict], *, fail_fetch: bool = False,
                     restored: list[Any] | None = None,
                     **config_over: Any):
    """Route one cold-topic trigger through the real interface.

    ``prior`` is what the topic's fetch answers BEFORE the trigger (the
    trigger itself is the message being routed, never part of it), so every
    entry of ``prior`` is prior content by the row's own input.
    """
    client = _FakeZulip(messages=prior, fail=fail_fetch)
    interface = ZulipInterface(ZulipConfig(
        zuliprc="/unused.zuliprc", api_url="http://zulip.test",
        users=[DIEGO_ID], edit_stream_interval=0, **config_over))
    agent = _FakeAgent()
    interface._agent = agent
    interface._client = client
    interface._credentials = ZulipCredentials(
        email="miranda-bot@test.local", api_key="k",
        site="http://zulip.test")
    interface._bot_ids = {EDI_ID, MIRANDA_ID}
    interface._bot_names = {EDI_NAME, MIRANDA_NAME}
    interface._bot_user_id = MIRANDA_ID
    interface._bot_full_name = MIRANDA_NAME
    if restored is not None:
        original = agent.create_session

        def _create(frame_id: str) -> _FakeSession:
            session = original(frame_id)
            agent.provenance_store.heads.add(frame_id)

            async def _restore() -> LoadResult:  # as Session.restore_history does
                session.history[:] = restored
                return LoadResult(len(restored), interrupted=False, failed=False)

            session.restore_history = _restore
            return session

        agent.create_session = _create  # type: ignore[method-assign]

    trigger = _trigger()
    await interface._handle_message(trigger, reload=False)
    session = agent.sessions[0] if agent.sessions else None
    return {
        "client": client,
        "session": session,
        "turns": _turn(session.history, trigger["content"]) if session else [],
        "replies": _reply_texts(client),
        "fetches": client.fetch_calls,
        "session_count": len(agent.sessions),
    }


# ---------------------------------------------------------------------------
# AC19-1 — human and other-bot history is restored as attributed user turns
# ---------------------------------------------------------------------------


async def test_ac19_1_cold_topic_restores_attributed_user_turns_and_answers():
    """AC19-1: cold topic, no archive, history Diego / Miranda-bot / Diego
    before the trigger. The Session history is a user turn per message,
    each prefixed with its sender's name (the other bot's message included,
    under that bot's name); no refusal text is sent; the trigger answers."""
    prior = [_diego("D1"), _miranda("M1"), _diego("D2")]

    out = await _run_topic(prior)

    assert out["turns"] == [
        ("user", f"{DIEGO_NAME}: D1"),
        ("assistant", "M1"),
        ("user", f"{DIEGO_NAME}: D2"),
        ("input", "TRIGGER"),
    ]
    # The trigger answers, and no blocking text of any kind is sent: the
    # unsupported-history refusal is retired.
    assert out["replies"] == ["reply to TRIGGER"], (
        f"expected exactly the answer, got {out['replies']!r}")
    assert _blocking_texts(out["replies"]) == [], (
        f"a blocking reply was sent for a restorable cold topic: "
        f"{out['replies']!r}")


# ---------------------------------------------------------------------------
# AC19-2 — this agent's own messages are assistant turns
# ---------------------------------------------------------------------------


async def test_ac19_2_own_messages_are_assistant_turns_others_attributed():
    """AC19-2: the history includes this agent's own messages. They enter as
    assistant turns, unnamed; the others as in AC19-1 — user turns prefixed
    with the sender's name (another bot's, under that bot's name)."""
    prior = [_diego("D1"), _edi("E1"), _miranda("M1"), _miranda("M2")]

    out = await _run_topic(prior)

    assert out["turns"] == [
        ("user", f"{DIEGO_NAME}: D1"),
        ("user", f"{EDI_NAME}: E1"),
        ("assistant", "M1"),
        ("assistant", "M2"),
        ("input", "TRIGGER"),
    ]
    assert out["replies"] == ["reply to TRIGGER"], (
        f"the trigger must answer with no refusal: {out['replies']!r}")
    assert _blocking_texts(out["replies"]) == []


# ---------------------------------------------------------------------------
# AC19-3 — the cap: newest `history_restore_limit`, chronological
# ---------------------------------------------------------------------------


async def test_ac19_3_only_newest_history_restore_limit_restored_in_order():
    """AC19-3: a topic longer than ``history_restore_limit``. Exactly the
    newest ``history_restore_limit`` messages are restored, oldest first;
    the older ones appear nowhere in the turn."""
    # A deliberately scrambled fetch order: the cap is the newest ids, and
    # the restored list is chronological, never the fetch order.
    entries = [_diego(f"MSG{n}") for n in range(1, 7)]
    prior = [entries[2], entries[0], entries[5], entries[3],
             entries[1], entries[4]]

    out = await _run_topic(prior, history_restore_limit=3)

    assert [text for _, text in out["turns"]] == [
        f"{DIEGO_NAME}: MSG4",
        f"{DIEGO_NAME}: MSG5",
        f"{DIEGO_NAME}: MSG6",
        "TRIGGER",
    ], f"restored history is not the newest 3 in chronological order: {out['turns']!r}"
    for dropped in ("MSG1", "MSG2", "MSG3"):
        assert all(dropped not in text for _, text in out["turns"]), (
            f"an over-cap older message was restored: {out['turns']!r}")
    assert out["replies"] == ["reply to TRIGGER"]
    assert _blocking_texts(out["replies"]) == [], (
        "an over-cap topic must restore the newest ones, not refuse")


async def test_ac19_3_fetch_is_a_bounded_window_carrying_the_cap():
    """AC19-3 at the boundary: the restore reads the topic ONCE, through the
    topic-messages seam, and the fetch is bounded by
    ``history_restore_limit`` however the client expresses the bound — a
    ``history_restore_limit`` argument or a ``num_before`` on the fetch. An
    unbounded read of the whole topic is what the cap forbids."""
    prior = [_diego(f"MSG{n}") for n in range(1, 9)]

    out = await _run_topic(prior, history_restore_limit=4)

    assert len(out["fetches"]) == 1, (
        f"the cold topic is read exactly once: {out['fetches']!r}")
    fetch = out["fetches"][0]
    bounds = {k: v for k, v in fetch.items()
              if k in ("history_restore_limit", "num_before", "limit")}
    assert bounds, (
        f"the restore fetch carries no bound: {fetch!r}")
    assert 4 in bounds.values(), (
        f"the fetch is not bounded by history_restore_limit=4: {fetch!r}")
    assert [text for _, text in out["turns"]] == [
        f"{DIEGO_NAME}: MSG5", f"{DIEGO_NAME}: MSG6", f"{DIEGO_NAME}: MSG7",
        f"{DIEGO_NAME}: MSG8", "TRIGGER"]


# ---------------------------------------------------------------------------
# AC19-4 — an archive wins: no fetch at all
# ---------------------------------------------------------------------------


async def test_ac19_4_archive_restore_used_and_no_topic_fetch():
    """AC19-4: the frame HAS an archive. It restores as today — the archived
    turns are the Session's history, the cold-topic fetch never runs, and
    the trigger answers on top of the archive."""
    from sr2.models import Message, TextBlock

    archived = [
        ("user", "ARCHIVED_QUESTION"),
        ("assistant", "ARCHIVED_ANSWER"),
    ]
    restored = [Message(role=role, content=[TextBlock(text=text)])
                for role, text in archived]

    out = await _run_topic([_diego("NEVER_RESTORED")], restored=restored)

    assert out["fetches"] == [], (
        f"an archived frame must not fetch the topic: {out['fetches']!r}")
    assert [text for _, text in out["turns"]] == [
        "ARCHIVED_QUESTION", "ARCHIVED_ANSWER", "TRIGGER"]
    assert "NEVER_RESTORED" not in " ".join(t for _, t in out["turns"])
    assert out["replies"] == ["reply to TRIGGER"]

    # spctr-47 (FR 15): a RESET topic has a conversation head (its turns are
    # rewound) but renders no messages — the cold-topic trigger is "no head",
    # not "no messages", so no platform fetch runs either.
    out = await _run_topic([_diego("NEVER_RESTORED")], restored=[])

    assert out["fetches"] == [], (
        f"a reset frame (head set, no messages) must not fetch: {out['fetches']!r}")
    assert "NEVER_RESTORED" not in " ".join(t for _, t in out["turns"])
    assert out["replies"] == ["reply to TRIGGER"]


# ---------------------------------------------------------------------------
# AC19-5 — probe failure: the probe-failure text, no turn
# ---------------------------------------------------------------------------


async def test_ac19_5_failed_probe_sends_probe_failure_and_runs_no_turn():
    """AC19-5: the topic fetch fails. ``_PROBE_FAILURE_TEXT`` is sent, the
    turn never runs (no Session work reaches the model), and nothing
    refuses: the retired text is not the block message."""
    blocked = await _run_topic([_diego("D1")], fail_fetch=True)

    assert len(blocked["replies"]) == 1, (
        f"expected exactly one blocking reply, got {blocked['replies']!r}")
    text = blocked["replies"][0].lower()
    assert any(phrase in text for phrase in PROBE_FAILURE_VOCABULARY), (
        f"probe failure did not send its own reply: {blocked['replies']!r}")
    assert "reply to" not in text, (
        f"a turn ran despite the failed probe: {blocked['replies']!r}")
    assert blocked["session"].turns == [], (
        "the blocked turn still reached the model")
    assert blocked["session"].history == [], (
        f"the blocked turn still seeded a history: {blocked['session'].history!r}")

    # The retained block is the PROBE-failure reply, never the retired
    # refusal — and it belongs to the failed fetch alone: the very next
    # topic whose fetch answers is restored and answered as AC19-1.
    answered = await _run_topic([_diego("D1")])
    assert answered["replies"] == ["reply to TRIGGER"], (
        f"a fetch that answers must restore, not block: {answered['replies']!r}")
    assert _blocking_texts(answered["replies"]) == []
    assert [text for _, text in answered["turns"]] == [
        f"{DIEGO_NAME}: D1", "TRIGGER"]


# ---------------------------------------------------------------------------
# The config surface both new keys land on (FR 37, FR 38)
# ---------------------------------------------------------------------------


def test_history_restore_limit_config_strict_int_and_default():
    """``history_restore_limit`` is a zulip-block key: a strict positive
    integer with a default, the same shape as every other Zulip count."""
    assert ZulipConfig(zuliprc="/x").history_restore_limit > 0
    assert (ZulipConfig(zuliprc="/x", history_restore_limit=7)
            .history_restore_limit == 7)
    with pytest.raises(Exception):
        ZulipConfig(zuliprc="/x", history_restore_limit=0)
    with pytest.raises(Exception):
        ZulipConfig(zuliprc="/x", history_restore_limit="3")


def test_owner_window_config_strict_int_and_default():
    """``owner_window`` is a zulip-block key: a strict positive integer with
    a default (the seed window of FR 38)."""
    assert ZulipConfig(zuliprc="/x").owner_window > 0
    assert ZulipConfig(zuliprc="/x", owner_window=9).owner_window == 9
    with pytest.raises(Exception):
        ZulipConfig(zuliprc="/x", owner_window=0)
    with pytest.raises(Exception):
        ZulipConfig(zuliprc="/x", owner_window="3")


def test_retired_refusal_phrases_stay_out_of_docs_and_docstring():
    """spctr-15: the retired unsupported-history refusal must not be
    re-documented — neither phrase may survive in the Zulip docs or the
    interface module docstring (FR 37 shipped; only the probe-failure
    reply remains)."""
    root = Path(__file__).resolve().parents[1]
    for rel in ("docs/CONFIG-REFERENCE.md",
                "src/spctr/interfaces/zulip/interface.py"):
        text = (root / rel).read_text()
        for phrase in ("unsupported-history",
                       "Until history restoration ships"):
            assert phrase not in text, (
                f"{rel} re-documents the retired refusal ({phrase!r})")

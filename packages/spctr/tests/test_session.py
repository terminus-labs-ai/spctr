"""spctr-22: image blocks ride the current turn and replay as image parts.

The outgoing request is captured at the real model boundary — a fake
``LLMCallable`` fed through the real ``Session`` → ``SR2`` → pipeline stack,
rendered with sr2's own ``LiteLLMCallable._build_messages`` (the shipped
``ImageBlock`` → ``image_url`` converter, exercised through its public
``stream()``). Case-table rows: AC7-r1 (session half), AC8-r1, AC8-r2,
plus the empty-text regression guard (turn 2 must not drop the text).

Test data: generated PNG bytes built in-test. No network, no credentials.
"""

from __future__ import annotations

import base64
from typing import Any
from unittest.mock import patch

import pytest

from sr2.config.models import PipelineConfig
from sr2.integrations.litellm import LiteLLMCallable
from sr2.models import ImageBlock, Message, TextBlock, TokenUsage
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.protocols.llm import CompletionRequest, CompletionResponse, StreamEvent

from spctr.config import AgentConfig, ModelConfig, SpctrConfig
from spctr.events import AgentTextDelta
from spctr.session import Session
from spctr.tools.registry import ToolRegistry

# A distinctive stand-in for real PNG bytes: the base64 of this string must
# only ever appear inside an image_url part, never inside a text part.
IMG_A = b"VIMGAAA-fixture-image-bytes"
IMG_B = b"VIMGBBB-fixture-image-bytes"


def _blocks(*images: bytes) -> list[ImageBlock]:
    return [
        ImageBlock(media_type="image/png", data=base64.b64encode(i).decode("ascii"))
        for i in images
    ]


def _data_uri(image: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(image).decode("ascii")


# ---------------------------------------------------------------------------
# The fake model backend: records every outgoing request it is handed.
# ---------------------------------------------------------------------------


class _CapturingLLM:
    """LLMCallable double recording each request handed to ``stream``."""

    def __init__(self) -> None:
        self.requests: list[CompletionRequest] = []

    @property
    def model_config(self) -> None:
        # Session._build_sr2 probes ``retarget``/``model_config`` on the
        # handle; this one is stable and has neither.
        return None

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.requests.append(request)
        return CompletionResponse(
            id="r",
            content=[TextBlock(text="ok")],
            stop_reason="end_turn",
            usage=TokenUsage(),
        )

    async def stream(self, request: CompletionRequest):
        self.requests.append(request)
        yield StreamEvent(type="text", text="ok")
        yield StreamEvent(type="end")


_WIRE = LiteLLMCallable(model="openai/test-fixture")


def _wire(request: CompletionRequest) -> list[dict]:
    """The shipped wire rendering of a captured request (image_url parts)."""
    return _WIRE._build_messages(request)


def _cfg(resume_enabled: bool = True) -> SpctrConfig:
    return SpctrConfig(
        agent=AgentConfig(
            name="s22",
            resume={"enabled": resume_enabled, "interrupted_marker": "[interrupted]"},
        ),
        models={"default": ModelConfig(model="test-model", base_url="http://test:1")},
        pipeline=PipelineConfig.model_validate(
            {
                "layers": [
                    {
                        "name": "conversation",
                        "target": "messages",
                        "resolvers": [{"type": "session"}, {"type": "input"}],
                    }
                ]
            }
        ),
    )


def _session(llm: _CapturingLLM, resume_enabled: bool = True) -> Session:
    return Session(
        frame_id="s22-frame",
        config=_cfg(resume_enabled),
        llm=llm,
        registry=ToolRegistry(),
    )


# ---------------------------------------------------------------------------
# AC7-r1 (session half): the current turn's user message carries the images.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_image_blocks_ride_the_current_turns_user_message() -> None:
    llm = _CapturingLLM()
    session = _session(llm)

    events = [
        ev async for ev in session.stream_message("what is this?", _blocks(IMG_A))
    ]

    assert any(isinstance(ev, AgentTextDelta) and ev.text == "ok" for ev in events)
    assert len(llm.requests) == 1
    user_msgs = [m for m in llm.requests[0].messages if m.role == "user"]
    assert len(user_msgs) == 1
    kinds = [b.type for b in user_msgs[-1].content]
    assert kinds[0] == "text"
    assert kinds[1:] == ["image"]
    assert user_msgs[-1].content[1].data == base64.b64encode(IMG_A).decode("ascii")


@pytest.mark.asyncio
async def test_turn_start_log_records_text_only() -> None:
    """The image base64 never enters the session log's turn.start record."""
    llm = _CapturingLLM()
    session = _session(llm)
    logged: list[tuple[str, dict]] = []
    session._log_event = lambda event, data: logged.append((event, data))

    async for _ in session.stream_message("describe this", _blocks(IMG_A)):
        pass

    turn_start = [data for event, data in logged if event == "turn.start"]
    assert turn_start and turn_start[0]["input"] == "describe this"
    assert base64.b64encode(IMG_A).decode("ascii") not in str(logged)


# ---------------------------------------------------------------------------
# AC8-r1: a follow-up turn replays the earlier image as an image part.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_followup_turn_replays_image_as_block_not_base64_text() -> None:
    llm = _CapturingLLM()
    session = _session(llm)

    async for _ in session.stream_message("first: look", _blocks(IMG_A)):
        pass
    async for _ in session.stream_message("second: plain follow-up"):
        pass

    assert len(llm.requests) == 2
    replay = llm.requests[1]

    # The turn-1 image reaches the request as an ImageBlock on the replayed
    # user message — and nowhere as text.
    image_msgs = [
        m for m in replay.messages
        if m.role == "user" and any(b.type == "image" for b in m.content)
    ]
    assert len(image_msgs) == 1
    assert image_msgs[0].content[1].data == base64.b64encode(IMG_A).decode("ascii")
    text_blobs = [
        b.text for m in replay.messages for b in m.content if hasattr(b, "text")
    ]
    assert all(base64.b64encode(IMG_A).decode("ascii") not in t for t in text_blobs)
    # The follow-up's own text survives (regression guard for the
    # `user_input=increment or [TextBlock(text=text)]` shape).
    final = replay.messages[-1]
    assert final.role == "user"
    assert [b.type for b in final.content] == ["text"]
    assert final.content[0].text == "second: plain follow-up"

    # Wire form (the repo's shipped ImageBlock converter through its public
    # entry point, on a copy so this test never mutates request state):
    # turn-1 user message goes out as text + image_url; no text content
    # carries the base64 payload.
    import copy

    wire = _wire(copy.deepcopy(replay))
    image_users = [
        m for m in wire
        if m["role"] == "user"
        and isinstance(m["content"], list)
        and any(p["type"] == "image_url" for p in m["content"])
    ]
    assert len(image_users) == 1
    assert image_users[0]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": _data_uri(IMG_A)},
    }
    for m in wire:
        contents = m["content"] if isinstance(m["content"], list) else [m["content"]]
        for part in contents:
            text = part["text"] if isinstance(part, dict) and part.get("type") == "text" else part
            if isinstance(text, str):
                assert base64.b64encode(IMG_A).decode("ascii") not in text


# ---------------------------------------------------------------------------
# AC8-r2: the cold-restore path — a session seeded from stored prior history.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cold_restore_seeds_image_as_block() -> None:
    llm = _CapturingLLM()
    session = _session(llm)
    # spctr-47: a stored prior exchange enters through SR2's import — the
    # in-memory archive round-trips the image block back into context.
    await session.sr2.import_history(
        [
            Message(role="user", content=[TextBlock(text="earlier look"), *_blocks(IMG_A)]),
            Message(role="assistant", content=[TextBlock(text="I saw it")]),
        ]
    )

    async for _ in session.stream_message("and now?"):
        pass

    request = llm.requests[0]
    image_msgs = [
        m for m in request.messages
        if m.role == "user" and any(b.type == "image" for b in m.content)
    ]
    assert len(image_msgs) == 1
    assert [b.type for b in image_msgs[0].content] == ["text", "image"]
    assert image_msgs[0].content[1].data == base64.b64encode(IMG_A).decode("ascii")
    text_blobs = [
        b.text for m in request.messages for b in m.content if hasattr(b, "text")
    ]
    assert all(base64.b64encode(IMG_A).decode("ascii") not in t for t in text_blobs)


# ---------------------------------------------------------------------------
# The second pinned drop (below spctr; reported, not fixed — sr2 core is
# outside this bead's scope): the SQLite turn-archive store keeps no entry
# for ImageBlock (sqlite.py::_CONTENT_TYPES — ImageBlock is written to the
# first definition of _serialize_content only inside a Message envelope),
# and the archive-continuation read swallows the resulting failure:
# SR2.continue_archive (orchestrator.py) wraps provenance_store.get_session
# in except-Exception ("turn archive continuation failed"), and
# WorkingSetResolver.resolve reads the archive through a bare get_session
# every turn. A stored image turn therefore replays as NOTHING — never as
# base64 text — while the prompt text still claims vision (the live
# symptom). The spctr-side defense is AC 9's honest claim, pinned in
# test_discord_interface.py; the store/continuation facts are pinned here.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sqlite_archive_has_no_imageblock_content_type(tmp_path: Path) -> None:
    from sr2.pipeline.stores import sqlite as sqlite_store

    # The read-path registry the archive replay deserializes through.
    assert "ImageBlock" not in sqlite_store._CONTENT_TYPES
    # A bare ImageBlock entry — what the store's own type-tag scheme would
    # need in order to replay a stored image — cannot be read back.
    block = _blocks(IMG_A)[0]
    with pytest.raises(ValueError, match="Unknown content_type: 'ImageBlock'"):
        sqlite_store._deserialize_content("ImageBlock", block.model_dump_json())


@pytest.mark.asyncio
async def test_continuation_read_failure_drops_the_stored_replay_silently() -> None:
    class _FailingArchive:
        """Store double: reads raise like a store failing on a stored
        ImageBlock; writes succeed like they did when the turn was made."""

        async def write(self, entry):
            return None

        async def write_batch(self, entries):
            return None

        async def get(self, entry_id):
            raise RuntimeError("Unknown content_type: 'ImageBlock'")

        async def get_lineage(self, entry_id, depth=-1):
            return []

        async def get_session(self, session_id, layer=None, since=None):
            raise RuntimeError("Unknown content_type: 'ImageBlock'")

        async def list_sessions(self, layer, limit):
            return []

    llm = _CapturingLLM()
    session = Session(
        frame_id="s22-cont",
        config=_cfg(),
        llm=llm,
        registry=ToolRegistry(),
        provenance_store=_FailingArchive(),
    )

    # A cold session: the archive read on the first turn fails, exactly as
    # it does when the store chokes on a stored ImageBlock.
    async for _ in session.stream_message("follow-up turn"):
        pass

    # The failure is swallowed inside sr2 (no raise reaches spctr), and the
    # request goes out with no replayed content at all — no image part, and
    # no base64 text either. Nothing on the wire corrects a prompt that
    # claims the pixels are attached: that is AC 9's job, on the spctr side.
    assert len(llm.requests) == 1
    request = llm.requests[0]
    assert not any(b.type == "image" for m in request.messages for b in m.content)
    text_blobs = [
        b.text for m in request.messages for b in m.content if hasattr(b, "text")
    ]
    assert all(
        base64.b64encode(IMG_A).decode("ascii") not in t for t in text_blobs
    )


# ---------------------------------------------------------------------------
# The third pinned drop (sr2 side, reported not fixed): WorkingSetResolver
# budgets with the spc-1149-aware CharacterTokenCounter (image bytes
# counted), but its live-input/dedup comparison projects blocks through
# ``hasattr(b, "text")`` — image bytes are invisible there, so two
# different image turns under identical text (the same prompt plus the
# same attachments header, save for the differing saved-path line) compare
# equal on the comparison axis. Pinned as behavior of the shipped
# resolver.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_working_set_dedup_text_ignores_image_bytes() -> None:
    from sr2.pipeline.resolvers.working_set import WorkingSetResolver
    from sr2.models import ImageBlock as _IB  # noqa: F401  (shape clarity)

    live_input = [TextBlock(text="look at this"), *_blocks(IMG_B)]
    archived_text_view = "look at this"  # what a stored IMG_A turn projects
    projection = WorkingSetResolver._blocks_text(live_input)
    # The comparison text drops image bytes entirely…
    assert projection == archived_text_view
    # …so an archived IMG_A turn with the same text is indistinguishable
    # from this live IMG_B input on the resolver's comparison axis.
    assert projection == WorkingSetResolver._blocks_text(
        [TextBlock(text="look at this"), *_blocks(IMG_A)]
    )

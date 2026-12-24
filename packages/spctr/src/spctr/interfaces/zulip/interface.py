"""ZulipInterface — the Interface protocol implementation for Zulip chat.

Built on the accepted spc-123/124 seams; spc-120 added area routing and
whole-config reload:

- One independent `Session` per (channel, exact topic), created through the
  public `Agent.create_session()` API and owned by this interface. The frame
  identity carries the agent name, the resolved server origin, the channel ID
  and the exact topic — a topic name alone is never an identity.
- Startup loads credentials, validates the routing mapping's shape and
  registers the event queue. It performs no history fetch and no model work:
  a topic that already holds messages when the process starts is only
  discovered lazily, on the first user message that triggers in it.
- Every inbound message re-reads the whole resolved config through a
  ``ZulipConfigView`` (one reload at the single entry point, last-good
  retained on a malformed edit), hands the same single read to
  ``Agent.apply_config``, and routes against the slice it returned. The
  ``zuliprc`` path and ``api_url`` override are pinned for the process:
  the transport, the registered queue and the Session identities are built
  from the startup values.
- Admission and areas follow Discord (spc-1012): ``channels`` lists the
  admitted channel IDs (empty = every channel the queue delivers; the
  queue registers with ``all_public_streams``), and the area is the
  ``channel_areas`` override or else the channel name derived by the
  shared Discord helper. No area is ``RunContext(area="")``; routing never
  falls back to the working directory.
- Bot identity comes from real server metadata: the registration response's
  ``realm_users`` (and ``realm_bots``) arrays carry ``user_id``/``is_bot``
  per https://zulip.com/api/register-queue; a message event never carries an
  invented bot flag.
- A triggered cold topic is probed through the topic history API
  (https://zulip.com/api/get-messages, narrow JSON-encoded) and restored
  (spc-1137, FR 37), never refused: the fetch is bounded to the topic's
  newest ``history_restore_limit`` messages, and the current trigger and
  eligible siblings from the same event batch are already in it, so their
  message IDs are excluded. What remains becomes the new Session's
  history, oldest first: a message sent from this process's own
  registration account (the response's ``user_id``) is assistant context,
  never a command (FR 9a); every other sender's message — another bot's
  included — is a user turn prefixed with the sender's name. An entry
  without a readable id or text is skipped. Fresh messages this process
  already admitted in-process never make a new topic look populated.
  Only a probe failure or malformed answer still blocks the model turn:
  one explicit reply, no model/tool work.
- Humans the ``users`` list admits (empty = any human) in admitted
  channels trigger turns; bots and the bot's own account (registration
  ``realm_users``/``user_id``) never do, and unadmitted channels are
  ignored without model work. With ``mention_only`` a topic with no active
  Session starts only on a mention of the bot (spc-1013).
- With ``topic_owner_routing`` (spc-1071) one owner bot answers per topic:
  the first event for an unrecorded topic reads that topic's newest
  ``owner_window`` messages in one bounded fetch and seeds the owner —
  a bot mention in the triggering message decides first, otherwise the
  most recent bot mention among the window decides: ``self`` for this
  bot, ``other`` for another registered bot (by name or ``|id``).
  Bot- or self-authored entries name no owner (loop guard), a human
  mention or wildcard never decides, and no bot mention anywhere records
  ``unowned``. After the seed only BOT mentions move the owner (Diego
  ruling 2026-11-16): a later message mentioning this bot re-records
  ``self``, one mentioning another registered bot (by name or ``|id``)
  re-records ``other``, and a mention of a human — a quote-reply
  ``@_**Name|id** [said]`` attribution included — or an untagged message
  changes nothing. A message in a topic recorded ``other`` is dropped
  silently before the ``!stop`` check, the Session probe, the
  ``mention_only`` gate and the indicator; a topic recorded ``self``
  plays the role an active Session plays for ``mention_only``. A failed
  seed fetch records nothing — not even a claim from the trigger message
  itself — and evaluation proceeds as today (fail-open: a transport
  error is never a lockout, and the next event retries the fetch). The
  map is in-process, survives whole-config reloads, and clears on restart.
- An admitted turn posts ``thinking_message`` in its topic before the
  model call, streams through ``Session.stream_message``, and the answer
  (or ``error_message``) replaces the placeholder by edit, chunked past
  ``max_message_length``; failed posts or edits fall back to new messages
  (spc-1014).
- While the turn runs the placeholder shows live progress (spc-1015): a
  templated line per tool start and result, then the streamed text so far
  plus ``...``, throttled by ``edit_stream_interval`` and tailed to
  ``max_message_length``. A pending progress edit is cancelled before the
  final edit, so progress never overwrites the answer.
- Topics run concurrently (zulip-migration FR3/FR4): the poller never
  waits on a turn, and each admitted message runs in its own task chained
  behind the previous message of its topic. Messages in one topic share
  one Session and run in order; a turn in one topic never waits on
  another topic. A turn's reminder origin lives in that task's
  ``turn_scope``, never in shared Runtime state.
- `stop()` closes every interface-owned Session and the transport.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import enum
import json
import logging
import os
import tempfile
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from spctr.core import RunContext, RunMode
from spctr.events import (
    AgentHandoffEnd,
    AgentHandoffStart,
    AgentTextDelta,
    AgentToolResult,
    AgentToolStart,
)
from spctr.interfaces.common import (
    chunk_message,
    render_progress_message,
    render_tool_line,
    tail_for_stream,
)
from spctr.interfaces.zulip.client import (
    ZulipClient,
    ZulipError,
    ZulipQueueExpiredError,
    load_zulip_credentials,
)
from spctr.interfaces.zulip.config import (
    ZulipConfig,
    admits_stream_message,
    bot_ids_from_registration,
    bot_names_from_registration,
    mentions_bot,
    mentions_other_bot,
    resolve_channel_area,
    validate_channel_options_shape,
)
from spctr.interfaces.zulip.config_source import ZulipConfigView
from spctr.reminders import (
    ChannelMatch,
    DeliveryLoop,
    ReminderOrigin,
)
from spctr.reminders import tool as reminders_tool
from spctr.schedules import Schedule, ScheduleEngine
from spctr.interfaces.interface_tools import register_guidance_section
from spctr.tools.schedule_tool import (
    ScheduleOrigin,
    ScheduleTurnScope,
    schedule_turn_scope,
)

if TYPE_CHECKING:
    from spctr.config_source import SpctrConfigSource

logger = logging.getLogger(__name__)

# Sent as the explicit reply when a topic's history fetch fails.
_PROBE_FAILURE_TEXT = (
    "I could not check the earlier messages in this topic, so I will not "
    "answer without its history. Please try again later."
)

#: FR 36: how many handled message ids the live-duplicate check remembers.
_HANDLED_IDS_BOUND = 1000

# Self-identity guidance section (spctr-38, FR 5): static text owned by
# this interface, registered into the interface_tools registry. The
# self_identity resolver renders ONLY this section on zulip turns.
# Deliberately names no file-transport tool: none is registered on zulip
# yet (the upload tool arrives in a later slice, FR 6), and guidance must
# never tell the agent about tools it is not offered.
_ZULIP_GUIDANCE = """\
## Zulip interface

- **Reply where the request came from.** Your reply goes to the
  stream/topic the request came from — do not reply in other streams or
  topics.
- **State file paths as paths.** There is no file-attachment transport on
  Zulip: when you produce or reference a file, state its path in the
  message so the recipient can fetch it."""

register_guidance_section("zulip", _ZULIP_GUIDANCE)


def _expand_schedule_topic(topic: str) -> str:
    """Expand strftime tokens in a schedule row's topic at fire time.

    A row may name a per-day topic such as ``digest-%Y-%m-%d``; the
    tokens expand with the posting moment's local date. Topics without
    ``%`` are returned unchanged.
    """
    if "%" not in topic:
        return topic
    try:
        return datetime.now().astimezone().strftime(topic)
    except (ValueError, TypeError):
        logger.warning("Invalid strftime topic %r; posting as-is", topic)
        return topic


def is_stop_command(content: str) -> bool:
    return content.strip() == "!stop"


def is_model_command(content: str) -> bool:
    """True when *content* is the ``!model`` command (case-insensitive).

    Matches a bare ``!model`` (a listing) or ``!model <profile>``; a word
    merely starting with the prefix (``!modeling``) is not a command.
    """
    stripped = content.strip().lower()
    return stripped == "!model" or stripped.startswith("!model ")


def parse_model_command(content: str) -> str:
    """The profile name a ``!model`` command names ("" for a bare listing)."""
    stripped = content.strip()
    return stripped[len("!model"):].strip().lower()


def _format_handoff_duration(duration_s: float) -> str:
    minutes, seconds = divmod(max(0, int(round(duration_s))), 60)
    return f"{minutes}m {seconds}s"


@dataclass
class _HandoffState:
    """Mutable per-handoff bookkeeping for one running indicator (spctr-59).

    The ``AgentHandoffStart`` event stays a pure signal; this private state
    class holds what the placeholder mutates while the handoff runs
    (spctr-44 finding F2).
    """

    agent: str
    frame_id: str
    started_at: float
    tool_events: int = 0


class _ProgressView:
    """Live progress of one turn's placeholder (spc-1015, Discord parity).

    Tool lines accumulate and the streamed text is remembered; every render
    shows the tool lines, a blank line, then the text so far plus ``...``
    (``thinking_message`` before any text), tailed to
    ``max_message_length``. Edits run as tracked background tasks so the
    stream never waits on the transport; a superseded render is skipped
    before its request is dispatched, and :meth:`cancel` waits out any
    edit already dispatched before the answer lands — a request that
    reached the server is applied even if the client stops awaiting it
    (obsidian-b54k), so an abandoned edit could clobber the answer.
    """

    def __init__(
        self,
        client: Any,
        placeholder_id: Any,
        config: ZulipConfig,
        clock: Callable[[], float],
        footer: str = "",
    ) -> None:
        self._client = client
        self._placeholder_id = placeholder_id
        self._config = config
        self._now = clock
        # spctr-86: appended to every progress render, so a reply in
        # flight visibly reads working; the final answer never carries it.
        self._footer = footer
        self._lines: list[str] = []
        self._text = ""
        self._last_text_edit: float | None = None
        self._pending: asyncio.Task | None = None
        # obsidian-b54k: placeholder edits are serialized and never
        # abandoned mid-wire. A PATCH that already reached the server is
        # applied even when the awaiting task is cancelled, so an
        # abandoned progress edit would land after (and overwrite) the
        # answer edit. _edit_lock orders every dispatch; _render_seq
        # skips superseded renders before they dispatch; _stopped stops
        # all dispatches once cancel() has drained the last one.
        self._edit_lock = asyncio.Lock()
        self._render_seq = 0
        self._stopped = False
        # spctr-44: while set, renders show the running-handoff indicator
        # instead of the caller's own tool lines and text.
        self._handoff: _HandoffState | None = None

    def handoff_start(self, event: AgentHandoffStart) -> None:
        """Switch the placeholder to the running-handoff indicator (spctr-44).

        Foreign tool events count toward the indicator but never join
        ``_lines``: when the handoff ends, the reverted render must show the
        caller's own progress alone.  The bookkeeping lives on a private
        ``_HandoffState`` (spctr-59 F2), never stamped onto the event.
        """
        self._handoff = _HandoffState(
            agent=event.agent,
            frame_id=event.frame_id,
            started_at=self._now(),
            tool_events=0,
        )
        self._render()

    def handoff_tool_event(self) -> None:
        """Count one forwarded tool event and re-render the indicator.

        A no-op outside an active handoff, so the foreign-event branch of
        the event loop cannot resurrect a dead indicator.
        """
        if self._handoff is not None:
            self._handoff.tool_events += 1
            self._render()

    def handoff_end(self) -> None:
        """Revert the placeholder to the caller-text render (spctr-44)."""
        self._handoff = None
        self._render()

    def tool_start(self, event: AgentToolStart) -> None:
        if not self._config.tool_embed_enabled:
            return
        self._lines.append(render_tool_line(
            self._config.tool_start_line, event.name, str(event.input),
            self._config.tool_line_max_chars,
        ))
        self._render()

    def tool_result(self, event: AgentToolResult) -> None:
        if not self._config.tool_embed_enabled:
            return
        template = (
            self._config.tool_result_error_line if event.is_error
            else self._config.tool_result_ok_line
        )
        self._lines.append(render_tool_line(
            template, event.name or "tool",
            str(event.content).replace("\n", "|"),
            self._config.tool_line_max_chars,
        ))
        self._render()

    def text(self, text_so_far: str) -> None:
        # Always remember the latest text so a tool render between
        # throttled edits shows it too.
        self._text = text_so_far
        interval = self._config.edit_stream_interval
        if interval <= 0:
            return
        now = self._now()
        if self._last_text_edit is None or now - self._last_text_edit >= interval:
            self._last_text_edit = now
            self._render()

    async def cancel(self) -> None:
        """Stop progress edits and wait out any edit already dispatched.

        A request that already reached the server is applied regardless of
        what the client does with its awaiting task, so the pending task
        is never cancelled mid-wire: cancel() stops future dispatches and
        waits until any in-flight edit has fully completed. The answer
        edit that follows is therefore always applied AFTER every
        progress edit for this placeholder (obsidian-b54k).
        """
        self._stopped = True
        pending, self._pending = self._pending, None
        if pending is not None and not pending.done():
            with contextlib.suppress(asyncio.CancelledError):
                await pending
        async with self._edit_lock:
            pass  # drain: any dispatched edit has completed

    def _render(self) -> None:
        if self._placeholder_id is None or self._stopped:
            return
        handoff = self._handoff
        if handoff is not None:
            content = self._config.handoff_indicator_message.format(
                agent=handoff.agent,
                tool_count=handoff.tool_events,
                elapsed=_format_handoff_duration(self._now() - handoff.started_at),
            )
        else:
            content = render_progress_message(
                self._lines,
                self._text,
                self._config.thinking_message,
                self._config.max_message_length,
            )
        if self._footer:
            # spctr-86: the footer rides every render and the tail leaves
            # room for it, so the state line is never cut off.
            budget = self._config.max_message_length - len(self._footer)
            content = tail_for_stream(content, budget) + self._footer
        self._render_seq += 1
        seq = self._render_seq
        self._pending = asyncio.ensure_future(self._edit(content, seq))

    async def _edit(self, content: str, seq: int) -> None:
        # The lock is acquired before any dispatch and held until the
        # request completed, so edits reach the server one at a time in
        # render order and a superseded render (seq stale under the
        # lock) is skipped before its request is ever sent.
        async with self._edit_lock:
            if self._stopped or seq != self._render_seq:
                return
            try:
                await self._client.update_message(self._placeholder_id, content)
            except ZulipError as exc:
                logger.error("Zulip progress edit failed: %s", exc)


def topic_frame_id(agent_name: str, origin: str, channel_id: int, topic: str) -> str:
    """Build the Session frame identity for one Zulip topic.

    The identity includes the agent, the resolved canonical server origin,
    the integer channel ID and the URL-escaped exact topic, so two topics can
    never collide on a bare name and the server is part of the identity.
    """
    escaped = urllib.parse.quote(topic, safe="")
    return f"zulip:{agent_name}:{origin}#{channel_id}#{escaped}"


def agent_agnostic_frame_id(frame_id: str, agent_names: set[str]) -> str | None:
    """The spctr-47 form of a legacy per-agent Zulip frame id, or None.

    Legacy ids are ``zulip:{agent}:{origin}#{channel}#{topic}``; the new
    form drops the agent segment. Returns ``target`` when *frame_id* is a
    legacy id naming one of *agent_names*, else None — the caller skips it.
    """
    if not frame_id.startswith("zulip:"):
        return None
    rest = frame_id[len("zulip:"):]
    head, sep, tail = rest.partition(":")
    if sep and head in agent_names and "#" in tail:
        return f"zulip:{tail}"
    return None


class TopicOwner(enum.Enum):
    """Who owns one Zulip topic under ``topic_owner_routing`` (spc-1071)."""

    SELF = "self"
    OTHER = "other"
    UNOWNED = "unowned"


def _claimed_owner(
    content: Any,
    *,
    full_name: str | None,
    user_id: int | None,
    bot_ids: set[int],
    bot_names: set[str],
) -> TopicOwner | None:
    """The owner a LATER message's content claims, or None for no change
    (spc-1071, Diego ruling 2026-11-16).

    Applied by the routing block to every message in a recorded topic: a
    mention resolving to this bot claims the topic for itself
    (``self``); a mention of ANOTHER BOT — a registered bot identity by
    name or ``|id`` — hands it over (``other``); a mention of a human —
    Zulip's quote-reply ``@_**Name|id** [said]`` attribution included —
    and an untagged message change nothing.
    """
    if not isinstance(content, str):
        return None
    if mentions_bot(content, full_name=full_name, user_id=user_id):
        return TopicOwner.SELF
    if mentions_other_bot(
        content,
        full_name=full_name,
        user_id=user_id,
        bot_ids=bot_ids,
        bot_names=bot_names,
    ):
        # Another bot's mention hands the topic over (dec: dec-713).
        return TopicOwner.OTHER
    return None


class ZulipInterface:
    """Zulip chat interface for SR2 spctr (area routing + live reload)."""

    name = "zulip"

    def __init__(
        self,
        config: ZulipConfig | None = None,
        config_source: "SpctrConfigSource | None" = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """
        Args:
            config: A fixed zulip block, frozen for the life of the process.
                Ignored when config_source is given.
            config_source: The live whole-config source (a
                ``SpctrConfigSource`` from the CLI). The adapter re-reads
                it once per inbound message through a ``ZulipConfigView``
                and hands the same single read to ``Agent.apply_config``,
                so routing and allowlist edits — and the agent's own
                models/endpoints — apply on the next message with last-good
                fallback. When omitted, *config* is frozen for the life of
                the process.
            clock: Monotonic seconds for the progress-edit throttle
                (default ``time.monotonic``); a test seam.
        """
        self._progress_clock = clock or time.monotonic
        self._view = (
            ZulipConfigView(config_source)
            if config_source is not None
            else None
        )
        self._config: ZulipConfig | None = config
        if self._view is not None:
            self._config = self._view.current
        if config is not None:
            # The startup block pins the transport, the registered queue and
            # the Session identities for the life of the process, even when
            # the rest of the slice reloads.
            self._startup_config = config
        elif self._config is not None:
            self._startup_config = self._config
        else:
            raise ValueError(
                "ZulipInterface needs a zulip config or a config source "
                "whose current config carries a zulip block."
            )
        self._agent: Any = None
        self._credentials: Any = None
        self._client: ZulipClient | None = None
        self._queue_id: str = ""
        self._last_event_id: int = -1
        # Frame ID -> (live Session, per-topic history reserved for the
        # history-restoration slice) for the topics this process owns.
        self._sessions: dict[str, tuple[Any, list[Any]]] = {}
        # Message IDs of the triggers this process ADMITTED to a Session;
        # they appear in a later topic fetch (a trigger "already appears in
        # fetched topic history") without making the new topic look
        # populated. Refused triggers never join: they stay prior content.
        self._admitted_ids: set[int] = set()
        # Bot user IDs and full names from registration realm metadata
        # (see _read_bot_ids / bot_names_from_registration); the names let
        # the ownership rule recognize a mention of another bot.
        self._bot_ids: set[int] = set()
        self._bot_names: set[str] = set()
        # The bot's own account (registration ``user_id``/``full_name``):
        # never a trigger, and the name a mention_only message must mention.
        self._bot_user_id: int | None = None
        self._bot_full_name: str | None = None
        # Frame ID -> the task of that topic's latest message. Each new
        # message's task waits for this one, so a topic runs in order while
        # distinct topics run concurrently.
        self._topic_tails: dict[str, asyncio.Task[None]] = {}
        self._topic_tasks: dict[str, set[asyncio.Task[None]]] = {}
        # (stream_id, topic) -> TopicOwner under topic_owner_routing
        # (spc-1071). In-process like the Session map above: survives
        # whole-config reloads, cleared on restart.
        self._topic_owners: dict[tuple[int, str], TopicOwner] = {}
        # One in-flight opener resolution per unrecorded topic
        # (stream_id, topic) (spc-1084): a concurrent caller — the !stop
        # fast path racing the queued first message — awaits the same
        # fetch instead of issuing its own.
        self._topic_opener_inflight: dict[
            tuple[int, str], asyncio.Task[dict[str, Any] | None]
        ] = {}
        # In-process ``!model`` selection (spctr-2): the profile name a
        # !model command last applied, re-asserted after every whole-config
        # reload so the on-disk active_model never clobbers it. None until
        # a switch happens; cleared on restart.
        self._active_model_override: str | None = None
        # Serializes delivery-loop restarts now that turns overlap.
        self._reminders_lock = asyncio.Lock()
        # Reminders (spc-139, FR6): delivery loop + the per-turn origin.
        # The origin is recorded per turn (below), never shared globally.
        self._reminders_loop: Any = None
        # spc-143: the Runtime reload stamp the live loop was started
        # under, or None while no loop runs. The per-message sync starts,
        # stops or restarts the loop when the Runtime's stamp differs.
        self._reminders_stamp: int | None = None
        self._reminders_start_task: Any = None
        # Schedules (FR47): the platform-scoped engine this interface owns
        # and the reload stamp it started under (see _sync_schedules).
        self._schedules_lock = asyncio.Lock()
        self._schedules_engine: Any = None
        self._schedules_stamp: int | None = None
        self._schedules_start_task: Any = None
        # Channel name → ID from the latest registration snapshot
        # (spc-140, FR10); empty when the snapshot is unavailable or
        # malformed, and a name then lives only in a later refresh.
        self._channel_names: dict[str, int] = {}
        # spc-1136 (FR 35): idle clock (the ``clock`` seam) of the last
        # admitted message, turn end or schedule run, and how many schedule
        # runs are in flight. (FR 36): message ids this process already
        # handled, so the live queue's copy of a caught-up message is dropped.
        self._last_activity = self._progress_clock()
        self._schedule_runs = 0
        self._handled_ids: collections.deque[int] = collections.deque(
            maxlen=_HANDLED_IDS_BOUND
        )
        self._running = False

    # ---- Interface protocol --------------------------------------------------

    async def start(self, agent: Any) -> None:
        """Validate config, load credentials, register the event queue.

        No history is fetched and no model request is made at startup:
        topic archives are restored when a user message first triggers in them.
        """
        validate_channel_options_shape(self._config)
        self._agent = agent
        self._credentials = load_zulip_credentials(self._config.zuliprc)
        self._client = ZulipClient(
            credentials=self._credentials, config=self._config
        )
        await self._register()
        await self._reconcile_crashed_turns()
        await self._wake_catch_up()
        self._wire_reminder_channel_lookup(agent)
        self._start_reminders(agent)
        self._start_schedules(agent)
        self._mark_activity()
        self._running = True
        logger.info(
            "Zulip interface started: origin=%s queue registered bot=%s",
            self._origin,
            self._credentials.email,
        )

    async def _wake_catch_up(self) -> None:
        """FR 36 (spc-1136): with a numeric ``wake_anchor``, fetch that
        message and the newer messages of the configured channels (every
        channel when none is configured) and feed them, in id order, to
        the same admission path the poller uses. A ``schedule-`` anchor
        fetches nothing: the schedule engine's own start catch-up runs.
        A failed fetch is one error log; the live queue carries on."""
        anchor = self._startup_config.wake_anchor
        if anchor is None or anchor.startswith("schedule-"):
            return
        if not anchor.isdigit():
            logger.error("Zulip wake anchor %r is neither a message id nor "
                         "schedule-<stamp>; fetching nothing", anchor)
            return
        anchor_id = int(anchor)
        limit = self._startup_config.wake_catch_up_limit
        try:
            fetched = {anchor_id: await self._client.get_message(anchor_id)}
            for stream_id in self._startup_config.channels or [None]:
                answer = await self._client.get_messages(
                    anchor=anchor_id, num_after=limit, stream_id=stream_id
                )
                for entry in answer.get("messages") or []:
                    if isinstance(entry, dict) and isinstance(entry.get("id"), int):
                        fetched.setdefault(entry["id"], entry)
        except ZulipError as exc:
            logger.error("Zulip wake-anchor catch-up for %s failed; "
                         "continuing on the live queue: %s", anchor, exc)
            return
        config = self._config
        for message_id in sorted(fetched):
            self._deliver(fetched[message_id], {message_id}, config)

    def _deliver(self, message: dict[str, Any], batch_ids: set[int],
                 config: ZulipConfig | None) -> None:
        """Dispatch a message unless this process already handled its id
        (FR 36: the live queue's copy of a caught-up message is dropped)."""
        message_id = message.get("id")
        if isinstance(message_id, int):
            if message_id in self._handled_ids:
                return
            self._handled_ids.append(message_id)
        self._dispatch(message, batch_ids, config)

    # ---- reply state (spctr-86) -----------------------------------------------

    @staticmethod
    def _hhmm_now() -> str:
        return datetime.now().strftime("%H:%M")

    def _crash_state_read(self) -> list[dict[str, Any]]:
        """The recorded in-flight turns; unreadable or malformed → empty."""
        path = self._startup_config.crash_state_path
        if path is None:
            return []
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        turns = data.get("turns") if isinstance(data, dict) else None
        return [t for t in turns if isinstance(t, dict)] if isinstance(turns, list) else []

    def _crash_state_write(self, turns: list[dict[str, Any]]) -> None:
        path = self._startup_config.crash_state_path
        if path is None:
            return
        tmp = f"{path}.tmp"
        Path(tmp).write_text(json.dumps({"turns": turns}), encoding="utf-8")
        os.replace(tmp, path)

    def _crash_record_turn(self, placeholder_id: Any, topic: str) -> None:
        """Record a placeholder now in flight (no awaits: race-free in-loop)."""
        if placeholder_id is None or self._startup_config.crash_state_path is None:
            return
        turns = self._crash_state_read()
        turns = [t for t in turns if t.get("message_id") != placeholder_id]
        turns.append({"message_id": int(placeholder_id), "pid": os.getpid(),
                      "topic": topic, "started": self._hhmm_now()})
        self._crash_state_write(turns)

    def _crash_clear_turn(self, placeholder_id: Any) -> None:
        """The turn ended; its placeholder no longer needs a died marker."""
        if placeholder_id is None or self._startup_config.crash_state_path is None:
            return
        turns = self._crash_state_read()
        remaining = [t for t in turns if t.get("message_id") != placeholder_id]
        if len(remaining) != len(turns):
            self._crash_state_write(remaining)

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True  # exists, owned by someone else
        return True

    async def _reconcile_crashed_turns(self) -> None:
        """spctr-86: mark placeholders a dead process left mid-turn.

        Entries whose recording pid is still alive belong to a running
        process and are left alone; everything else is edited to
        ``died_message`` and dropped from the file, whatever the edit's
        outcome (a deleted message must not wedge the file forever).
        """
        if self._startup_config.crash_state_path is None:
            return
        turns = self._crash_state_read()
        kept: list[dict[str, Any]] = []
        for entry in turns:
            pid = entry.get("pid")
            if isinstance(pid, int) and self._pid_alive(pid):
                kept.append(entry)
                continue
            text = self._startup_config.died_message.format(
                time=entry.get("started", "unknown"))
            try:
                await self._client.update_message(int(entry["message_id"]), text)
            except ZulipError as exc:
                logger.error("Zulip died-turn mark for message %s failed: %s",
                             entry.get("message_id"), exc)
        if kept != turns:
            self._crash_state_write(kept)

    # ---- idle TTL (spc-1136, FR 35) -------------------------------------------

    def _mark_activity(self) -> None:
        self._last_activity = self._progress_clock()

    def _idle_expired(self) -> bool:
        """True once ``idle_ttl`` seconds passed since the last activity
        with no turn running and no schedule run in flight (FR 35)."""
        ttl = self._startup_config.idle_ttl
        if not ttl or self._schedule_runs:
            return False
        if any(not task.done() for tasks in self._topic_tasks.values()
               for task in tasks):
            return False
        return self._progress_clock() - self._last_activity >= ttl

    def _schedule_runs_changed(self, runs: int) -> None:
        """Engine observer: a schedule run starting or ending is activity."""
        self._schedule_runs = runs
        self._mark_activity()

    async def _register(self) -> None:
        """Register an event queue and take its snapshot (start and expiry)."""
        registration = await self._client.register()
        self._queue_id: str = str(registration["queue_id"])
        self._last_event_id: int = int(registration["last_event_id"])
        self._bot_ids = self._read_bot_ids(registration)
        self._bot_names = bot_names_from_registration(registration)
        own_id = registration.get("user_id")
        self._bot_user_id = own_id if isinstance(own_id, int) else None
        full_name = registration.get("full_name")
        self._bot_full_name = full_name if isinstance(full_name, str) else None
        self._channel_names = self._read_channel_names(registration)

    def _read_bot_ids(self, registration: dict[str, Any]) -> set[int]:
        """Bot user IDs from registration realm metadata.

        The shared reader (spc-992): both Zulip interface modes derive bot
        identity from the same register-queue metadata, never from a flag a
        message event carries.
        """
        return bot_ids_from_registration(registration)

    async def stop(self) -> None:
        """Cancel in-flight turns, close every interface-owned Session, then
        the transport."""
        self._running = False
        tails = [task for tasks in self._topic_tasks.values() for task in tasks]
        self._topic_tails.clear()
        self._topic_tasks.clear()
        for task in tails:
            task.cancel()
        await asyncio.gather(*tails, return_exceptions=True)
        await self._stop_reminders()
        await self._stop_schedules()
        for session, _seen in self._sessions.values():
            session.close()
        self._sessions.clear()
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # ---- reminders (spc-139, FR6/FR22) --------------------------------------

    def _read_channel_names(self, registration: dict[str, Any]) -> dict[str, int]:
        """Name → channel ID from the registration snapshot (spc-140, FR10).

        Per the register-queue contract the snapshot is complete and
        authoritative at startup: ``streams`` carries every public channel.
        A missing or malformed array is tolerated — named-channel
        resolution then finds no match and the tool errors, which stores
        nothing.
        """
        names: dict[str, int] = {}
        for entry in registration.get("streams") or []:
            if isinstance(entry, dict):
                name = entry.get("name")
                channel_id = entry.get("stream_id")
                if isinstance(name, str) and isinstance(channel_id, int):
                    names[name.lower()] = channel_id
        return names

    def _wire_reminder_channel_lookup(self, agent: Any) -> None:
        """Hand this interface's named-channel resolver to the Runtime.

        The Runtime builds the tool before any interface exists (FR6); the
        platform lookup is interface knowledge, so the owning Zulip
        interface registers its resolver here once at start (spc-140,
        FR10/FR11) through the Runtime's public seam
        (``set_reminders_channel_resolver``). The seam is the only
        hand-off: the Runtime passes the resolver into every ReminderTool
        it constructs — the startup seat and each live-reload re-seat
        (spc-143) alike — and rebuilds the tool already seated through
        that same construction site (spc-166).

        The interface never reads or writes ReminderTool state (spc-159):
        the constructor is a resolver's only way into a tool.
        """
        registrar = getattr(agent, "set_reminders_channel_resolver", None)
        if registrar is not None:
            registrar(self._resolve_channel)

    async def _resolve_channel(self, platform: str, name: str) -> list[Any]:
        """FR10: exact case-insensitive Zulip channel match by name.

        ``can_send`` (the server's per-channel post permission) filters
        channels the bot cannot post to. A failed lookup answers "no
        match": the tool reports not found and stores nothing.

        ``spctr_platform`` marks this callable as the Zulip platform's
        resolver for the Runtime seam (spc-159): the seam only accepts a
        resolver that names the platform it resolves on (FR11).
        """
        if platform != "zulip" or self._client is None:
            return []
        try:
            response = await self._client.get_streams()
        except ZulipError as exc:
            logger.error("Zulip channel lookup failed: %s", exc)
            return []
        matches = []
        for entry in response.get("streams") or []:
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("name"), str)
                and isinstance(entry.get("stream_id"), int)
                and entry["name"].lower() == name.lower()
                and entry.get("can_send", True)
            ):
                matches.append(
                    ChannelMatch(
                        channel_id=entry["stream_id"],
                        channel_name=entry["name"],
                    )
                )
        return matches

    # The seam's platform marker (spc-159): set on the underlying
    # function, so every bound ``interface._resolve_channel`` carries it.
    _resolve_channel.spctr_platform = "zulip"

    def _channel_display_name(self, channel_id: int) -> str:
        """Human name for an ID (origin plumbing, FR12); ID if unknown."""
        for name, cid in self._channel_names.items():
            if cid == channel_id:
                return name
        return str(channel_id)

    def _start_reminders(self, agent: Any) -> None:
        """Start the delivery loop when ``agent.reminders.enabled`` is on.

        The loop claims due rows from the Runtime's store and sends them
        through the interface's own transport (the Zulip client). Disabled
        config registers no tool (Runtime) and starts no loop (here) —
        AC3. The reload stamp recorded here is what ``_sync_reminders``
        compares against on later messages (spc-143).
        """
        reminders = getattr(agent, "reminders", None)
        if reminders is None:
            return

        async def send(channel_id: str, topic: str, content: str) -> None:
            await self._send_reminder_reply(int(channel_id), topic, content)

        loop = DeliveryLoop(
            reminders.store,
            send=send,
            poll_seconds=reminders.poll_seconds,
            tz=reminders.tz,
            agent_name=reminders.agent_name,
            # spc-176: this loop serves only Zulip — one agent's Discord
            # loop shares the store and must not touch these rows.
            platform="zulip",
        )
        self._reminders_loop = loop
        self._reminders_stamp = getattr(agent, "reminders_stamped", 0)
        self._reminders_start_task = asyncio.ensure_future(loop.start())

    def _runtime_of(self, agent: Any) -> Any:
        return getattr(agent, "_runtime", None)

    async def _stop_reminders(self) -> None:
        """End the delivery loop; pending rows are left intact (FR22)."""
        loop = self._reminders_loop
        self._reminders_loop = None
        self._reminders_stamp = None
        if loop is None:
            return
        try:
            await loop.stop()
        except asyncio.CancelledError:
            pass

    async def _sync_reminders(self) -> None:
        """Re-seat the delivery loop after a live config reload (spc-143).

        Runs once per turn, after the per-batch ``apply_config``. Turns in
        different topics overlap, so restarts serialize on their own lock.
        Steady state costs one int compare: no reload since the loop started (or
        no loop and none since) leaves everything untouched (R3). Once the
        Runtime's stamp moves, re-assert from the current handle — stop
        any running loop and start again only if the handle exists, which
        covers all three edges with one path: enable starts (R1), disable
        stops (pending rows intact, R2), settings change restarts on the
        fresh settings (R4).
        """
        async with self._reminders_lock:
            runtime = self._runtime_of(self._agent)
            stamp = getattr(runtime, "reminders_stamped", None) if runtime else None
            if self._reminders_stamp is not None:
                if stamp == self._reminders_stamp:
                    return
                await self._stop_reminders()
            handle = getattr(self._agent, "reminders", None)
            if self._reminders_loop is None and handle is not None:
                self._start_reminders(self._agent)

    # ---- schedules (FR47) ---------------------------------------------------

    def _start_schedules(self, agent: Any) -> None:
        """Start this interface's Zulip-scoped schedule engine (FR47).

        Disabled is None: no engine, nothing scanned (FR46). The engine
        claims only ``platform: zulip`` files of the shared directory and
        posts through this interface's Zulip client to the row's stream
        and topic; the tool gets the engine (``run_now``), the stream
        resolver and the stream-name lookup through its seams.
        """
        schedules = getattr(agent, "schedules", None)
        if schedules is None:
            logger.info(
                "schedules engine not started: agent has no schedules handle "
                "(config loaded without agent.schedules?)"
            )
            return
        if not asyncio.iscoroutinefunction(
            getattr(schedules.store, "recover_claimed_async", None)
        ):
            logger.warning(
                "schedules engine not started: store.recover_claimed_async is "
                "missing or not a coroutine function"
            )
            return

        async def send(row: Schedule, content: str) -> None:
            # Raised, not swallowed: the engine logs a failed post. A row
            # without ``topic`` falls back to schedules.zulip_topic.
            await self._client.send_message(
                type="stream",
                to=int(row.dest_channel_id),
                topic=_expand_schedule_topic(row.topic) or self._schedules_topic(),
                content=content,
            )

        engine = ScheduleEngine(
            schedules.store,
            send=send,
            poll_seconds=schedules.poll_seconds,
            tz=schedules.tz,
            agent_name=schedules.agent_name,
            command_timeout=schedules.command_timeout,
            agent_timeout=schedules.agent_timeout,
            platform="zulip",
            on_runs_changed=self._schedule_runs_changed,
            invalid_notice_channel_id=schedules.invalid_notice_channel_id,
            texts=schedules.texts,
        )
        tool = getattr(schedules, "tool", None)
        if tool is not None:
            tool._engine = engine
            tool.set_channel_resolver(self._resolve_channel)
            tool.set_channel_namer(self._schedule_channel_name)
        self._schedules_engine = engine
        self._schedules_stamp = getattr(agent, "schedules_stamped", 0)
        self._schedules_start_task = asyncio.ensure_future(engine.start())

    async def _stop_schedules(self) -> None:
        """End the engine; unrun files are left intact (FR35)."""
        engine = self._schedules_engine
        self._schedules_engine = None
        self._schedules_stamp = None
        if engine is None:
            return
        try:
            await engine.stop()
        except asyncio.CancelledError:
            pass

    async def _sync_schedules(self) -> None:
        """Re-seat the engine after a live config reload (FR23).

        Same edges as ``_sync_reminders``; overlapping turns serialize the
        restart on their own lock.
        """
        async with self._schedules_lock:
            runtime = self._runtime_of(self._agent)
            stamp = getattr(runtime, "schedules_stamped", None) if runtime else None
            if self._schedules_stamp is not None:
                if stamp == self._schedules_stamp:
                    return
                await self._stop_schedules()
            handle = getattr(self._agent, "schedules", None)
            if self._schedules_engine is None and handle is not None:
                self._start_schedules(self._agent)

    def _schedules_topic(self) -> str:
        """``schedules.zulip_topic`` from the agent config in force."""
        return self._agent.config.agent.schedules.zulip_topic

    def _schedule_channel_name(self, platform: str, channel_id: str) -> str:
        """Stream name for a stored Zulip stream ID ("" when unknown)."""
        if platform != "zulip" or not str(channel_id).isdigit():
            return ""
        name = self._channel_display_name(int(channel_id))
        return "" if name == str(channel_id) else name

    def _schedules_origin_for(
        self, channel_id: int, message: dict[str, Any]
    ) -> ScheduleOrigin:
        """The schedule origin of THIS turn (same capture as reminders)."""
        sender_id = message.get("sender_id")
        return ScheduleOrigin(
            agent=self._agent.config.agent.name,
            platform="zulip",
            requester_id=str(sender_id) if sender_id is not None else "",
            requester_mention=f"@{sender_id}" if sender_id is not None else "",
            channel_id=str(channel_id),
            channel_name=self._channel_display_name(channel_id),
            default_topic=self._schedules_topic(),
        )

    async def run(self, agent: Any) -> None:
        """Poll the Zulip event queue until stopped, never waiting on a turn.

        Returns once polling stops and the turns already running finish.
        """
        while self._running:
            if self._idle_expired():
                # FR 35: exit 0 through the same return stop() leaves on.
                logger.info("Zulip interface idle for %ss; exiting (--idle-ttl)",
                            self._startup_config.idle_ttl)
                break
            try:
                response = await self._client.get_events(
                    self._queue_id, self._last_event_id
                )
            except ZulipQueueExpiredError:
                # The server collected the queue; the old ID never recovers.
                # Messages sent while it was gone are not redelivered.
                logger.warning("Zulip event queue expired; registering a new one")
                try:
                    await self._register()
                except ZulipError as exc:
                    logger.error("Zulip queue re-registration failed: %s", exc)
                    await asyncio.sleep(2.0)
                continue
            except ZulipError as exc:
                # Transport failure: log and back off; never model work.
                logger.error("Zulip event poll failed: %s", exc)
                await asyncio.sleep(2.0)
                continue
            events = response.get("events")
            if not isinstance(events, list):
                logger.error("Zulip event poll returned no events array")
                await asyncio.sleep(2.0)
                continue
            # One whole-config reload per inbound batch — the single entry
            # point for inbound traffic (docs/INTERFACE-DEV-GUIDE.md § Live
            # config reload): every message in this batch is admitted and
            # routed against this one read, and each topic's Session runs
            # its turn under this read's mapped area — existing Sessions
            # included (spec ruling 2026-10-16).
            config = self._reload_config()
            # Snapshot eligible triggers before processing the batch: the history
            # probe can already see later siblings from this same response.
            batch_ids = {
                message["id"]
                for event in events
                if isinstance(event, dict) and event.get("type") == "message"
                and isinstance(message := event.get("message"), dict)
                and self._is_allowed_message(message, config)
            }
            for event in events:
                if not isinstance(event, dict):
                    continue
                event_id = event.get("id")
                if isinstance(event_id, int):
                    self._last_event_id = max(self._last_event_id, event_id)
                if event.get("type") != "message":
                    # Topic rename/move/resolve etc. never start work.
                    continue
                message = event.get("message")
                if isinstance(message, dict):
                    self._deliver(message, batch_ids, config)
        # The loop ended: let turns already running finish (stop() cancels
        # whatever is still running when it is called).
        await asyncio.gather(
            *self._topic_tails.values(), return_exceptions=True
        )

    # ---- message handling ----------------------------------------------------

    def _dispatch(
        self,
        message: dict[str, Any],
        batch_ids: set[int],
        config: ZulipConfig,
    ) -> None:
        """Start one admitted message's task behind its topic's previous one.

        Returns at once, so the poller keeps polling while turns run.
        """
        if not self._is_allowed_message(message, config):
            return
        channel_id = message["stream_id"]
        topic = str(message.get("subject", ""))
        if is_stop_command(str(message.get("content", ""))):
            if config.topic_owner_routing:
                # The stop stays a fast path, but ownership gates it
                # first (spc-1071): a non-owner's !stop is dropped.
                asyncio.create_task(
                    self._owned_stop(
                        channel_id, topic, message.get("content")
                    )
                )
            else:
                asyncio.create_task(self._stop_topic(channel_id, topic))
            return
        frame_id = topic_frame_id(
            self._agent.config.agent.name,
            self._origin,
            channel_id,
            topic,
        )
        previous = self._topic_tails.get(frame_id)
        task = asyncio.create_task(
            self._handle_in_topic(previous, message, batch_ids, config)
        )
        self._topic_tails[frame_id] = task
        self._topic_tasks.setdefault(frame_id, set()).add(task)

        def _forget(done: asyncio.Task[None]) -> None:
            tasks = self._topic_tasks.get(frame_id)
            if tasks is not None:
                tasks.discard(done)
                if not tasks:
                    del self._topic_tasks[frame_id]
            if self._topic_tails.get(frame_id) is done:
                del self._topic_tails[frame_id]

        task.add_done_callback(_forget)

    async def _stop_topic(self, channel_id: int, topic: str) -> str:
        """Stop only the active handoff, or else this topic's turn queue."""
        frame_id = topic_frame_id(
            self._agent.config.agent.name, self._origin, channel_id, topic
        )
        entry = self._sessions.get(frame_id)
        handoff = entry[0].active_handoff if entry is not None else None
        if handoff is not None:
            handoff.cancel()
            text = self._config.stop_handoff_message.format(agent=handoff.agent)
        else:
            tasks = tuple(self._topic_tasks.get(frame_id, ()))
            running = any(not task.done() for task in tasks)
            if running:
                # Stop this topic's turn and queued turns only. (dec: dec-358)
                self._topic_tails.pop(frame_id, None)
                for task in tasks:
                    task.cancel()
                text = self._config.stop_turn_message
            else:
                text = self._config.stop_idle_message
        await self._send_reply(channel_id, topic, text)
        return text

    async def _handle_model_command(
        self, channel_id: int, topic: str, content: str
    ) -> None:
        """The ``!model`` command (spctr-2): switch the active model profile.

        The REPL ``/model`` pattern applied at agent level: the named
        profile is looked up in ``config.models`` and applied through
        ``Agent.apply_config`` with ``active_model`` retargeted — the
        Runtime re-seats the LLM for the next turn of every Session this
        agent runs. The selection is also kept as an in-process override
        (``_active_model_override``) and re-applied after every
        whole-config reload, so the next batch's ``apply_config`` of the
        on-disk config (which carries the file's own ``active_model``)
        never clobbers the switch. On restart the CLI reads the saved
        selection when SR2_ACTIVE_MODEL_FILE is configured.
        """
        name = parse_model_command(content)
        texts = self._config
        models = getattr(self._agent.config, "models", None) or {}
        if not models:
            await self._send_reply(channel_id, topic, texts.model_none_message)
            return
        names = ", ".join(models)  # declaration order, as configured
        if not name:
            await self._send_reply(
                channel_id, topic, texts.model_list_message.format(names=names)
            )
            return
        if name not in models:
            await self._send_reply(
                channel_id, topic,
                texts.model_unknown_message.format(name=name, names=names),
            )
            return
        pointer = os.environ.get("SR2_ACTIVE_MODEL_FILE")
        if pointer:
            path = Path(pointer)
            try:
                # Publish a complete selection or leave the old one intact.
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False
                ) as pending:
                    pending.write(f"{name}\n")
                    pending.close()
                    os.replace(pending.name, path)
            except OSError:
                logger.warning("Could not save Zulip model selection", exc_info=True)
                await self._send_reply(channel_id, topic, texts.model_save_failed_message)
                return
        current = self._agent.config
        self._agent.apply_config(
            current.model_copy(update={"active_model": name})
        )
        self._active_model_override = name
        reply = texts.model_switched_message.format(name=name)
        if not pointer:
            reply += "\n" + texts.model_temporary_message
        await self._send_reply(channel_id, topic, reply)

    async def _owned_stop(
        self, channel_id: int, topic: str, content: Any
    ) -> str | None:
        """A ``!stop`` under ``topic_owner_routing`` (spc-1071).

        The ownership drop runs first — the fast path cannot answer a
        ``!stop`` in a topic another bot owns — and the stop itself stays
        off the topic queue, exactly as the flag-off path.
        """
        if await self._dropped_by_owner(channel_id, topic, content):
            # Another bot owns this topic: no stop, no reply.
            # (dec: dec-712)
            return None
        return await self._stop_topic(channel_id, topic)

    async def _handle_in_topic(
        self,
        previous: asyncio.Task[None] | None,
        message: dict[str, Any],
        batch_ids: set[int],
        config: ZulipConfig,
    ) -> None:
        """Wait for the topic's previous message, then route this one."""
        if previous is not None:
            # A failed predecessor must not block its topic.
            await asyncio.wait({previous})
        try:
            await self._handle_message(message, batch_ids, config)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Zulip turn failed outside the model call")

    def _reload_config(self) -> ZulipConfig:
        """One whole-config reload at the single entry point for inbound traffic.

        The view reload is the process's only re-read: it refreshes the
        Zulip routing slice AND the agent's half of the same load (via
        ``Agent.apply_config``), and a malformed edit keeps the last
        known-good config in force (``LiveConfigSource.reload`` absorbs the
        failure — never wrap it in a crash). The ``zuliprc`` path and
        ``api_url`` override are the adapter's own pinned fields, rebound
        to the startup block on every read: the transport, the registered
        queue and the Session identities were built from those values.
        Without a live source (a fixed config) this is a no-op.
        """
        if self._view is None:
            return self._config
        loaded = self._view.reload()
        # The transport, the registered queue and the Session identities
        # were built from the startup block, so the slice routed against
        # rebinds those two fields to it on every read — the adapter's own
        # pinning, kept out of the view so each reload stays the newly
        # loaded slice (or, on a malformed edit, the source's last-good).
        pinned = loaded.model_copy(
            update={
                "zuliprc": self._startup_config.zuliprc,
                "api_url": self._startup_config.api_url,
            }
        )
        self._config = pinned
        if self._agent is not None:
            loaded = self._view.source.current
            # A !model selection (spctr-2) rides above the on-disk
            # active_model: the freshly loaded config is retargeted before
            # it is applied, so a switch survives every reload until
            # restart (or a later !model) changes it.
            if self._active_model_override is not None:
                loaded = loaded.model_copy(
                    update={"active_model": self._active_model_override}
                )
            self._agent.apply_config(loaded)
        return pinned

    def _is_allowed_message(
        self, message: dict[str, Any], config: ZulipConfig | None = None
    ) -> bool:
        """Recognize a human trigger in a configured channel on this read.

        ``config`` is the resolved config the batch arrived on; a caller
        that passes none (an existing single-caller convention) reads the
        config in force.
        """
        if config is None:
            config = self._config
        if message.get("type") != "stream":
            return False
        channel_id = message.get("stream_id")
        sender_id = message.get("sender_id")
        if not all(
            isinstance(value, int)
            for value in (channel_id, sender_id, message.get("id"))
        ):
            return False
        return admits_stream_message(
            channel_id=channel_id,
            sender_id=sender_id,
            sender_is_bot=sender_id in self._bot_ids,
            config=config,
            bot_user_id=self._bot_user_id,
        )

    async def _topic_seed_window(
        self, channel_id: int, topic: str, limit: int
    ) -> list[dict[str, Any]] | None:
        """The topic's newest ``limit`` messages, newest first.

        One bounded fetch (``anchor: "newest"``, the client's request
        timeout applies), the owner seed of an unrecorded topic (FR 38,
        spc-1137), bounded by the config in force at call time. ANY
        failure — a transport exception or a malformed answer — is one
        warning and a fail-open ``None``: the caller records
        nothing (not even a claim from the trigger message itself),
        evaluates as today, and the next event retries the fetch. A
        fetch failure is never a lockout.
        """
        try:
            response = await self._client.get_topic_window(
                channel_id, topic, num_before=limit
            )
            messages = (
                response.get("messages") if isinstance(response, dict) else None
            )
            if not isinstance(messages, list):
                raise TypeError("window answer has no messages array")
            entries = [
                entry
                for entry in messages
                if isinstance(entry, dict) and isinstance(entry.get("id"), int)
            ]
            return list(reversed(sorted(entries, key=lambda e: e["id"])))
        except Exception as exc:  # noqa: BLE001 — fail-open by contract (FR 38)
            logger.warning(
                "Topic seed window lookup failed for channel %s topic %r "
                "(fail-open): %s",
                channel_id,
                topic,
                exc,
            )
            return None

    async def _resolve_topic_seed(
        self, key: tuple[int, str], limit: int
    ) -> list[dict[str, Any]] | None:
        """One seed-window fetch per unrecorded topic, shared by concurrent
        callers (spc-1084).

        The queued first message and the ``!stop`` fast path can race for
        the same unrecorded topic: both see it absent from
        ``_topic_owners`` and both would fetch the seed window. Whoever
        arrives first starts the bounded fetch; every other caller awaits
        that same task. A failed lookup still returns ``None`` and records
        nothing, so the next event retries — the fail-open contract — but
        never a second fetch of the in-flight failure.
        """
        channel_id, topic = key
        task = self._topic_opener_inflight.get(key)
        if task is None:
            task = asyncio.create_task(
                self._topic_seed_window(channel_id, topic, limit)
            )
            self._topic_opener_inflight[key] = task

            def _forget(t: asyncio.Task[dict[str, Any] | None]) -> None:
                # Remove the entry only if this is still the task for
                # this key (a later caller may have started a fresh
                # resolution after this one finished).
                if self._topic_opener_inflight.get(key) is t:
                    del self._topic_opener_inflight[key]

            task.add_done_callback(_forget)
        return await task

    async def _dropped_by_owner(
        self, channel_id: int, topic: str, content: Any
    ) -> bool:
        """True when this topic's recorded owner is ANOTHER BOT and the
        message is silently dropped (spc-1071, dec: dec-712).

        Called only under ``topic_owner_routing``, by ``_handle_message``
        (before the ``!stop`` check and all turn machinery) and by the
        ``!stop`` fast path (:meth:`_owned_stop`). The first event for an
        unrecorded topic resolves the topic's seed window — one bounded
        fetch, cached whatever its value; a failed fetch records nothing
        (not even a claim from this message's own mentions) and the caller
        routes as today. Then
        the later-message claim rule applies to *content*: a self-mention
        claims the topic, a mention of another bot hands it away, and a
        human mention or an untagged message changes nothing.
        """
        key = (channel_id, topic)
        if key not in self._topic_owners:
            window = await self._resolve_topic_seed(
                key, self._config.owner_window
            )
            if window is not None:
                # Re-check after the await: a concurrent caller (the
                # !stop fast path racing the queued first message) may
                # have already recorded this key while the fetch was
                # in flight. If so, the seed classification is stale
                # and must not overwrite what the other caller recorded
                # (spc-1084).
                if key not in self._topic_owners:
                    claimed = _claimed_owner(
                        content,
                        full_name=self._bot_full_name,
                        user_id=self._bot_user_id,
                        bot_ids=self._bot_ids,
                        bot_names=self._bot_names,
                    )
                    if claimed is None:
                        # FR 38 (spc-1137): the seed is the most recent
                        # BOT mention among the topic's newest
                        # ``owner_window`` messages — the newest entry
                        # with one decides, never the opener alone. A
                        # bot- or self-authored message is loop guard
                        # (spc-1071): its mentions name no owner. What no
                        # bot mention decides records ``unowned``.
                        claimed = TopicOwner.UNOWNED
                        for entry in window:
                            sender_id = entry.get("sender_id")
                            if isinstance(sender_id, int) and (
                                sender_id in self._bot_ids
                                or sender_id == self._bot_user_id
                            ):
                                continue
                            owner = _claimed_owner(
                                entry.get("content"),
                                full_name=self._bot_full_name,
                                user_id=self._bot_user_id,
                                bot_ids=self._bot_ids,
                                bot_names=self._bot_names,
                            )
                            if owner is not None:
                                claimed = owner
                                break
                    self._topic_owners[key] = claimed
        if key not in self._topic_owners:
            return False
        claimed = _claimed_owner(
            content,
            full_name=self._bot_full_name,
            user_id=self._bot_user_id,
            bot_ids=self._bot_ids,
            bot_names=self._bot_names,
        )
        if claimed is not None:
            self._topic_owners[key] = claimed
        return self._topic_owners[key] is TopicOwner.OTHER

    async def _handle_message(
        self,
        message: dict[str, Any],
        batch_ids: set[int] | None = None,
        config: ZulipConfig | None = None,
        reload: bool = True,
    ) -> None:
        """Route one eligible event without changing its batch order.

        ``config`` is the resolved config this message arrived on (the poll
        loop re-reads once per batch). A direct caller that passes neither
        *config* nor ``reload=False`` reads one here, so every routed
        message reads exactly one config; ``reload=False`` routes against
        the config in force (the accepted pre-routing call convention).
        """
        if config is None and reload:
            config = self._reload_config()
        elif config is None:
            config = self._config
        if not self._is_allowed_message(message, config):
            return
        channel_id = message["stream_id"]
        message_id = message["id"]
        topic = str(message.get("subject", ""))
        # Topic ownership (spc-1071): before ANY turn machinery — the
        # !stop command, the area/frame resolution, the Session probe, the
        # mention_only gate and the indicator all sit behind this block.
        # With the flag off (the default) nothing here runs: byte-for-byte
        # the pre-bead route.
        if config.topic_owner_routing and await self._dropped_by_owner(
            channel_id, topic, message.get("content")
        ):
            return
        if is_stop_command(str(message.get("content", ""))):
            await self._stop_topic(channel_id, topic)
            return
        # The !model switch (spctr-2) intercepts before any Session work:
        # no probe, no area resolution, no turn — it only retargets the
        # agent's active model and replies. It rides the topic chain
        # (_dispatch), so a switch typed while a turn runs applies after
        # that turn finishes.
        content = str(message.get("content", ""))
        if is_model_command(content):
            await self._handle_model_command(channel_id, topic, content)
            return
        # The area comes from this message's own read: the channel_areas
        # override, else the channel name (display_recipient) derived as
        # Discord derives it, else "" — never the working-directory area.
        channel_name = message.get("display_recipient")
        area = resolve_channel_area(
            channel_id=channel_id,
            config=config,
            channel_name=channel_name if isinstance(channel_name, str) else None,
        )
        frame_id = topic_frame_id(
            self._agent.config.agent.name, self._origin, channel_id, topic
        )
        # One Session per topic. The poller chains each topic's messages
        # (_dispatch), so follow-ups in one topic keep their order and
        # never race this probe-and-create.
        entry = self._sessions.get(frame_id)
        if entry is None and config.mention_only and not mentions_bot(
            str(message.get("content", "")),
            full_name=self._bot_full_name,
            user_id=self._bot_user_id,
        ):
            # mention_only (Discord parity): a topic with no active
            # Session starts only on a mention of the bot; a topic
            # that already has one needs none. No probe, no reply.
            # With topic_owner_routing (spc-1071) a topic recorded
            # ``self`` plays that same exemption: this bot owns the
            # topic, so its follow-ups need no mention.
            if not (
                config.topic_owner_routing
                and self._topic_owners.get((channel_id, topic))
                is TopicOwner.SELF
            ):
                return
        if entry is None:
            # Admit-and-remember only on success. The topic chain covers
            # probe and turn. Eligible siblings from this batch are fresh
            # too, but refused IDs are never remembered after the batch
            # ends.
            entry = await self._ensure_session(
                frame_id, channel_id, topic, message_id,
                self._admitted_ids | {message_id} | (batch_ids or set()),
                area=area,
            )
            if entry is not None:
                self._admitted_ids.add(message_id)
                self._sessions[frame_id] = entry
        if entry is None:
            return  # refused or probe-failed; reply already sent
        session = entry[0]
        # A routing edit applies to EVERY topic in the channel on its
        # next message, including a topic whose Session already exists
        # (spec ruling 2026-10-16): re-stamp the run context from this
        # batch's own read through the public Session seam — the mapped
        # area, or the explicit no-area "" — never the area the topic
        # was created with, and never a working-directory fallback.
        session.set_run_context(RunContext(
            interface="zulip",
            mode=RunMode.INTERACTIVE,
            source=f"zulip:{channel_id}:{topic}",
            area=area if area is not None else "",
        ))
        self._mark_activity()  # FR 35: admitted
        await self._run_turn(session, channel_id, topic, message, config)

    async def _ensure_session(
        self,
        frame_id: str,
        channel_id: int,
        topic: str,
        trigger_id: int,
        candidate_ids: set[int],
        area: str | None = None,
    ) -> tuple[Any, list[Any]] | None:
        """Restore an archived topic, or probe an unarchived cold topic.

        Called only for topics this process does not yet own. The trigger
        message and eligible siblings in the current batch are already inside
        fetched history, so their IDs are excluded.
        Messages this process admitted to a Session earlier
        (``candidate_ids``) are likewise fresh in-process messages, not
        prior content; a refused trigger never joins them and stays prior
        content. A probe failure or malformed answer blocks the turn the
        same way. Returns the (Session, per-topic history) entry on
        success, or None when the turn was blocked (the blocking reply is
        sent here, while still holding the turn lock).

        ``area`` is the channel's mapped area on this message's config read:
        a name is carried into the Session's RunContext for the existing
        resolvers, and ``""`` is the explicit no-area — never collapsed,
        never inferred from the working directory. Omitted (``None``) by a
        caller with no routing read, which behaves as the explicit no-area.
        """
        session = self._agent.create_session(frame_id)
        loaded = await session.restore_history()
        if loaded.failed:
            return session, set()
        # spctr-47 (FR 15): the cold-topic trigger is "the conversation has
        # no entries and the load did not fail". A reset topic still has a
        # conversation head — its turns are rewound, so it renders no
        # messages — and must NOT reach the platform fetch.
        store = getattr(self._agent, "provenance_store", None)
        head = (
            await store.conversation_head(frame_id) if store is not None else None
        )
        if head is not None:
            return session, set()
        # A cold topic is read ONCE (FR 37): the fetch bounded to the
        # topic's newest ``history_restore_limit`` messages answers both
        # the probe (an answer that fails to arrive blocks the turn) and
        # the restored history itself.
        try:
            response = await self._client.get_topic_messages(
                channel_id, topic, num_before=self._config.history_restore_limit
            )
            messages = response.get("messages")
            if not isinstance(messages, list):
                raise TypeError("history response has no messages array")
        except (ZulipError, KeyError, TypeError) as exc:
            # Probe failure blocks model work: explicit reply, no turn.
            logger.error(
                "Topic history probe failed for channel %s: %s", channel_id, exc
            )
            await self._send_reply(channel_id, topic, _PROBE_FAILURE_TEXT)
            session.close()
            return None
        # FR 37 (spc-1137): a cold topic is restored, never refused. The
        # newest ``history_restore_limit`` entries become the Session's
        # history, oldest first (sorted on the id, never the fetch order):
        # this account's own messages are assistant context (FR 9a, never a
        # command); every other sender's are user turns prefixed with the
        # sender's name. The trigger and any trigger this process already
        # admitted appear in the fetch without being prior content: they
        # are excluded by id. An entry with no readable id or text is skipped.
        from sr2.models import Message, TextBlock

        def _restorable(entry: Any) -> bool:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), int) \
                    or not isinstance(entry.get("content"), str):
                return False
            own = self._bot_user_id is not None and entry.get("sender_id") == self._bot_user_id
            return own or entry["id"] not in candidate_ids | {trigger_id}

        restorable = sorted(filter(_restorable, messages), key=lambda entry: entry["id"])
        history: list[Message] = []
        for entry in restorable[-self._config.history_restore_limit:]:
            if self._bot_user_id is not None and entry.get("sender_id") == self._bot_user_id:
                history.append(Message(role="assistant", content=[TextBlock(text=entry["content"])]))
                continue
            sender = entry.get("sender_full_name") or str(entry.get("sender_id"))
            history.append(Message(role="user",
                                   content=[TextBlock(text=f"{sender}: {entry['content']}")]))
        if history:
            # spctr-47 (FR 13): SR2 owns history — the fetched backlog is
            # imported, never written to a session list. A frame that
            # picked up entries between load() and here stays with its
            # store content.
            from sr2.orchestrator import ConversationNotEmptyError

            try:
                await session.sr2.import_history(history)
            except ConversationNotEmptyError:
                pass
        session.set_run_context(
            RunContext(
                interface="zulip",
                mode=RunMode.INTERACTIVE,
                source=f"zulip:{channel_id}:{topic}",
                # Mapped area from this message's config read; "" stays the
                # explicit no-area so no consumer falls back to the cwd.
                area=area if area is not None else "",
            )
        )
        return session, set()

    async def _run_turn(
        self,
        session: Any,
        channel_id: int,
        topic: str,
        message: dict[str, Any],
        config: ZulipConfig | None = None,
    ) -> None:
        """Run one admitted message through its topic's Session.

        Working indicator (spc-1014): ``thinking_message`` is posted in the
        topic before the model call, the turn runs through
        ``Session.stream_message``, and the answer (or ``error_message`` on
        a model failure) replaces the placeholder by edit. A failed post or
        edit falls back to new messages; no send or edit failure escapes.
        Meanwhile tool events and text deltas update the placeholder
        through a :class:`_ProgressView` (spc-1015), whose pending edit is
        cancelled before the answer lands. ``config`` is the read this message arrived on (default: the
        config in force).
        """
        if config is None:
            config = self._config
        # This task's own reminder scope: overlapping turns in other topics
        # run in other tasks and never see it (reminders.tool.turn_scope).
        scope_token = reminders_tool.turn_scope.set(
            reminders_tool.TurnScope(
                origin=self._reminders_origin_for(channel_id, message)
            )
        )
        # This task's schedule scope (FR47), only when schedules are on:
        # with no handle there is no tool to read it.
        schedule_token = None
        if getattr(self._agent, "schedules", None) is not None:
            schedule_token = schedule_turn_scope.set(
                ScheduleTurnScope(
                    origin=self._schedules_origin_for(channel_id, message)
                )
            )
        turn_cancelled = False
        placeholder_id: Any = None
        try:
            # Live reload happens upstream once per batch; re-seat the
            # delivery loop here so an enable/settings change lands before
            # this turn's tool could create a row (spc-143).
            await self._sync_reminders()
            await self._sync_schedules()
            placeholder_id = await self._send_reply(
                channel_id, topic, config.thinking_message
            )
            progress = _ProgressView(
                self._client, placeholder_id, config, self._progress_clock,
                footer=(config.working_footer.format(time=self._hhmm_now())
                        if placeholder_id is not None else ""),
            )
            # spctr-86: from here until the turn ends the placeholder is a
            # working reply; the record lets a later startup mark it died
            # if this process exits before the finally below runs.
            self._crash_record_turn(placeholder_id, topic)
            parts: list[str] = []
            try:
                async for event in session.stream_message(
                    str(message.get("content", ""))
                ):
                    if isinstance(event, AgentHandoffStart):
                        text = config.handoff_start_message.format(
                            agent=event.agent, frame_id=event.frame_id
                        )
                        await self._send_reply(channel_id, topic, text)
                        # The placeholder carries the running-handoff
                        # indicator until the frame returns (spctr-44, AC2).
                        progress.handoff_start(event)
                    elif isinstance(event, AgentHandoffEnd):
                        progress.handoff_end()
                        text = config.handoff_end_message.format(
                            agent=event.agent,
                            status=event.status,
                            duration=_format_handoff_duration(event.duration_s),
                        )
                        await self._send_reply(channel_id, topic, text)
                    elif event.frame_id is not None:
                        # Foreign handoff frames never touch caller progress. (dec: dec-362)
                        # While a handoff is active, foreign TOOL events only
                        # tick the aggregate indicator — individual foreign
                        # lines still never render (spctr-44 amends dec-362
                        # for the aggregate only).
                        if isinstance(event, (AgentToolStart, AgentToolResult)):
                            progress.handoff_tool_event()
                        continue
                    elif isinstance(event, AgentTextDelta):
                        parts.append(event.text)
                        progress.text("".join(parts))
                    elif isinstance(event, AgentToolStart):
                        progress.tool_start(event)
                    elif isinstance(event, AgentToolResult):
                        progress.tool_result(event)
            except Exception as exc:
                logger.error("Zulip model turn failed: %s", exc)
                text = config.error_message.replace("{error}", str(exc))
            else:
                text = "".join(parts) or config.empty_response_message
            finally:
                # A stale progress edit must never land on the answer.
                await progress.cancel()
            await self._deliver_answer(
                channel_id, topic, placeholder_id, text, config
            )
        except asyncio.CancelledError:
            # spctr-86: the process is going away mid-turn — keep the
            # record so the next startup marks the placeholder died.
            turn_cancelled = True
            raise
        finally:
            self._crash_clear_turn(placeholder_id)
            if schedule_token is not None:
                schedule_turn_scope.reset(schedule_token)
            reminders_tool.turn_scope.reset(scope_token)
            self._mark_activity()  # FR 35: the TTL counts from the turn's end

    async def _deliver_answer(
        self,
        channel_id: int,
        topic: str,
        placeholder_id: Any,
        text: str,
        config: ZulipConfig,
    ) -> None:
        """Replace the placeholder with *text*, chunked past the limit.

        The first chunk edits the placeholder and the rest follow as new
        messages in order. With no placeholder, or when the edit fails (for
        example the realm's edit time limit expired), every chunk is sent
        as a new message instead.
        """
        chunks = chunk_message(text, config.max_message_length)
        if placeholder_id is not None:
            try:
                await self._client.update_message(placeholder_id, chunks[0])
            except ZulipError as exc:
                logger.error("Zulip reply edit failed: %s", exc)
                # spctr-86: the answer follows as new messages below, so
                # the placeholder must be edited out of its working state
                # explicitly — a stale progress render would read as a
                # reply still being written.
                try:
                    await self._client.update_message(
                        placeholder_id,
                        config.ended_message.format(time=self._hhmm_now()),
                    )
                except ZulipError as ended_exc:
                    logger.error("Zulip ended-state edit failed: %s", ended_exc)
            else:
                chunks = chunks[1:]
        for chunk in chunks:
            await self._send_reply(channel_id, topic, chunk)

    def _reminders_origin_for(self, channel_id: int, message: dict[str, Any]) -> ReminderOrigin:
        """The origin of THIS turn, recorded per message.

        Two concurrent turns in different channels must never record each
        other's origin (spec, Delivery seam): the origin is captured from
        this message's own event (channel, topic, sender, mention) and held
        in this turn's task-local ``turn_scope`` — never a global.
        """
        sender_id = message.get("sender_id")
        topic = str(message.get("subject", ""))
        return ReminderOrigin(
            agent=self._agent.config.agent.name,
            platform="zulip",
            requester_id=str(sender_id) if sender_id is not None else "",
            requester_mention=f"@{sender_id}" if sender_id is not None else "@user",
            channel_id=str(channel_id),
            channel_name=self._channel_display_name(channel_id),
            topic=topic,
        )

    async def _send_reply(self, channel_id: int, topic: str, content: str) -> Any:
        """Deliver one bot-authored message back to the original topic.

        Returns the new message ID, or None when the send failed (logged).
        """
        try:
            return await self._client.send_message(
                type="stream", to=channel_id, topic=topic, content=content
            )
        except ZulipError as exc:
            logger.error("Zulip reply send failed: %s", exc)
            return None

    async def _send_reminder_reply(
        self, channel_id: int, topic: str, content: str
    ) -> None:
        """Deliver one reminder to its destination channel/topic.

        Raises on transport failure: the delivery loop counts the attempt
        and leaves the row pending for the next poll (spc-139 policy).
        """
        await self._client.send_message(
            type="stream", to=channel_id, topic=topic, content=content
        )

    @property
    def _origin(self) -> str:
        """The resolved server origin requests go to (for identities)."""
        return (self._config.api_url or self._credentials.site).rstrip("/")

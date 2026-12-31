"""DiscordInterface — the Interface protocol implementation for Discord.

Implements the Interface protocol (name, start, stop, run) to connect
SR2 spctr to Discord via discord.py.

Architecture:
- DiscordInterface: Implements the Interface protocol. Controls lifecycle.
- DiscordBotAdapter: Wraps discord.py Bot client (start/stop/send/edit).
- SessionMap: Maps channel_id → conversation history (session-per-channel).
- MessageHandler: Pure logic for routing, commands, chunking.

Data flow:
1. User sends message in Discord channel
2. Adapter receives discord.Message → passes to Interface
3. Interface checks: mention filter, channel filter, slash commands
4. For regular messages: Agent.stream_message() with channel-specific history
5. Response streamed via message edits (configurable)
6. Tool execution shown as embeds (configurable)
7. Local image paths in responses are uploaded and replaced with Discord URLs
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiohttp

from spctr.core import RunContext, RunMode
from spctr.events import AgentTextDelta, AgentToolResult, AgentToolStart
from spctr.interfaces.common import (
  ResponseParts,
  render_progress_message,
  render_tool_line,
)
from spctr.interfaces.discord.adapter import DiscordBotAdapter
from spctr.interfaces.discord.config import DiscordConfig
from spctr.interfaces.discord.config_source import (
  DiscordConfigProvider,
  DiscordConfigSource,
  DiscordConfigView,
)
from spctr.reminders import (
  ChannelMatch,
  DeliveryLoop,
  ReminderOrigin,
)
from spctr.reminders import tool as reminders_tool
from spctr.schedules import (
  Schedule,
  start_platform_engine,
  stop_platform_engine,
  sync_platform_engine,
)
from spctr.tools.schedule_tool import ScheduleOrigin, ScheduleTurnScope, schedule_turn_scope
from spctr.interfaces.interface_tools import (
  InterfaceTool,
  register_interface_tool,
  register_interface_tools,
  unregister_interface_tools,
)
from spctr.interfaces.discord.handler import (
  CommandContext,
  chunk_message,
  handle_command,
  parse_slash_command,
  probe_harbinger_status,
  render_model_command,
  resolve_area,
  should_respond,
)
from spctr.interfaces.discord.session_map import SessionMap
from spctr.interfaces.media import (
  AttachmentRef,
  attachment_prompt_block,
  download_attachment,
  image_blocks_for,
  is_image_content_type,
  sanitize_filename,
)
from spctr.workspace import resolve_workspace_root

if TYPE_CHECKING:
  from spctr.agent import Agent
  from spctr.interfaces.discord.session_map import ChannelSession

from spctr.interfaces.interface_tools import register_guidance_section

logger = logging.getLogger(__name__)

# The run context the turn being launched must mount its channel's
# Session under (spctr-37, the wrong-topic streaming reply). Set in the
# LAUNCHING task's context, immediately before the turn task is created:
# a task copies the context current where it is created (the spc-141
# idiom the reminder turn scope uses), so the mount inside the turn task
# reads exactly this request's context. A ContextVar rather than the
# agent-wide slot because the slot is stamped outside the turn lock: a
# concurrent channel's message re-stamps it between this turn's launch
# and its mount, and an entry that cannot derive a channel (the
# interactions gateway) never stamps it at all — both leaked another
# conversation's topic into the reply. Unset means "no context carried":
# the mount falls back to the agent-wide slot, as before.
_turn_run_context: ContextVar[RunContext | None] = ContextVar(
  "spctr_discord_turn_run_context", default=None
)

# The channel/thread the current request came from (spctr-39, FR 6): set
# at the start of the turn's agent run, read by ``discord_send_file`` at
# call time — so a tool-delivered file always lands in the request's own
# conversation, never a channel the model named (spec FR 8: "always target
# the origin channel by construction"). Per task like _turn_run_context
# (PEP 550): concurrent channel turns never see each other's value.
_turn_origin_channel: ContextVar[int | None] = ContextVar(
  "spctr_discord_origin_channel", default=None
)

# Self-identity guidance section (spctr-38, FR 5): static text owned by
# this interface, registered into the interface_tools registry. The
# self_identity resolver renders ONLY this section on discord turns. The
# ``discord_send_file`` tool (FR 6) registers beside it and this text
# names it as the explicit delivery option.
_DISCORD_GUIDANCE = """\
## Discord interface

- **File placement is by path in the final reply.** An absolute file path
  (e.g. an image you just generated) placed in your final reply is
  auto-attached as a real file by the interface — put the path exactly
  where the file should appear, unwrapped and unprose'd. A path anywhere
  else (tool output, an earlier message, wrapped in prose) does nothing.
- **Explicit file delivery: `discord_send_file(path, comment?)`.** To
  attach a file before your final reply, call this tool with the file's
  absolute path and an optional accompanying comment; it is delivered to
  the channel/thread the request came from.
- **Reply where the request came from.** Your reply goes to the
  channel/thread the request came from — do not send replies to other
  channels or topics."""

register_guidance_section("discord", _DISCORD_GUIDANCE)

# The Discord media tool (spctr-39, FR 6): the contract (name, schema and
# the bind from this interface instance to the callable) registers at
# import time; the owning interface registers the callable itself into the
# normal ToolRegistry at turn start — never otherwise — so the schema is
# advertised only while a Discord turn runs.
register_interface_tool(
  InterfaceTool(
    interface="discord",
    name="discord_send_file",
    description=(
      "Send a local file as an attachment to the channel/thread the "
      "current request came from, with an optional accompanying comment."
    ),
    input_schema={
      "type": "object",
      "properties": {
        "path": {
          "type": "string",
          "description": "Absolute path of the file to attach.",
        },
        "comment": {
          "type": "string",
          "description": "Optional message sent alongside the file.",
        },
      },
      "required": ["path"],
    },
    bind=lambda interface: interface.discord_send_file,
  )
)

# The explicit-target Discord tool (spctr-68): posts text and/or a file
# to a channel/thread the agent names — by numeric channel ID or by
# thread name — so an agent never falls back to raw curl with the bot
# token. Registers beside discord_send_file at import time and is
# advertised through the same refcounted turn-scoped registration; the
# origin-targeted discord_send_file is untouched.
register_interface_tool(
  InterfaceTool(
    interface="discord",
    name="discord_send",
    description=(
      "Send text and/or a file to an explicit Discord channel or thread: "
      "by channel_id, or by thread_name (resolved among the bot's "
      "accessible threads). content is the message text, or the caption "
      "when file_path is given; file_path must be an absolute path to an "
      "existing file. Exactly one target (channel_id or thread_name)."
    ),
    input_schema={
      "type": "object",
      "properties": {
        "channel_id": {
          "type": "integer",
          "description": "Numeric ID of the Discord channel to send to.",
        },
        "thread_name": {
          "type": "string",
          "description": "Exact name of an accessible thread to send to.",
        },
        "content": {
          "type": "string",
          "description": "Message text, or the caption when file_path is given.",
        },
        "file_path": {
          "type": "string",
          "description": "Absolute path of an existing file to attach.",
        },
      },
    },
    bind=lambda interface: interface.discord_send,
  )
)


class DiscordInterface:
  """Discord interface for SR2 spctr.

  Implements the Interface protocol. Each Discord channel maintains
  its own conversation history (session-per-channel isolation).
  """

  name = "discord"

  def __init__(
    self,
    config: DiscordConfig | None = None,
    config_source: DiscordConfigProvider | None = None,
  ) -> None:
    """
    Args:
        config: A fixed config. Ignored when config_source is given.
        config_source: Live config source, re-read on every inbound
            message so config edits apply without a process restart.
            A ``DiscordConfigView`` additionally carries the whole
            SpctrConfig, letting model, endpoint, pipeline and tool
            edits reach the running agent — see ``_apply_agent_config``.
            When omitted, *config* is frozen for the life of the process.
    """
    self._config_source = config_source or DiscordConfigSource.static(config)
    self._agent: Agent | None = None
    self._adapter: DiscordBotAdapter | None = None
    self._session_map = SessionMap()
    self._running = False
    # The shared Agent holds one live Session, and restoring a channel
    # replaces it. Serialize restore -> stream so concurrent turns cannot
    # swap the Session under each other (obsidian-hw0f).
    self._agent_turn_lock = asyncio.Lock()
    self._pending_stream_edit: asyncio.Future[None] | None = None
    # Per-channel tool activity lines — prepended to the thinking message
    # during streaming, then replaced by the final response on completion.
    self._tool_lines: dict[int, list[str]] = {}
    # Per-channel accumulated streamed text. Shared state so the unified
    # progress renderer can show tool lines AND text together — without it,
    # the tool path and text path clobber each other's content on the same
    # message (the "edited back and forth" bug).
    self._stream_text: dict[int, str] = {}
    # In-flight agent runs, keyed by channel, so /stop can cancel the
    # current turn. Set while a run is active, removed when it settles.
    self._active_runs: dict[int, asyncio.Task[None]] = {}
    # spctr-45: threads whose session_id has archived turns in the
    # provenance store — the post-restart half of "this thread was
    # already talking" (session-resume FR 6). The in-process SessionMap
    # is empty after a restart, so a plain reply in a pre-existing
    # thread would fail the mention gate. Consulted only when
    # ``mention_only`` is on and the map has no session for the thread;
    # a negative lookup is retried per message (an archive appearing
    # later counts), so one store read per was-active thread at most.
    self._archived_threads: set[int] = set()
    # Reminders (spc-141, FR6/FR22): the delivery loop this interface owns
    # and the reload stamp it started under (see _sync_reminders).
    self._reminders_loop: Any = None
    self._reminders_stamp: int | None = None
    self._reminders_start_task: Any = None
    # Schedules (spc-185, FR23/FR35): the engine this interface owns.
    self._schedules_engine: Any = None
    self._schedules_stamp: int | None = None
    self._schedules_start_task: Any = None

  @property
  def config(self) -> DiscordConfig:
    """The Discord config in force, as of the last reload.

    Reads through to the shared config source, so handling of a message
    sees the values the adapter loaded when that message arrived.
    """
    return self._config_source.current

  async def start(self, agent: "Agent") -> None:
    """Initialize the Discord interface and start the bot.

    Args:
        agent: The spctr Agent instance.
    """
    self._agent = agent
    self._adapter = DiscordBotAdapter(self._config_source)
    self._running = True

    # Set interactive run context for Discord
    agent.set_run_context(
      RunContext(
        interface="discord",
        mode=RunMode.INTERACTIVE,
        source=None,  # channel-specific source set per-message in handler
      )
    )

    # Set up the message handler
    async def _handle_message(message: Any) -> None:
      await self._process_message(message)

    self._adapter.set_message_handler(_handle_message)

    # Wire native slash commands (must be set before adapter.start(), which
    # syncs the command tree in on_ready).
    self._adapter.set_slash_handler(self._handle_slash)

    await self._adapter.start()
    # Reminders (spc-141, FR6): the resolver goes on the Runtime seam at
    # start, which rebuilds the tool already seated so it carries the
    # resolver — see _wire_reminder_channel_lookup.
    self._wire_reminder_channel_lookup(agent)
    self._start_reminders(agent)
    self._start_schedules(agent)

  def _apply_agent_config(self) -> None:
    """Hand the agent the config the adapter just reloaded.

    Only meaningful on the ``DiscordConfigView`` path, where the reload
    covered the whole SpctrConfig. With a plain ``DiscordConfigSource``
    (tests, embedders) there is no agent config to apply and this is a
    no-op.
    """
    if self._agent is None or not isinstance(self._config_source, DiscordConfigView):
      return
    self._agent.apply_config(self._config_source.source.current)

  # ---- reminders (spc-141, FR6/FR9/FR10/FR22) -------------------------------

  def _runtime_of(self, agent: Any) -> Any:
    return getattr(agent, "_runtime", None)

  def _wire_reminder_channel_lookup(self, agent: Any) -> None:
    """Hand this interface's named-channel resolver to the Runtime (spc-159).

    Registered once, at start, through the Runtime's public seam, which
    passes it into every ReminderTool it builds (a live-reload re-seat is
    born with it) and rebuilds the seat that already exists through that
    same construction site (spc-166). The Zulip interface wires the same
    way, for the same reason: the Runtime builds its tool before any
    interface exists to register a resolver.
    """
    registrar = getattr(agent, "set_reminders_channel_resolver", None)
    if registrar is not None:
      registrar(self._resolve_channel)

  async def _resolve_channel(
    self, platform: str, name: str, scope: Any = None
  ) -> list[Any]:
    """FR10: exact case-insensitive match among the ORIGIN guild's channels.

    Only postable text channels match — never a thread, which a reminder
    must never be posted to (AC15). ``scope`` is this turn's reminder scope,
    handed to every Discord resolver by the tool; its guild scopes the
    search, since the origin alone names no guild. No guild or no match
    answers "no match": the tool errors and stores nothing.

    ``spctr_platform`` is the seam's marker that this resolver resolves
    Discord names (spc-159, FR11).
    """
    if platform != "discord" or self._adapter is None or scope is None:
      return []
    guild_id = getattr(scope, "guild_id", None)
    if guild_id is None:
      return []
    matches = []
    for channel in self._adapter.guild_channels(guild_id):
      if (
        self._adapter.is_sendable_text_channel(channel)
        and getattr(channel, "name", None)
        and str(channel.name).lower() == name.lower()
      ):
        matches.append(
          ChannelMatch(channel_id=channel.id, channel_name=channel.name)
        )
    return matches

  # The seam's platform marker (spc-159): set on the underlying function,
  # so every bound ``interface._resolve_channel`` carries it.
  _resolve_channel.spctr_platform = "discord"

  def _reminders_origin_for(
    self,
    channel_obj: Any,
    area: tuple[int | None, str | None],
    message: Any,
  ) -> ReminderOrigin:
    """The origin of THIS turn, built from this message alone.

    Everything is read from the message being handled — its own channel
    object, its own author, the area derived from its own channel — so two
    concurrent turns cannot read each other's (spec, Delivery seam).

    FR9: the destination defaults to the origin's channel ROOT — for a
    message in a thread, that thread's parent channel — so the reminder
    lands where the conversation lives, not in a thread.
    """
    channel_id, channel_name = area
    # The area-bearing channel — a thread's parent. The fallbacks address a
    # channel with no area (a DM) by its own ID rather than an empty string.
    root_id = channel_id if channel_id is not None else getattr(channel_obj, "id", None)
    root_name = (
      channel_name
      if channel_name is not None
      else str(getattr(channel_obj, "name", "") or "")
    )
    author_id = getattr(getattr(message, "author", None), "id", None)
    if author_id is None:
      author_id = getattr(message, "author_id", None)
    return ReminderOrigin(
      agent=self._agent.config.agent.name,
      platform="discord",
      requester_id=str(author_id) if author_id is not None else "",
      # FR13: Discord mentions a user by ID.
      requester_mention=f"<@{author_id}>" if author_id is not None else "",
      channel_id=str(root_id) if root_id is not None else "",
      channel_name=root_name,
      # Discord has no topic; a reminder posts to the channel (FR9).
      topic="",
    )

  # The scope is set and reset in these two helpers, never inline: a
  # ``ContextVar.set`` in a function's own frame makes that function a
  # coroutine whose context attaches to whoever awaits it (PEP 550), which
  # would run a turn against the caller's context instead of the task's.
  def _reminders_scope_open(self, message: Any, channel_obj: Any, area: Any) -> None:
    reminders_tool.turn_scope.set(
      reminders_tool.TurnScope(
        origin=self._reminders_origin_for(channel_obj, area, message),
        guild_id=getattr(getattr(message, "guild", None), "id", None),
      )
    )

  def _reminders_scope_close(self) -> None:
    # A turn's scope was set on entry, so a value is always there; this
    # leaves the task's context as it was before the turn.
    if reminders_tool.turn_scope.get() is not None:
      reminders_tool.turn_scope.set(None)

  def _reminders_turn_open(
    self,
    message: Any,
    channel_obj: Any,
    area: tuple[int | None, str | None],
  ) -> str:
    """Open this turn's reminder scope: its origin and its guild (spc-141).

    A task runs one message and a context is the task's own, so two turns
    in two channels share nothing set here — the isolation the spec's
    Delivery seam demands, with no reliance on the turn lock. The Runtime's
    origin slot is deliberately not written: one shared value is exactly
    what an overlapping turn could overwrite.
    """
    self._reminders_scope_open(message, channel_obj, area)
    return "open"

  def _reminders_turn_close(self, token: Any) -> None:
    """Undo the scope _reminders_turn_open set, in this task only."""
    if token is None:
      return
    self._reminders_scope_close()

  def _start_reminders(self, agent: Any) -> None:
    """Start the delivery loop when this agent has a reminders handle.

    Disabled is None and no loop is built (FR6). The loop claims due rows
    from the Runtime's store and posts them through this interface's
    adapter, so a reminder travels the same send path as a reply. The stamp
    recorded here is what ``_sync_reminders`` compares against afterwards.
    """
    reminders = getattr(agent, "reminders", None)
    if reminders is None:
      return
    if not asyncio.iscoroutinefunction(
      getattr(reminders.store, "reset_sending_to_pending_async", None)
    ):
      # A handle without a usable store is not a reminders handle (a test
      # stand-in): building a loop on it would fail inside the loop's task.
      return

    async def send(channel_id: str, topic: str, content: str) -> None:
      # ``topic`` is Zulip's (FR9); a Discord reminder posts to its channel.
      _message, error = await self._adapter.try_send_message(
        int(channel_id), content
      )
      if error is not None:
        # Raised, not swallowed: a row is marked delivered only once the
        # platform accepted the send (FR17), and a failure feeds FR18.
        raise error

    loop = DeliveryLoop(
      reminders.store,
      send=send,
      poll_seconds=reminders.poll_seconds,
      tz=reminders.tz,
      agent_name=reminders.agent_name,
      # spc-176: this loop serves only Discord — one agent's Zulip loop
      # shares the store and must not touch these rows.
      platform="discord",
    )
    self._reminders_loop = loop
    self._reminders_stamp = getattr(agent, "reminders_stamped", 0)
    self._reminders_start_task = asyncio.ensure_future(loop.start())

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

    Runs once per message, after ``_apply_agent_config``, so the tool this
    turn's model calls is the re-seated one. Steady state costs one int
    compare. Once the Runtime's stamp moves, re-assert from the current
    handle: enable starts, disable stops with pending rows intact, a
    settings change restarts on the fresh settings.
    """
    runtime = self._runtime_of(self._agent)
    stamp = getattr(runtime, "reminders_stamped", None) if runtime else None
    if self._reminders_stamp is not None:
      if stamp == self._reminders_stamp:
        return
      await self._stop_reminders()
    handle = getattr(self._agent, "reminders", None)
    if self._reminders_loop is None and handle is not None:
      self._start_reminders(self._agent)

  # ---- schedules (spc-185, FR23/FR35) ---------------------------------------

  def _start_schedules(self, agent: Any) -> None:
    """Start the schedule engine when this agent has a schedules handle.

    Shared construction lives in :func:`start_platform_engine`
    (spc-1098); this interface keeps its send seam and stamp.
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
      # The row's topic is Zulip-only; Discord posts are channel-scoped.
      _message, error = await self._adapter.try_send_message(
        int(row.dest_channel_id), content
      )
      if error is not None:
        raise error

    engine = start_platform_engine(
      schedules,
      send=send,
      platform="discord",
      # FR10/FR11 (spc-186): the post-construction seam seats the
      # guild-scoped channel resolver on the schedule tool. The Runtime
      # built this tool before any interface existed to register one.
      channel_resolver=self._resolve_channel,
    )
    if engine is None:
      return
    self._schedules_engine = engine
    self._schedules_stamp = getattr(agent, "schedules_stamped", 0)
    self._schedules_start_task = asyncio.ensure_future(engine.start())

  async def _stop_schedules(self) -> None:
    """End the engine; unrun rows are left intact (FR35)."""
    engine = self._schedules_engine
    self._schedules_engine = None
    self._schedules_stamp = None
    await stop_platform_engine(engine)

  async def _sync_schedules(self) -> None:
    """Re-seat the engine after a live config reload (FR23)."""
    await sync_platform_engine(
      self._agent,
      runtime=self._runtime_of(self._agent),
      stamp=self._schedules_stamp,
      has_engine=self._schedules_engine is not None,
      stop=self._stop_schedules,
      start=self._start_schedules,
    )

  # ---- schedules turn scope ------------------------------------------------

  def _schedules_origin_for(
    self,
    channel_obj: Any,
    area: tuple[int | None, str | None],
    message: Any,
  ) -> ScheduleOrigin:
    """The schedule origin of THIS turn (same logic as reminders)."""
    channel_id, channel_name = area
    root_id = channel_id if channel_id is not None else getattr(channel_obj, "id", None)
    root_name = (
      channel_name
      if channel_name is not None
      else str(getattr(channel_obj, "name", "") or "")
    )
    author_id = getattr(getattr(message, "author", None), "id", None)
    if author_id is None:
      author_id = getattr(message, "author_id", None)
    return ScheduleOrigin(
      agent=self._agent.config.agent.name,
      platform="discord",
      requester_id=str(author_id) if author_id is not None else "",
      requester_mention=f"<@{author_id}>" if author_id is not None else "",
      channel_id=str(root_id) if root_id is not None else "",
      channel_name=root_name,
    )

  def _schedules_turn_open(
    self,
    message: Any,
    channel_obj: Any,
    area: tuple[int | None, str | None],
  ) -> str:
    schedule_turn_scope.set(
      ScheduleTurnScope(origin=self._schedules_origin_for(channel_obj, area, message))
    )
    return "open"

  def _schedules_turn_close(self, token: Any) -> None:
    if token is None:
      return
    if schedule_turn_scope.get() is not None:
      schedule_turn_scope.set(None)

  async def stop(self) -> None:
    """Stop the Discord bot and clean up sessions."""
    self._running = False
    await self._stop_reminders()
    await self._stop_schedules()
    if self._adapter is not None:
      await self._adapter.stop()
    self._session_map.clear()

  async def run(self, agent: "Agent") -> None:
    """Run the Discord bot loop.

    This blocks until stop() is called. The adapter handles the
    actual discord.py event loop internally.
    """
    if self._adapter is None:
      await self.start(agent)

    # Run the bot — this blocks until the bot is stopped
    await self._adapter.run()

  async def _resolve_target_channel(
    self,
    message: Any,
    channel_id: int,
    channel_obj: Any,
  ) -> int:
    """Resolve the target channel ID for the response.

    When auto_thread is disabled, returns the message's channel ID
    (the identity path).

    When auto_thread is enabled:
    - If the message is already in a thread, return the thread ID
      (continuation of that conversation).
    - If the message is in a parent channel, ALWAYS create a fresh
      thread and return its ID. Each parent-channel mention is a new
      conversation. (Reusing one thread per parent funnels distinct
      topics into the first thread — the wrong-topic bug, obsidian-a3q.)

    Args:
        message: discord.Message object.
        channel_id: The message's channel ID.
        channel_obj: The message's channel object.

    Returns:
        The channel ID to send responses to.
    """
    logger.info(
      "resolve_target: auto_thread=%s, channel_id=%d, channel_type=%s",
      self.config.auto_thread,
      channel_id,
      type(channel_obj).__name__,
    )
    if not self.config.auto_thread:
      return channel_id

    # If we're already inside a thread, use it as-is (continuation)
    if self._adapter and self._adapter.is_thread_channel(channel_obj):
      return channel_id

    # We're in a parent channel — every mention starts a NEW thread.
    message_id = getattr(message, "id", None)
    if message_id is None or self._adapter is None:
      return channel_id

    # Build thread name from the first line of the message,
    # stripping bot mentions so "<@123456> deploy prod" → "deploy prod"
    content = getattr(message, "content", "")
    if self._adapter:
      for mention in self._adapter.bot_mentions:
        content = content.replace(mention, "")
    first_line = content.strip().split("\n")[0][:70]
    thread_name = first_line or "SR2 conversation"

    thread_id = await self._adapter.create_thread(channel_id, thread_name, message_id)
    if thread_id is not None:
      return thread_id

    # Thread creation failed — fall back to parent channel
    logger.warning(
      "Thread creation failed, falling back to parent channel %d",
      channel_id,
    )
    return channel_id

  def _stamp_area(self, channel_obj: Any) -> RunContext | None:
    """Derive this message's area and stamp it on the agent's RunContext.

    Returns the derived context so the caller can carry it with the turn
    (spctr-37): the agent-wide slot stays stamped for its other readers,
    but the turn itself must not depend on it — a concurrent channel's
    message stamps the slot between this entry and this turn's Session
    mount, and an entry whose channel cannot be derived (the
    interactions gateway) stamps nothing at all.

    Runs after ``should_respond`` and after ``_apply_agent_config()``, so
    the ``channel_areas`` map in force is the one this message loaded.
    Uses the message's own channel — not any thread later created for the
    reply — so a fresh auto-created thread never shifts the area.

    Discord always resolves an area: "no area" reaches ``RunContext`` as
    ``""``, never ``None`` — ``None`` means "this interface does not do
    areas" and would let ``PlanResolver`` fall through to
    ``SR2_PROJECT``/cwd, the silent-substitution bug this feature exists
    to remove.
    """
    ctx = self._run_context_for_channel(channel_obj)
    if ctx is not None:
      self._agent.set_run_context(ctx)
    return ctx

  def _run_context_for_channel(
    self,
    channel_obj: Any,
    channel_id: int | None = None,
  ) -> RunContext | None:
    """The run context THIS channel derives, built from this channel alone.

    The derivation ``_stamp_area`` has always done — from the channel the
    request arrived in (its parent's, for a thread) — but pure: it reads
    no shared state, so a turn can carry and mount its own context even
    after another channel's message stamped the agent-wide slot
    (spctr-37: the wrong-topic streaming reply). ``channel_obj`` may be
    None when the platform delivered only a channel id (the interactions
    gateway); the area then resolves from the id alone, so an unmapped id
    yields "" — this channel's context, never a previously-stamped
    channel's.

    Discord always resolves an area: "no area" reaches ``RunContext`` as
    ``""``, never ``None`` — ``None`` means "this interface does not do
    areas" and would let ``PlanResolver`` fall through to
    ``SR2_PROJECT``/cwd, the silent-substitution bug this feature exists
    to remove.
    """
    if self._adapter is None or self._agent is None:
      return None

    if channel_obj is None:
      # No channel object to read a name from: resolve from the id alone,
      # so an unmapped id yields "" — this channel's context, never the
      # previously-stamped channel's (spctr-37).
      resolved, _provenance = resolve_area(
        channel_id, None, self.config.channel_areas
      )
      logger.info(
        "area=%s (channel id only, channel=%s)", resolved or "", channel_id
      )
      return RunContext(
        interface="discord",
        mode=RunMode.INTERACTIVE,
        source=None,
        area=resolved if resolved is not None else "",
      )

    area_channel_id, area_channel_name = self._adapter.area_channel(channel_obj)
    resolved, provenance = resolve_area(
      area_channel_id, area_channel_name, self.config.channel_areas
    )

    if provenance == "override" and resolved is None:
      logger.info(
        "area=none (channel_areas override, channel=%s)",
        area_channel_id,
      )
    elif resolved is None:
      logger.info("area=none (channel=%s)", area_channel_id)
    elif provenance == "override":
      logger.info(
        "area=%s (channel_areas override, channel=%s)",
        resolved,
        area_channel_id,
      )
    else:
      logger.info(
        "area=%s (derived from channel name, channel=%s)",
        resolved,
        area_channel_id,
      )

    return RunContext(
      interface="discord",
      mode=RunMode.INTERACTIVE,
      source=None,
      area=resolved if resolved is not None else "",
    )

  async def _process_message(self, message: Any) -> None:
    """Process an incoming Discord message.

    Extracts channel_id, content, and author from the discord.Message
    object, then routes through the handler logic.

    When auto_thread is enabled, determines the effective channel ID:
    if the message is already in a thread, use the thread ID;
    if the message is in a parent channel, create a thread and route
    to the thread ID.

    Args:
        message: discord.Message object from discord.py.
    """
    if self._adapter is None or self._agent is None:
      return

    # The adapter reloaded the config when this message arrived; push the
    # non-Discord half of that load into the agent before handling it.
    self._apply_agent_config()

    # Extract plain data from discord.Message
    channel_obj = getattr(message, "channel", None)
    if channel_obj is None:
      logger.warning("Could not extract channel from message")
      return

    channel_id = getattr(channel_obj, "id", None)
    if channel_id is None:
      logger.warning("Could not extract channel_id from message")
      return

    content = getattr(message, "content", "")
    # spc-1143: attachment metadata is read before the empty-content bail
    # (FR 3), and an attachment-only message must reach the mention checks
    # (FR 2) — bail only when there is neither text nor a real attachment
    # list. Test doubles that are bare MagicMocks count as no attachments.
    attachments = self._message_attachments(message)
    if not content and not attachments:
      return

    bot_id = self._adapter.bot_id
    bot_mentions = self._adapter.bot_mentions

    # Skip mention check if we're inside a thread where the agent
    # already has an active session — the conversation was started by
    # a mention (or mention_only was off), no need to mention again.
    # spctr-45: after a restart the SessionMap is empty, so the map
    # alone says nothing about threads that were talking before it. When
    # the map has no session here and only mention_only still needs a
    # mention, fall through to the archive the same turn's memory is
    # restored from: a thread whose session_id has archived turns was
    # active, so its plain replies keep landing with their history.
    in_active_thread = bool(
      self._adapter.is_thread_channel(channel_obj)
      and channel_id in self._session_map.active()
    )
    if not in_active_thread and self.config.mention_only:
      in_active_thread = await self._thread_was_active(channel_id)

    if not should_respond(
      content, self.config.mention_only and not in_active_thread, bot_id, bot_mentions
    ):
      # AC2: the drop is logged once, at INFO — channel ID and reason,
      # never the message content.
      logger.info(
        "discord: dropping unmentioned message in channel %s"
        " (mention_only, no active session)",
        channel_id,
      )
      return

    # The context THIS request derived from its own channel, carried to
    # its turn through the launching task's context (spctr-37). The
    # agent-wide slot is also stamped, as before, for readers outside the
    # turn; the turn task copies this task's context at creation and
    # mounts its Session from the carried context, so a stamp landing
    # meanwhile cannot leak another channel's topic into the reply.
    _turn_run_context.set(self._stamp_area(channel_obj))

    # Reminders (spc-141): carry this turn's origin and guild, and follow a
    # live-reload re-seat (spc-143) before this turn's tool can create a row.
    reminders_token = self._reminders_turn_open(
      message, channel_obj, self._adapter.area_channel(channel_obj)
    )
    schedules_token = self._schedules_turn_open(
      message, channel_obj, self._adapter.area_channel(channel_obj)
    )
    try:
      await self._sync_reminders()
      await self._sync_schedules()
      # Parse slash commands
      command, rest = parse_slash_command(content)

      if command is not None:
        target = await self._resolve_target_channel(
          message, channel_id, channel_obj
        )
        await self._handle_command(command, rest, target)
        return

      # Determine effective channel for threading
      target_channel_id = await self._resolve_target_channel(
        message, channel_id, channel_obj
      )

      # spc-1143: the respond decision has passed, so download any
      # attachments and name them in the prompt before the turn runs
      # (FR 1/FR 3). Skipped or failed attachments are noted, never fatal.
      # spc-1149: when the active model has vision, image attachments also
      # ride the turn as base64 image content parts.
      refs = await self._download_attachments(message)
      images = self._vision_image_blocks(refs)
      if refs:
        # spctr-22 (FR 10): the block renders from what preparation
        # actually produced. When the vision flag is on, the count is the
        # image parts the request will really carry — the vision claim
        # appears solely alongside them, and a load failure leaves no
        # parts and no claim (the increment-1 path listing, AC 9-r2).
        # Without the flag, the count is the image attachments on disk —
        # spc-1149's "saved but no vision" line for the file tools.
        image_count = (
          len(images)
          if self._active_model_vision()
          else sum(
            1
            for ref in refs
            if ref.path is not None
            and is_image_content_type(ref.content_type)
          )
        )
        block = attachment_prompt_block(
          refs,
          header=self.config.attachments_header,
          vision=self._active_model_vision(),
          image_count=image_count,
        )
        content = f"{content}\n\n{block}" if content else block

      # Regular message — process through the agent (cancellable via /stop)
      await self._run_agent(content, target_channel_id, images)
    finally:
      _turn_run_context.set(None)
      self._schedules_turn_close(schedules_token)
      self._reminders_turn_close(reminders_token)

  @staticmethod
  def _message_attachments(message: Any) -> list[Any]:
    """Return the message's real attachments, or [] when none.

    discord.py exposes ``Message.attachments`` as a list; any other
    value (missing attribute, a MagicMock on a test double) counts as
    no attachments so the spc-1143 ingest never fires spuriously.
    """
    raw = getattr(message, "attachments", None)
    if isinstance(raw, (list, tuple)):
      return list(raw)
    return []

  def _inbox_dir(self) -> Path:
    """Resolve the attachment inbox directory (spc-1143 FR 5).

    ``config.inbox_dir`` wins when set; the default lives under the
    agent workspace root so file tools can reach it. Created on demand
    by the download path, not here.
    """
    if self.config.inbox_dir:
      return Path(self.config.inbox_dir).expanduser()
    return resolve_workspace_root() / "inbox" / "discord"

  async def _download_attachments(self, message: Any) -> list[AttachmentRef]:
    """Download the message's attachments into the inbox (spc-1144 FR 1/6).

    Files land under ``<inbox>/<sanitized author>/<sanitized filename>``
    with ``-1``/``-2`` suffixes on collision (never overwrite — the inbox
    persists across messages). Each attachment is individually guarded:
    one over ``max_attachment_mb`` is skipped without any HTTP request
    and names its size and the cap; an HTTP error, timeout or missing
    URL yields a skipped ref. Both log a warning, and the remaining
    attachments and the turn itself always proceed.
    """
    attachments = self._message_attachments(message)
    if not attachments:
      return []

    author = getattr(message, "author", None)
    raw_name = (
      getattr(author, "display_name", None)
      or getattr(author, "name", None)
      or str(getattr(author, "id", "unknown"))
      if author is not None
      else "unknown"
    )
    author_dir = self._inbox_dir() / sanitize_filename(str(raw_name))

    refs: list[AttachmentRef] = []
    for att in attachments:
      filename = sanitize_filename(str(getattr(att, "filename", "") or "attachment"))
      size = int(getattr(att, "size", 0) or 0)
      # Show the type as received (FR 7 / dec-1128): a present-but-empty
      # content_type passes through as-is; the octet-stream default applies
      # only when the attribute is absent.
      content_type = str(getattr(att, "content_type", "application/octet-stream"))
      url = getattr(att, "url", None)
      if not url:
        logger.warning("Attachment %s has no URL; skipping", filename)
        refs.append(
          AttachmentRef(
            filename=filename,
            size=size,
            content_type=content_type,
            path=None,
            skipped_reason="no download URL",
          )
        )
        continue
      # FR 6: the size cap is decided from the advertised size alone, so
      # an oversized file is never fetched. ``size`` missing or 0 is not
      # over cap — a 0-byte attachment still downloads (AC4-r4).
      max_bytes = self.config.max_attachment_mb * 1024 * 1024
      if size > max_bytes:
        reason = (
          f"over size cap: {size} bytes > "
          f"{self.config.max_attachment_mb} MB cap"
        )
        logger.warning(
          "Attachment %s %s; skipping without download", filename, reason
        )
        refs.append(
          AttachmentRef(
            filename=filename,
            size=size,
            content_type=content_type,
            path=None,
            skipped_reason=reason,
          )
        )
        continue
      # The download claims its own name at the moment the bytes arrive
      # (exclusive create), so a failed fetch leaves no stub behind and a
      # saved file — from this message or an earlier one — is never
      # overwritten.
      try:
        async with aiohttp.ClientSession(
          timeout=aiohttp.ClientTimeout(total=60)
        ) as session:
          dest = await download_attachment(session, str(url), author_dir, filename)
        refs.append(
          AttachmentRef(
            filename=filename,
            size=size,
            content_type=content_type,
            path=dest,
            skipped_reason=None,
          )
        )
      except Exception as exc:
        logger.warning("Attachment %s failed to download: %s", filename, exc)
        refs.append(
          AttachmentRef(
            filename=filename,
            size=size,
            content_type=content_type,
            path=None,
            skipped_reason=f"download failed: {exc}",
          )
        )
    return refs

  def _active_model_vision(self) -> bool:
    """Whether the active model accepts image content parts (spc-1149).

    Read from the whole-config source's active ``ModelConfig.vision``.
    Any other config path (plain source, tests) has no model metadata and
    answers False — the pre-vision behavior.
    """
    if isinstance(self._config_source, DiscordConfigView):
      mc = self._config_source.source.current.active_model_config
      if mc is not None:
        return bool(mc.vision)
    return False

  def _vision_image_blocks(self, refs: list[AttachmentRef]) -> list[Any]:
    """ImageBlocks for saved image attachments when the model has vision.

    Empty when vision is off (the spc-1143 text-only behavior) or when no
    saved attachment is an image. Individual load failures are skipped
    inside :func:`image_blocks_for`; spctr-22 (FR 10) additionally guards
    the call itself — if building the parts raises, the turn proceeds with
    no images (the attachments block falls back to the path listing) and
    without the vision claim.
    """
    if not self._active_model_vision():
      return []
    try:
      return image_blocks_for(refs)
    except Exception as exc:
      logger.warning("Vision image parts unavailable this turn: %s", exc)
      return []

  def _command_context(self, channel_id: int) -> CommandContext:
    """Build a CommandContext, enriched with live model info when available.

    The whole-config path (DiscordConfigView) carries models and the
    active-model pointer, so /status can show what the agent is talking
    to. Other paths (tests, embedders) leave those fields None.
    """
    session = self._channel_session(channel_id)
    active_model: str | None = None
    model_label: str | None = None
    if isinstance(self._config_source, DiscordConfigView):
      cfg = self._config_source.source.current
      active_model = cfg.active_model
      mc = cfg.active_model_config
      model_label = mc.model if mc.base_url is None else f"{mc.model} @ {mc.base_url}"
    rc = self._agent.run_context if self._agent is not None else None
    area = rc.area if rc is not None and isinstance(rc.area, str) else None
    return CommandContext(
      channel_id=channel_id,
      session_id=session.session_id,
      message_count=(
        len(session.session.history) if session.session is not None else 0
      ),
      active_model=active_model,
      model_label=model_label,
      area=area,
    )

  async def _run_agent(
    self,
    content: str,
    channel_id: int,
    images: list[Any] | None = None,
  ) -> None:
    """Run one agent turn as a cancellable task so /stop can abort it.

    The turn runs as a tracked ``asyncio.Task`` keyed by channel. If /stop
    cancels it, ``CancelledError`` (a BaseException, so the stream loop's
    ``except Exception`` never swallows it) unwinds ``_process_through_agent``
    without finalizing; we then render the partial output plus a stop note.

    The task is born from the CALLER'S context (spc-141): a task copies
    the context current where it is created, so the reminder turn scope
    set around ``_process_message`` reaches the tool the model calls
    over here.
    """
    task = asyncio.ensure_future(
      self._process_through_agent(content, channel_id, images)
    )
    self._active_runs[channel_id] = task
    try:
      await task
    except asyncio.CancelledError:
      await self._finalize_cancelled(channel_id)
    finally:
      if self._active_runs.get(channel_id) is task:
        del self._active_runs[channel_id]

  async def _finalize_cancelled(self, channel_id: int) -> None:
    """Render a stopped turn: partial streamed text + a stop marker.

    History needs no pairing fix here (spctr-47): SR2 closed the
    cancelled turn in the shared archive with its cancelled marker.
    """
    self._cancel_pending_stream_edit()
    session = self._session_map.get_or_create(channel_id)
    thinking_id = session.pending_message_id
    partial = self._stream_text.get(channel_id, "")
    note = "⏹ Stopped."
    display = f"{partial}\n\n{note}" if partial.strip() else note
    if thinking_id is not None and self._adapter:
      await self._adapter.edit_message(channel_id, thinking_id, display)
    session.pending_message_id = None

  async def _stop_command(self, channel_id: int) -> str:
    """Handle /stop (and its /cancel alias) — cancel this channel's run."""
    task = self._active_runs.get(channel_id)
    if task is None or task.done():
      return "Nothing is running in this channel."
    task.cancel()
    return "⏹ Stopping the current run."

  async def _model_command(self, text: str) -> str:
    """Handle /model — list models or switch the active one.

    Reads the live model list from the whole-config source and persists a
    switch by writing the model name to the writable pointer file
    (``$SR2_ACTIVE_MODEL_FILE``) — the only writable surface, since the
    config itself is mounted read-only. The next message's config reload
    retargets the LLM. Returns the text to send back.
    """
    cfg = None
    if isinstance(self._config_source, DiscordConfigView):
      cfg = self._config_source.source.current
    if cfg is None:
      return "⚠ Model switching isn't available in this configuration."

    pointer = os.environ.get("SR2_ACTIVE_MODEL_FILE")
    response, selection = render_model_command(
      text, set(cfg.models), cfg.active_model, pointer is not None
    )
    if selection is not None and pointer:
      try:
        Path(pointer).write_text(f"{selection}\n")
      except OSError as exc:
        logger.warning("Failed to write model pointer %s: %s", pointer, exc)
        return f"⚠ Could not persist the switch: {exc}"
    return response

  async def _handle_command(
    self,
    command: str,
    rest: str,
    channel_id: int,
  ) -> None:
    """Process a slash command.

    Args:
        command: Command name (already lowercase).
        rest: Remainder of message content.
        channel_id: Discord channel ID.
    """
    # /hb — probe Harbinger via the CLI, bypassing the LLM entirely.
    if command == "hb":
      output = await probe_harbinger_status()
      if self._adapter is not None:
        for chunk in chunk_message(output, self.config.max_message_length):
          await self._adapter.send_message(channel_id, chunk)
      return

    # /model — list or switch the active model. Writes the pointer file;
    # the next message's reload retargets the LLM.
    if command == "model":
      response = await self._model_command(rest)
      if self._adapter is not None:
        for chunk in chunk_message(response, self.config.max_message_length):
          await self._adapter.send_message(channel_id, chunk)
      return

    # /stop (+ /cancel alias) — cancel the current run in this channel.
    if command in ("stop", "cancel"):
      response = await self._stop_command(channel_id)
      if self._adapter is not None:
        await self._adapter.send_message(channel_id, response)
      return

    # /retry — re-run the last user message, dropping the turn it replaces.
    if command == "retry":
      if self._adapter is not None:
        recalled = await self._rewind_channel(channel_id, retry=True)
        if recalled is None:
          await self._adapter.send_message(
            channel_id,
            "Nothing to retry — no earlier message in this channel.",
          )
        else:
          text, images = recalled
          await self._run_agent(text, channel_id, images)
      return

    ctx = self._command_context(channel_id)
    response = handle_command(command, rest, ctx)

    if command == "reset":
      await self._rewind_channel(channel_id)

    if response is not None:
      if self._adapter is not None:
        chunks = chunk_message(response, self.config.max_message_length)
        for chunk in chunks:
          await self._adapter.send_message(channel_id, chunk)

    # /ask with content — process through agent
    if command == "ask" and rest.strip():
      await self._run_agent(rest, channel_id)

  async def _handle_slash(
    self,
    name: str,
    text: str,
    interaction: Any,
  ) -> None:
    """Dispatch a native Discord slash command.

    Mirrors the text-prefix path (``_handle_command``) but responds through
    the interaction instead of a channel message. Slash commands arrive on
    the interactions gateway, so they bypass the on_message mention/channel
    filters — the channel allowlist is re-applied here to match the message
    path.

    Args:
        name: Command name (without leading /), already lowercase.
        text: Command argument text (only ``/ask`` uses it).
        interaction: The discord.py Interaction (treated opaquely; all
            discord.py calls route through the adapter).
    """
    if self._adapter is None or self._agent is None:
      return

    if not self._adapter.access_allowed(interaction):
      await self._adapter.interaction_send(
        interaction,
        "⚠ Commands aren't enabled for this user, server, or channel.",
      )
      return

    # The adapter reloaded config when the interaction arrived; push the
    # non-Discord half into the agent, mirroring the message path.
    self._apply_agent_config()

    channel_obj = getattr(interaction, "channel", None)
    channel_id = getattr(interaction, "channel_id", None)
    if channel_id is None and channel_obj is not None:
      channel_id = getattr(channel_obj, "id", None)
    if channel_id is None:
      await self._adapter.interaction_send(
        interaction, "⚠ Could not resolve this channel."
      )
      return

    # This interaction's own run context, derived before any await so no
    # other channel's stamp can slip in first (spctr-37), and carried to
    # its turn through this task's context. With a resolvable channel
    # object the agent-wide slot is also stamped, exactly as before; with
    # only an id the turn still carries its own context instead of
    # reading a slot some other channel stamped last.
    if channel_obj is not None:
      _turn_run_context.set(self._stamp_area(channel_obj))
    else:
      _turn_run_context.set(self._run_context_for_channel(channel_obj, channel_id))

    # Reminders (spc-141): this interaction's turn carries its own origin
    # and guild, and follows a live-reload re-seat, exactly like the
    # message path.
    reminders_token = self._reminders_turn_open(
      interaction,
      channel_obj,
      self._adapter.area_channel(channel_obj) if channel_obj else (None, None),
    )
    schedules_token = self._schedules_turn_open(
      interaction,
      channel_obj,
      self._adapter.area_channel(channel_obj) if channel_obj else (None, None),
    )
    try:
      await self._sync_reminders()
      await self._sync_schedules()
      await self._dispatch_slash(name, text, interaction, channel_id, channel_obj)
    finally:
      _turn_run_context.set(None)
      self._schedules_turn_close(schedules_token)
      self._reminders_turn_close(reminders_token)

  async def _dispatch_slash(
    self,
    name: str,
    text: str,
    interaction: Any,
    channel_id: int,
    channel_obj: Any,
  ) -> None:
    """The slash command bodies, running inside the turn's reminder scope."""
    # /hb — probe Harbinger via the CLI, bypassing the LLM. Can take a few
    # seconds, so defer first to keep the interaction alive.
    if name == "hb":
      await self._adapter.interaction_defer(interaction)
      output = await probe_harbinger_status()
      for chunk in chunk_message(output, self.config.max_message_length):
        await self._adapter.interaction_send(interaction, chunk)
      return

    # /model — list or switch the active model.
    if name == "model":
      response = await self._model_command(text)
      for chunk in chunk_message(response, self.config.max_message_length):
        await self._adapter.interaction_send(interaction, chunk)
      return

    # /stop (+ /cancel alias) — cancel the current run in this channel.
    if name in ("stop", "cancel"):
      response = await self._stop_command(channel_id)
      await self._adapter.interaction_send(interaction, response)
      return

    # /retry — re-run the last user message. Ack with the recalled prompt as
    # a visible anchor, then stream into the channel like a normal message.
    if name == "retry":
      recalled = await self._rewind_channel(channel_id, retry=True)
      if recalled is None:
        await self._adapter.interaction_send(
          interaction,
          "Nothing to retry — no earlier message in this channel.",
        )
        return
      text, images = recalled
      await self._adapter.interaction_send(interaction, f"🔁 {text}")
      await self._run_agent(text, channel_id, images)
      return

    # /ask — run the agent loop. Acknowledge with the prompt as a visible
    # anchor (slash input is otherwise hidden from other members), then
    # stream into the channel exactly like a normal message.
    if name == "ask":
      prompt = text.strip()
      if not prompt:
        await self._adapter.interaction_send(
          interaction, "⚠ `/ask` needs a message. Try `/ask <your question>`."
        )
        return
      await self._adapter.interaction_send(interaction, f"💭 {prompt}")
      await self._run_agent(prompt, channel_id)
      return

    # Text-producing commands: /new, /status, /help.
    ctx = self._command_context(channel_id)
    response = handle_command(name, text, ctx)

    if name == "reset":
      await self._rewind_channel(channel_id)

    if response is not None:
      for chunk in chunk_message(response, self.config.max_message_length):
        await self._adapter.interaction_send(interaction, chunk)
    else:
      await self._adapter.interaction_send(interaction, "Done.")

  async def _process_through_agent(
    self,
    content: str,
    channel_id: int,
    images: list[Any] | None = None,
  ) -> None:
    """Route a message through the Agent and stream the response.

    Orchestrates the full flow: session setup, agent call with stream
    rendering, history management, and final message delivery.

    Args:
        content: The user's message text.
        channel_id: Discord channel ID.
        images: Base64 image blocks riding this turn as vision content
            (spc-1149); None or empty for text-only turns.
    """
    if self._adapter is None or self._agent is None:
      return

    session = self._channel_session(channel_id)

    # Send initial placeholder message for streaming
    thinking_msg = await self._adapter.send_message(
      channel_id, self.config.thinking_message
    )
    thinking_id = getattr(thinking_msg, "id", None) if thinking_msg else None
    session.pending_message_id = thinking_id

    # Reset tool lines and streamed text for this channel — each agent
    # turn gets a fresh log.
    self._tool_lines[channel_id] = []
    self._stream_text[channel_id] = ""

    async with self._agent_turn_lock:
      # Show typing indicator while calling the agent (per-message, visible to Discord users).
      # The typing context manager auto-clears when the first message edit/send happens.
      async with self._adapter.channel_typing(channel_id):
        # spctr-39 (FR 6): carry this request's origin channel per task and
        # advertise this turn's interface tool through the normal tool
        # registry — only while a turn under this interface runs, so the
        # schema consumes context budget on Discord turns and on no others.
        # Refcounted: overlapping channel turns share one registration, and
        # the tool leaves the registry when the last of them ends.
        origin_token = _turn_origin_channel.set(channel_id)
        tools_token = register_interface_tools(
          getattr(self._agent, "registry", None), "discord", self
        )
        try:
          # Drive this channel's Session and render stream events to
          # Discord (spctr-47: SR2 loads the channel's history itself).
          response_parts, stream_error = await self._drive_agent_stream(
            session.session, content, channel_id, thinking_id, images
          )
        finally:
          unregister_interface_tools(tools_token)
          _turn_origin_channel.reset(origin_token)

    if stream_error is not None:
      session.pending_message_id = None
      return

    # Finalize: set the complete response
    final_text = "".join(response_parts)
    if not final_text:
      final_text = "(No response generated)"

    # Cancel any pending streaming edit — it would overwrite our
    # finalized message with the "..." version (race condition).
    self._cancel_pending_stream_edit()

    # Detect local image paths in the final response and upload them
    # to Discord before sending the text.
    if self._adapter:
      final_text = await self._upload_images_in_text(final_text, channel_id)

    # Send final message(s) — chunked if too long
    if thinking_id is not None and self._adapter:
      chunks = chunk_message(final_text, self.config.max_message_length)
      if len(chunks) == 1:
        # Single chunk — edit the thinking message
        await self._adapter.edit_message(channel_id, thinking_id, chunks[0])
      else:
        # Multiple chunks — edit first, send rest as new messages
        await self._adapter.edit_message(channel_id, thinking_id, chunks[0])
        for chunk in chunks[1:]:
          await self._adapter.send_message(channel_id, chunk)

    session.pending_message_id = None

  async def _drive_agent_stream(
    self,
    session: Any,
    content: str,
    channel_id: int,
    thinking_id: int | None,
    images: list[Any] | None = None,
  ) -> tuple[list[str], Exception | None]:
    """Drive the agent's message stream and render events to Discord.

    Handles the event loop: collects text deltas, sends stream edits,
    renders tool start/result embeds. Separates the Discord rendering
    concern from the orchestration in _process_through_agent.

    Args:
        content: The user's message text.
        channel_id: Discord channel ID.
        thinking_id: ID of the thinking placeholder message.
        images: ImageBlocks riding this turn as vision content
            (spctr-22, FR 8); None or empty for text-only turns.

    Returns:
        Tuple of (collected response text parts, error or None).
        If error is not None, the thinking message was already updated
        with the error and no finalization should occur.
    """
    response_parts = ResponseParts(self.config.paragraph_separator)
    last_edit_time: float | None = None
    loop = asyncio.get_event_loop()

    try:
      async for event in session.stream_message(content, images):
        if event.frame_id is not None:
          # A handed-off agent's events never interrupt the caller's text.
          continue
        if isinstance(event, AgentTextDelta):
          response_parts.text(event.text)
          self._maybe_edit_stream(
            channel_id,
            thinking_id,
            "".join(response_parts),
            last_edit_time,
            loop,
          )
          last_edit_time = loop.time()

        elif isinstance(event, AgentToolStart):
          response_parts.tool_call()
          await self._render_tool_start(event, channel_id)

        elif isinstance(event, AgentToolResult):
          response_parts.tool_call()
          await self._render_tool_result(event, channel_id)

        # AgentDone is handled after the loop

    except Exception as exc:
      logger.error("Agent stream error: %s", exc)
      error_msg = f"Error: {exc}"
      if thinking_id is not None and self._adapter:
        await self._adapter.edit_message(channel_id, thinking_id, error_msg)
      return response_parts, exc

    return response_parts, None

  async def _render_tool_start(
    self,
    event: AgentToolStart,
    channel_id: int,
  ) -> None:
    """Render a tool-start event by appending a line to the thinking message.

    Tool activity lines accumulate in the thinking message itself so
    everything stays in one message — no separate tool-log to scroll past.

    Args:
        event: The AgentToolStart event.
        channel_id: Discord channel ID.
    """
    if not self.config.tool_embed_enabled:
      return

    line = render_tool_line(
      self.config.tool_start_line,
      event.name,
      str(event.input),
      self.config.tool_line_max_chars,
    )
    self._tool_lines.setdefault(channel_id, []).append(line)
    self._flush_tool_lines(channel_id)

  async def _render_tool_result(
    self,
    event: AgentToolResult,
    channel_id: int,
  ) -> None:
    """Render a tool-result event by appending a line to the thinking message.

    Tool activity lines accumulate in the thinking message itself so
    everything stays in one message — no separate tool-log to scroll past.

    Args:
        event: The AgentToolResult event.
        channel_id: Discord channel ID.
    """
    if not self.config.tool_embed_enabled:
      return

    template = (
      self.config.tool_result_error_line
      if event.is_error
      else self.config.tool_result_ok_line
    )
    line = render_tool_line(
      template,
      event.name or "tool",
      str(event.content).replace("\n", "|"),
      self.config.tool_line_max_chars,
    )
    self._tool_lines.setdefault(channel_id, []).append(line)
    self._flush_tool_lines(channel_id)

  def _flush_tool_lines(self, channel_id: int) -> None:
    """Re-render the thinking message after a tool event.

    Delegates to the unified progress renderer so tool lines and the
    accumulated streamed text are shown TOGETHER in one message — they
    no longer clobber each other.

    Args:
        channel_id: Discord channel ID.
    """
    session = self._session_map.get_or_create(channel_id)
    self._render_progress(channel_id, session.pending_message_id)

  def _render_progress(
    self,
    channel_id: int,
    thinking_id: int | None,
  ) -> None:
    """Render combined progress (tool lines + streamed text) to the thinking message.

    Single source of truth for the in-progress message. Both the tool
    path and the text-delta path funnel through here, so the message
    always shows everything accumulated so far instead of flipping
    between tool-only and text-only content.

    The edit is scheduled on the tracked ``_pending_stream_edit`` future
    so finalization (or a newer progress render) can cancel a stale edit
    before it lands — the same race guard the text path already used.

    Args:
        channel_id: Discord channel ID.
        thinking_id: ID of the thinking placeholder message.
    """
    if thinking_id is None or self._adapter is None:
      return

    lines = self._tool_lines.get(channel_id, [])
    text = self._stream_text.get(channel_id, "")

    # The one progress renderer (spc-1022): tool lines, a blank line, then
    # the streamed text plus "...", or the configured thinking placeholder
    # while no text has arrived, tailed to the message length limit.
    content = render_progress_message(
      lines,
      text,
      self.config.thinking_message,
      self.config.max_message_length,
    )

    # Supersede any pending edit — this render reflects the latest state.
    self._cancel_pending_stream_edit()
    self._pending_stream_edit = asyncio.ensure_future(
      self._adapter.edit_message(channel_id, thinking_id, content)
    )

  async def _upload_images_in_text(self, text: str, channel_id: int) -> str:
    """Detect local image paths in response text and upload to Discord.

    Handles two patterns:
    1. Markdown images: ![alt](/path/to/image.png)
    2. Plain text paths: "sitting at /tmp/spctr_images/spctr.png"

    Uploads each image via send_image() and replaces the reference
    with "[📎 image attached]" so the text remains clean.

    Args:
        text: The final response text.
        channel_id: Discord channel ID.

    Returns:
        Text with image references replaced by attachment markers.
    """
    if self._adapter is None:
      return text

    # Pattern 1: Markdown images ![alt](/path)
    md_pattern = re.compile(r"!\[([^\]]*)\]\((/[^\)]+)\)")
    for m in list(md_pattern.finditer(text)):
      img_path = m.group(2)
      if await self._try_upload(img_path, channel_id):
        text = text.replace(m.group(0), "📎 [image attached]")

    # Pattern 2: Plain text paths (common image extensions)
    plain_pattern = re.compile(
      r"(?<![\w:/.])(/[\w./-]+\.(?:png|jpg|jpeg|gif|webp|bmp))(?![\w])",
      re.IGNORECASE,
    )
    for img_path in dict.fromkeys(
      m.group(1) for m in plain_pattern.finditer(text)
    ):
      if await self._try_upload(img_path, channel_id):
        text = text.replace(img_path, "📎 [image attached]")

    return text

  async def _try_upload(self, image_path: str, channel_id: int) -> bool:
    """Try to upload a single image to Discord.

    Args:
        image_path: Absolute path to the image file.
        channel_id: Discord channel ID.

    Returns:
        True if the upload succeeded, False otherwise.
    """
    if self._adapter is None:
      return False
    try:
      from pathlib import Path

      path = Path(image_path)
      if not path.exists():
        logger.warning("Image path does not exist: %s", image_path)
        return False
      await self._adapter.send_image(channel_id, path)
      logger.info("Uploaded image to Discord: %s", image_path)
      return True
    except Exception:
      logger.exception("Failed to upload image: %s", image_path)
      return False

  async def discord_send_file(
    self, path: str, comment: str | None = None
  ) -> str:
    """Send a file attachment to the origin conversation (spctr-39, FR 6).

    The origin channel is read from ``_turn_origin_channel`` — the turn
    sets it before the agent loop runs — never from a tool argument, so a
    tool-delivered file targets the channel/thread the request came from
    by construction (spec FR 8). The comment, when given, rides the send
    as the accompanying message. Returns a confirmation naming the
    delivered filename and target channel, or an error string the agent
    sees (never a raised exception — the tool loop renders the string).
    """
    if self._adapter is None:
      return "Error: the Discord connection is not available."
    channel_id = _turn_origin_channel.get()
    if channel_id is None:
      return "Error: no origin channel is known for this turn."
    file_path = Path(path).expanduser()
    if not file_path.is_file():
      return f"Error: no file at {path}."
    message = await self._adapter.send_image(
      channel_id, file_path, comment or ""
    )
    if message is None:
      logger.warning("discord_send_file failed for %s in channel %s",
                     file_path, channel_id)
      return (
        f"Error: could not deliver {file_path.name} to channel "
        f"{channel_id}."
      )
    logger.info("discord_send_file delivered %s to channel %s",
                file_path, channel_id)
    return (
      f"Delivered {file_path.name} as a file attachment to channel "
      f"{channel_id}."
    )

  async def discord_send(
    self,
    channel_id: int | None = None,
    thread_name: str | None = None,
    content: str | None = None,
    file_path: str | None = None,
  ) -> str:
    """Send text and/or a file to an explicit Discord target (spctr-68).

    The target is exactly one of ``channel_id`` (numeric) or
    ``thread_name`` (resolved case-insensitively among the bot's
    accessible threads) — never the origin channel and never channel
    discovery. ``content`` is the message text, or the caption when
    ``file_path`` is given; a file send requires an absolute path to an
    existing file. Returns a confirmation containing the sent message's
    ID, or an error string the agent sees — never a raised exception.
    Every successful send logs an audit line naming the actor and target
    (never the message text or file contents).
    """
    if self._adapter is None:
      return "Error: the Discord connection is not available."
    if (channel_id is None) == (thread_name is None):
      return (
        "Error: provide exactly one target — channel_id or thread_name."
      )

    target = channel_id
    if thread_name is not None:
      target = await self._adapter.resolve_thread_by_name(thread_name)
      if target is None:
        return f"Error: no accessible thread named {thread_name}."

    if file_path is not None:
      path = Path(file_path).expanduser()
      if not path.is_absolute():
        return (
          f"Error: file_path must be an absolute path, got {file_path}."
        )
      if not path.is_file():
        return f"Error: no file at {file_path}."
      message = await self._adapter.send_image(target, path, content or "")
      if message is None:
        logger.warning(
          "discord_send file send failed for %s in channel %s",
          path, target,
        )
        return f"Error: could not deliver the file to channel {target}."
    else:
      if content is None:
        return "Error: provide content or file_path to send."
      message, error = await self._adapter.try_send_message(target, content)
      if error is not None or message is None:
        logger.warning(
          "discord_send text send failed for channel %s: %s",
          target, error,
        )
        return f"Error: could not send to channel {target}."

    message_id = getattr(message, "id", None)
    actor = "unknown"
    if self._agent is not None:
      agent_config = getattr(self._agent, "config", None)
      agent_name = getattr(
        getattr(agent_config, "agent", None), "name", None
      )
      if agent_name:
        actor = str(agent_name)
    logger.info(
      "discord_send: actor=%s target=%s message_id=%s",
      actor, target, message_id,
    )
    return f"Sent message {message_id} to channel {target}."

  def _cancel_pending_stream_edit(self) -> None:
    """Cancel any pending streaming edit future to prevent it from
    overwriting a finalized message.
    """
    if self._pending_stream_edit is not None and not self._pending_stream_edit.done():
      self._pending_stream_edit.cancel()
      self._pending_stream_edit = None

  def _maybe_edit_stream(
    self,
    channel_id: int,
    message_id: int | None,
    current_text: str,
    last_edit_time: float | None,
    loop: asyncio.AbstractEventLoop,
  ) -> None:
    """Edit the streaming message if enough time has passed.

    Uses asyncio.ensure_future to avoid blocking the event loop.
    The pending future is tracked so it can be cancelled before
    finalization or when a newer edit supersedes it.

    Args:
        channel_id: Discord channel ID.
        message_id: ID of the message being edited.
        current_text: Current accumulated response text.
        last_edit_time: Time of the last edit (None for first edit).
        loop: Current asyncio event loop.
    """
    if message_id is None or self._adapter is None:
      return

    # Always record the latest text so a tool flush in between throttled
    # edits still renders the up-to-date streamed text.
    self._stream_text[channel_id] = current_text

    if self.config.edit_stream_interval <= 0:
      return  # Streaming edits disabled

    now = loop.time()
    if (
      last_edit_time is None
      or (now - last_edit_time) >= self.config.edit_stream_interval
    ):
      # Render combined progress (tool lines + this text) through the
      # single tracked future.
      self._render_progress(channel_id, message_id)

  async def _thread_was_active(self, channel_id: int) -> bool:
    """True when this channel's session_id has archived turns (spctr-45).

    The mention gate's post-restart half of "active thread": the source
    of "was active" is the provenance archive (spc-1026), the same store
    the restored memory comes from, so a thread the bot was talking in
    before a restart keeps accepting plain replies under
    ``mention_only: true``. True for a session whose every archived turn
    was rewound — the archive still says the thread was talking, while
    the reconstructed history is independently empty (spec AC7-c2).

    A store read raising, or no store at all, is treated as not-was-
    active: the message is dropped and logged (FR 7's restore-failure
    notices stay SR2's job). Positive answers are remembered for the
    process lifetime so a thread costs at most one store read; negative
    ones are not, so a thread that becomes archived mid-process counts.
    """
    if channel_id in self._archived_threads:
      return True
    store = getattr(self._agent, "provenance_store", None)
    if store is None:
      return False
    from sr2.pipeline.provenance import TURN_ARCHIVE_LAYER

    from spctr.interfaces.discord.session_map import ChannelSession

    session_id = ChannelSession.session_id_for(channel_id)
    try:
      entries = await store.get_session(session_id, layer=TURN_ARCHIVE_LAYER)
    except Exception:
      logger.debug(
        "discord: provenance read for channel %s failed;"
        " treating the thread as not previously active",
        channel_id,
      )
      return False
    if any(entry.layer == TURN_ARCHIVE_LAYER for entry in entries):
      self._archived_threads.add(channel_id)
      return True
    return False

  def _channel_session(self, channel_id: int) -> ChannelSession:
    """The channel's ChannelSession, its spctr Session created lazily.

    spctr-47 (AC 19): every channel holds its own Session on the shared
    Runtime — SR2 loads that channel's history from the shared store.
    The new Session gets this interface's run context with the channel
    as its source. The context mounted is the one the LAUNCHING task
    carried for this turn (``_turn_run_context``, spctr-37) — the
    request's own derivation, immune to a concurrent channel's stamp —
    falling back to the agent-wide slot only when nothing was carried
    (direct callers of ``_rewind_channel``/``_run_agent`` in tests and
    embedders).
    """
    session = self._session_map.get_or_create(channel_id)
    if session.session is None and self._agent is not None:
      from spctr.core import RunContext, RunMode

      session.session = self._agent.create_session(session.session_id)
      rc = _turn_run_context.get()
      if rc is None:
        rc = self._agent.run_context
      if rc is not None:
        session.session.set_run_context(
          RunContext(
            interface="discord",
            mode=RunMode.INTERACTIVE,
            source=f"discord:{channel_id}",
            area=rc.area if isinstance(rc.area, str) else "",
          )
        )
    return session

  async def _rewind_channel(
    self, channel_id: int, *, retry: bool = False
  ) -> tuple[str, list[Any]] | None:
    """Persist a reset/retry through SR2's rewind API (spctr-47, FR 8).

    The rewind entry goes to the shared store first, so a restart does
    not bring back the dropped turns — the channel's next request is
    empty (reset) or replays the recalled user input (retry). A retry
    returns ``(text, images)`` — the recalled turn's user blocks — or
    None when there is no turn to retry (nothing is written).
    """
    from sr2.models import ImageBlock, TextBlock

    agent = self._agent
    if agent is None:
      return None
    async with self._agent_turn_lock:
      session = self._channel_session(channel_id)
      if session.session is None:
        return None
      if retry:
        blocks = await session.session.sr2.retract_last_turn()
        if not blocks:
          return None
        text = "".join(b.text for b in blocks if isinstance(b, TextBlock))
        images = [b for b in blocks if isinstance(b, ImageBlock)]
        return text, images or None
      await session.session.sr2.reset()
      self._session_map.reset(channel_id)
      return None

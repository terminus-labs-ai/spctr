"""Discord interface configuration model.

DiscordConfig is a pydantic model that holds all Discord-specific
configuration. It is intended to be nested under agent.discord in the
SpctrConfig (or loaded as a standalone config block).
"""
from __future__ import annotations

import os
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

_VAR_RE = re.compile(r"\$\{([^}]+)\}")


def _resolve_env(raw: str) -> str:
    """Resolve ${VAR} tokens in a string using os.environ.

    Unresolved tokens are left as-is (non-fatal for token strings).
    """
    def _replace(match: re.Match) -> str:
        name = match.group(1)
        return os.environ.get(name, match.group(0))

    return _VAR_RE.sub(_replace, raw)


class DiscordConfig(BaseModel):
    """Configuration for the Discord interface.

    Attributes:
        token: Discord bot token (required for a real connection; can be
               empty for tests that mock the bot client).
        channels: List of channel IDs to monitor. Empty list means all
                  text channels the bot has access to.
        guilds: List of guild IDs to monitor. Empty list means all guilds;
                direct messages are exempt from this filter.
        users: List of user IDs to monitor. Empty list means all users.
        mention_only: If True, only respond when the bot is mentioned
                      (via @BotName or <@BotID>). If False, respond to
                      every message in configured channels.
        max_message_length: Maximum length of a single Discord message
                            sent by the bot. Discord hard limit is 2000.
        edit_stream_interval: Seconds between message edits when
                              simulating streaming output. Set to 0 to
                              disable streaming edits (send one final
                              message instead).
        tool_embed_enabled: Whether to send tool execution updates as
                            Discord embeds.
        tool_line_max_chars: The longest ``{input}``/``{content}`` value a
                             tool line shows; a longer value is cut to this
                             many characters plus ``...``.
        tool_start_line: The line a tool start appends to the in-progress
                         message; ``{name}`` and ``{input}`` are filled in.
        tool_result_ok_line: The line a successful tool result appends;
                             ``{name}`` and ``{content}`` (newlines shown as
                             ``|``) are filled in.
        tool_result_error_line: The line a failed tool result appends; the
                                same placeholders as ``tool_result_ok_line``.
        thinking_message: The placeholder sent to the channel when a turn
                          starts, before the model call; the answer replaces
                          it by edit, and it is what the in-progress message
                          shows until streamed text arrives.
        auto_thread: If True, automatically create a channel thread when
                     a new conversation starts in a parent channel and
                     route all replies into that thread instead of the
                     parent channel. Defaults to False.
        channel_areas: Channel ID (as string) to area name. Overrides the
                       name derived from the channel itself. An empty-string
                       value means the channel has no area. Keyed on the
                       parent channel for threads.
        inbox_dir: Directory where inbound message attachments are saved
                   before the agent's turn runs (spc-1143). Empty means
                   the default ``<workspace_root>/inbox/discord/``,
                   resolved via ``resolve_workspace_root()`` and created
                   on demand.
        max_attachment_mb: Size cap for a single inbound attachment, in
                           MiB. Larger attachments are skipped and named
                           in the prompt block. (Cap enforcement ships
                           with spc-1144.)
        attachments_header: The first line of the attachments block
                            appended to the agent's prompt when a message
                            carried attachments; one line per saved,
                            skipped or failed file follows it (spc-1145).
    """
    token: str = ""
    channels: list[int] = Field(default_factory=list)
    guilds: list[int] = Field(default_factory=list)
    users: list[int] = Field(default_factory=list)
    mention_only: bool = False
    max_message_length: int = 2000
    edit_stream_interval: float = 1.0
    tool_embed_enabled: bool = True
    tool_line_max_chars: int = 80
    tool_start_line: str = "▶ `{name}` - `{input}`"
    tool_result_ok_line: str = "✓ `{name}` - `{content}`"
    tool_result_error_line: str = "✖ `{name}` - `{content}`"
    thinking_message: str = "⏳ Thinking..."
    auto_thread: bool = False
    channel_areas: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Channel ID (as string) to area name. Overrides the name derived "
            "from the channel itself. An empty-string value means the channel "
            "has no area. Keyed on the parent channel for threads."
        ),
    )
    inbox_dir: str = ""
    max_attachment_mb: int = 25
    attachments_header: str = "Attachments:"

    @field_validator("token", mode="before")
    @classmethod
    def _resolve_token_env(cls, v: str) -> str:
        """Resolve ${VAR} tokens in the bot token."""
        if isinstance(v, str):
            return _resolve_env(v)
        return v

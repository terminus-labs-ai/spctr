"""REPL interface — prompt_toolkit + Rich terminal REPL.

A native-terminal replacement for the Textual TUI.  Because it never takes
over the screen (no alt-screen buffer), copy/select, paste and quotes all
work exactly like a normal shell session:

- prompt_toolkit PromptSession gives real readline shortcuts, multiline
  input, persistent history and slash-command completion.
- Enter submits the message and Shift+Enter (or Alt+Enter) inserts a newline,
  which is the inverse of prompt_toolkit's multiline default.
- Rich renders streaming output to stdout: text deltas stream live, thinking
  is dimmed/italicized, tool calls show as status lines, the final reply is
  rendered as Markdown.

Slash commands (identical semantics to the TUI):
  /quit /exit /new /help /tools /history /context /save [path] /load <path>
  /resume [| <idx> | <session-id>]

Terminal counterpart of Discord's /model (spc-956):
  /model [name]

Ctrl-C during a turn stops the turn (twice in quick succession force-quits);
Ctrl-C at the prompt abandons the half-typed input.

Usage: spctr config.yaml --interface repl
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import textwrap
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable
from uuid import uuid4

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion, FuzzyWordCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout.processors import Processor, Transformation, TransformationInput
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.markdown import Markdown
from rich.segment import Segment
from rich.text import Text

from sr2.models import TextBlock
from spctr.config import SpctrConfig
from spctr.core import RunContext, RunMode
from spctr.session import HandoffHandle
from spctr.events import (
    AgentDone,
    AgentHandoffEnd,
    AgentHandoffStart,
    AgentThinkingDelta,
    AgentTextDelta,
    AgentToolResult,
    AgentToolStart,
)
from spctr.interfaces.session_io import (
    default_save_path,
    estimate_history_stats,
    format_history_summary,
    load_session,
    save_session,
)

if TYPE_CHECKING:
    from spctr.agent import Agent

logger = logging.getLogger(__name__)

# Rows a /resume page shows (FR 12).
_RESUME_LIST_LIMIT = 15
# Sessions one /resume listing snapshot holds (FR 14): the paging window is
# _RESUME_LIST_LIMIT rows, but /resume <idx> resolves against this snapshot,
# so a fetch cap is also the highest reachable index until the next fetch.
_RESUME_SNAPSHOT_LIMIT = 200
# Reserved argument words of /resume: navigation, never session-id lookups.
_RESUME_NAV: frozenset[str] = frozenset({"more", "back"})

def _queue_preview(text: str, limit: int) -> str:
    """Compact one-line preview of a queued message.

    Newlines collapse to spaces so the preview always fits one console line;
    the result is truncated to *limit* characters with an ellipsis.  The REPL
    call sites pass ``repl_queue_preview_len`` from the agent config.
    """
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1] + "…"

_HELP = """\
Commands:
  /quit     — exit the REPL
  /exit     — exit the REPL
  /new    — start a new session
  /help     — show this help
  /tools    — list available tools
  /history  — show conversation history
  /context  — show session id, message count and estimated context tokens
  /save [path]  — save session to JSON (default: ~/.spctr/session.json)
  /load <path>  — load session from JSON
  /resume [| <idx> | <session-id>]  — list archived sessions, or take one over
  /resume more | /resume back  — page through the last /resume listing
  /model [name]  — list models, or switch the active one
  /queue        — {repl_queue_help}
  /queue clear  — {repl_queue_clear_help}

Multiline input: Enter sends the message, Shift+Enter (or Alt+Enter) adds a
newline.  Shift+Enter only reaches the REPL if your terminal is set to send a
distinct sequence for it; Alt+Enter always works.
Ctrl-C during a turn stops the turn (press twice to force quit).  Ctrl-C at
the prompt abandons the current input.  Ctrl-D or /quit exits.  History is
persisted between runs.
"""

_COMMANDS = [
    "/quit",
    "/exit",
    "/new",
    "/help",
    "/tools",
    "/history",
    "/context",
    "/save",
    "/load",
    "/resume",
    "/resume more",
    "/resume back",
    "/model",
    "/queue",
    "/queue clear",
]

# Message backgrounds for scrollback (spctr-29, FR1-2/FR4): the operator's
# submitted message and the agent's committed reply get distinct backgrounds
# so the two read as separate blocks.  Module-level strings — no config keys
# this increment.  Both are dark 256-grey steps so Rich's coloured Markdown
# foregrounds and the dim/italic thinking style stay legible on them in a
# typical dark terminal; the values are ours to pick, the distinctness is the
# contract.
USER_MSG_STYLE = "on grey23"
AGENT_MSG_STYLE = "on color(235)"
# The same user grey in prompt_toolkit's own syntax, for the input area
# (spctr-34): the spec's ``on grey23`` is Rich spelling and prompt_toolkit
# cannot parse it — ``bg:`` + the nearest hex grey to 256-colour grey23.
# The default token is keyed as '' (not '.'): the renderer asks the merged
# style for the *empty* style string for every buffer cell, and a literal
# '.' key never matches there.
PROMPT_INPUT_BG = "bg:#656565"


def _no_color() -> bool:
    """True when the environment asks for unstyled output (NO_COLOR)."""
    return bool(int(os.environ.get("NO_COLOR", "0")))


def render_markdown(text: str, console: Console | None = None) -> Text | Markdown:
    """Return a Rich renderable for markdown text.

    Falls back to plain Text if rich rendering is unavailable.  Honors NO_COLOR
    via the passed (or default) console — no string round-tripping needed in a
    native terminal, which also keeps copy/paste clean of ANSI artifacts.
    """
    try:
        return _UnwrappedMarkdown(text)
    except Exception:
        return Text(text)


_INLINE_STYLES = {
    "strong_open": "bold",
    "em_open": "italic",
    "s_open": "strike",
    "link_open": "underline",
}


class _UnwrappedMarkdown(Markdown):
    """Markdown whose prose blocks print as one physical line each.

    Paragraphs, list items, blockquotes and headings are emitted unwrapped,
    unpadded and uncropped, so the terminal does the wrapping and a copied
    line is the source line.  Every link prints as its bare URL (any label
    is dropped) with no OSC 8 escape.  Code
    fences, tables and other blocks keep Rich's own rendering.
    """

    def __rich_console__(self, console, options):  # type: ignore[override]
        tokens = self.parsed
        source = self.markup.split("\n")
        lists: list[list] = []  # [ordered, next_number, item_start_pending]
        quote_depth = 0
        first = True
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            kind = tok.type
            if kind in ("bullet_list_open", "ordered_list_open"):
                start = int(tok.attrs.get("start", 1) or 1)
                lists.append([kind == "ordered_list_open", start, False])
            elif kind in ("bullet_list_close", "ordered_list_close"):
                lists.pop()
            elif kind == "list_item_open":
                lists[-1][2] = True
            elif kind == "blockquote_open":
                quote_depth += 1
            elif kind == "blockquote_close":
                quote_depth -= 1
            elif kind in ("paragraph_open", "heading_open"):
                prefix = "▌ " * quote_depth
                if lists:
                    prefix += "  " * (len(lists) - 1)
                    current = lists[-1]
                    if current[2]:
                        prefix += f"{current[1]}. " if current[0] else "• "
                        current[1] += 1
                        current[2] = False
                    else:
                        prefix += "  "
                line = Text(prefix, end="")
                base = "bold" if kind == "heading_open" else ""
                line.append_text(self._inline(tokens[i + 1], base))
                if not first and not lists:
                    yield Segment.line()
                first = False
                yield from line.render(console)
                yield Segment.line()
                i += 3
                continue
            elif tok.map is not None and kind in (
                "fence",
                "code_block",
                "table_open",
                "hr",
                "html_block",
            ):
                start, end = tok.map
                block = textwrap.dedent("\n".join(source[start:end]))
                if not first:
                    yield Segment.line()
                first = False
                yield Markdown(block, code_theme=self.code_theme, hyperlinks=False)
                if kind == "table_open":
                    while tokens[i].type != "table_close":
                        i += 1
            i += 1

    @staticmethod
    def _inline(token, base: str) -> Text:
        """Flatten one inline token to a single-line Text with plain links."""
        text = Text(style=base)
        styles: list[str] = []
        links: list[tuple[str, int]] = []
        for child in token.children or []:
            kind = child.type
            style = " ".join(styles)
            if kind in ("text", "html_inline"):
                text.append(child.content, style=style)
            elif kind in ("softbreak", "hardbreak"):
                text.append(" ", style=style)
            elif kind == "code_inline":
                text.append(child.content, style=f"{style} bold".strip())
            elif kind == "image":
                text.append(str(child.attrs.get("src", "")), style=style)
            elif kind in _INLINE_STYLES:
                styles.append(_INLINE_STYLES[kind])
                if kind == "link_open":
                    links.append((str(child.attrs.get("href", "")), len(text.plain)))
            elif kind.endswith("_close") and styles:
                styles.pop()
                if kind == "link_close" and links:
                    href, start = links.pop()
                    if href and text.plain[start:] != href:
                        text.right_crop(len(text.plain) - start)
                        text.append(href, style=" ".join(styles))
        return text


def _rows(text: str, width: int) -> int:
    """Terminal rows a plain string occupies at *width* columns."""
    if width < 1:
        width = 1
    return sum(max(1, -(-len(line) // width)) for line in text.split("\n"))


def _tail_rows(text: str, width: int, max_rows: int) -> str:
    """Return the tail of *text* that fits in at most *max_rows* terminal rows.

    A Rich ``Live`` region can only erase itself while every one of its rows is
    still on screen: the escape sequence it emits walks the cursor up N rows and
    clears each one.  Rows that scrolled off the top are unreachable, so a live
    frame taller than the terminal leaves a permanent, unparsed copy of the
    reply in scrollback — which is then printed a second time as Markdown.
    Cropping the frame to a tail that always fits keeps the erase total.
    """
    if width < 1:
        width = 1
    if max_rows < 1:
        return ""
    kept: list[str] = []
    rows = 0
    for line in reversed(text.split("\n")):
        line_rows = max(1, -(-len(line) // width))
        if rows + line_rows > max_rows:
            room = max_rows - rows
            if room > 0:
                kept.append(line[-room * width:])
            break
        kept.append(line)
        rows += line_rows
    kept.reverse()
    return "\n".join(kept)


def _history_file() -> Path:
    """Path to the persistent prompt history file."""
    path = Path.home() / ".spctr" / "history"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# Legacy muscle-memory aliases: typed prefix -> renamed command to offer.
# The FuzzyWordCompleter cannot surface "/model" from "/change" typing (the
# rename dropped "/change-model" from _COMMANDS), so the completer offers the
# renamed command for these exact inputs ahead of the fuzzy results.
_COMMAND_ALIASES = {
    "/change": "/model",
}


class _SlashCompleter(Completer):
    """Slash-command completer gated to slash-prefixed input.

    ``FuzzyWordCompleter`` alone would offer the command list against ANY
    typed word (it fuzzy-matches the current word against the list), so
    typing a normal sentence like ``the `` would pop up a menu of every
    slash command and swallow the keystroke.  This wrapper delegates to the
    fuzzy completer only when the line the cursor sits on begins with ``/``,
    and yields nothing otherwise.
    """

    def __init__(self, words) -> None:
        self._fuzzy = FuzzyWordCompleter(words)

    def get_completions(self, document: Document, complete_event) -> Iterable[Completion]:
        # Only the first line matters: slash commands are top-level, and the
        # buffer only grows via backslash continuation, so a non-slash first
        # line means the user is typing a normal message.
        first_line = document.text_before_cursor.rsplit("\n", 1)[-1]
        if not first_line.startswith("/"):
            return
        # A legacy alias pins its completion: typing the old command name
        # offers the renamed command first (deduped against the fuzzy list).
        alias = _COMMAND_ALIASES.get(first_line)
        if alias is not None:
            yield Completion(alias, start_position=-len(first_line))
        seen = {alias}
        for completion in self._fuzzy.get_completions(document, complete_event):
            if completion.text not in seen:
                seen.add(completion.text)
                yield completion


# Shift+Enter has no encoding of its own in a default terminal: it sends the
# same "\r" as Enter.  The two escape encodings that DO carry the modifier are
# both folded onto Keys.ControlM by prompt_toolkit, which makes them
# indistinguishable from a plain Enter.  Re-point them at ControlJ so the
# newline binding below can claim them when the terminal emits them.
_SHIFT_ENTER_SEQUENCES = (
    "\x1b[27;2;13~",  # xterm modifyOtherKeys=2
    "\x1b[13;2u",  # kitty / CSI-u keyboard protocol
)


def _install_shift_enter_sequences() -> None:
    """Map the Shift+Enter escape sequences to ControlJ.  Idempotent."""
    for sequence in _SHIFT_ENTER_SEQUENCES:
        ANSI_SEQUENCES[sequence] = Keys.ControlJ


_install_shift_enter_sequences()


def _make_key_bindings() -> KeyBindings:
    """Enter submits; Shift+Enter (or Alt+Enter) inserts a newline.

    prompt_toolkit's multiline default is the inverse — Enter inserts and
    Meta+Enter accepts — so both keys are bound explicitly.  A session's own
    bindings are merged after the defaults, and the last match wins, so these
    take precedence.
    """
    kb = KeyBindings()

    @kb.add("c-m")  # Enter
    def _submit(event) -> None:
        buffer = event.current_buffer
        # A highlighted completion takes the keystroke first, otherwise
        # picking a slash command would also fire the message.
        completion = buffer.complete_state and buffer.complete_state.current_completion
        if completion is not None:
            buffer.apply_completion(completion)
            return
        buffer.validate_and_handle()

    @kb.add("c-j")  # Shift+Enter (remapped above), Ctrl+J
    @kb.add("escape", "c-m")  # Alt/Meta+Enter — what most terminals send
    def _newline(event) -> None:
        event.current_buffer.insert_text("\n")

    return kb


def _agent_name(agent: object) -> str:
    """Best-effort display name for the agent at the prompt.

    Real agents carry ``config.agent.name``; test fakes and mocks may not
    have a config at all, in which case we fall back to ``spctr``.
    """
    name = getattr(getattr(getattr(agent, "config", None), "agent", None), "name", None)
    return name if isinstance(name, str) and name else "spctr"


class _PadInputLineProcessor(Processor):
    """Pad each buffer line with styled spaces to fill the visual row.

    prompt_toolkit's renderer only paints cells that hold characters; the
    trailing empty cells of an input row keep the terminal default background.
    This processor appends a fragment of spaces carrying PROMPT_INPUT_BG so
    every cell of the input row — text and trailing empties alike — carries
    the user background, matching the persisted row (spctr-34).

    The padding is computed for the last visual row of the (possibly
    wrapped) buffer line: each visual row holds ``width - 2`` text cells
    (2 cells for the prompt/continuation prefix).  One cell is reserved for
    BufferControl's trailing cursor space, which is re-emitted with the
    input background so it does not wrap.
    """

    def __init__(self, style: str) -> None:
        self.style = style

    def apply_transformation(self, ti: TransformationInput) -> Transformation:
        fragments = list(ti.fragments)
        # BufferControl appends a trailing cursor space ('', ' ') to every
        # line.  Detach it, pad, then re-emit it with the input background.
        has_cursor_space = (
            len(fragments) >= 1
            and fragments[-1][0] == ""
            and fragments[-1][1] == " "
        )
        if has_cursor_space:
            fragments = fragments[:-1]
        text_width = sum(len(text) for _style, text in fragments)
        # Each visual row holds width - 2 text cells (2 for the prefix).
        row_capacity = ti.width - 2
        if row_capacity <= 0:
            if has_cursor_space:
                fragments.append((self.style, " "))
            return Transformation(fragments)
        # At an exact row fill, the last-row occupancy is zero: padding a
        # further full row plus the cursor space paints the wrapped cursor
        # row completely instead of leaving its trailing cells unstyled.
        last_row_used = text_width % row_capacity
        # Reserve one cell for the cursor space so the line never wraps.
        pad = row_capacity - last_row_used - 1
        if pad > 0:
            fragments.append((self.style, " " * pad))
        if has_cursor_space:
            fragments.append((self.style, " "))
        return Transformation(fragments)


def _make_prompt_session(completer):
    """Build the PromptSession.  Factored out so tests can monkeypatch it
    without fighting parameterized generic syntax (PromptSession[str])."""
    no_color = _no_color()
    input_processors = (
        [] if no_color else [_PadInputLineProcessor(PROMPT_INPUT_BG)]
    )
    return PromptSession(
        message="> ",
        history=FileHistory(str(_history_file())),
        completer=completer,
        # The input area IS the persisted user message (spctr-34): the
        # default token carries the user background, so the prefix, typed
        # text and continuation lines all sit on it and the submitted line
        # survives in scrollback exactly once — no separate echo.  NO_COLOR
        # gets a truly style-free session, not an inert style object.
        style=None if no_color else Style.from_dict({"": PROMPT_INPUT_BG}),
        # spctr-112: pad each buffer line with background-styled spaces so
        # every cell of the input row carries the user background, not just
        # the cells holding characters.
        input_processors=input_processors,
        # Newlines only reach the buffer through the explicit Shift+Enter
        # binding; multiline=True is what lets the buffer hold them at all.
        multiline=True,
        key_bindings=_make_key_bindings(),
    )


def _mint_repl_key(name: str, now: datetime | None = None) -> str:
    """Fresh unique REPL session key: ``<name>-repl-<YYYYmmdd-HHMMSS>`` (FR 9).

    Local time, as the listing shows local time.  Uniqueness comes from the
    clock: one mint per REPL start can only collide with another inside the
    same second.
    """
    moment = now if now is not None else datetime.now()
    return f"{name}-repl-{moment.strftime('%Y%m%d-%H%M%S')}"


def _fresh_session_key(name: str) -> str:
    """Key for ``/new`` and ``/load``: unique even within one clock second (FR 15)."""
    return f"{_mint_repl_key(name)}-{uuid4().hex}"


def _turn_end_stamp() -> str:
    """Turn-end wall-clock stamp: ``YYYY-MM-DD HH:MM``, machine-local (spctr-43).

    Same format as the ``/resume`` listing rows (``render_session_listing``);
    the machine's own system timezone decides the offset — no config key, no
    ZoneInfo lookup.  Local-time precedents in this file: ``_mint_repl_key``
    (naive-local) and the listing rows (local).
    """
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")


def _needs_repl_key(session_id: str, name: str) -> bool:
    """True when ``session_id`` is still the constructed default identity.

    Only ``<name>-default`` — the identity ``Agent`` gives a session with no
    explicit ``--session-id`` — is replaced by a unique key.  An explicit
    ``--session-id`` survives start unchanged (FR 9).
    """
    return session_id == f"{name}-default"


async def _import_session(agent: "Agent", messages: list) -> None:
    """Each /load gets a fresh key, even within the same clock second."""
    key = _fresh_session_key(agent.config.agent.name)
    await agent.import_history(messages, session_id=key)


def render_session_listing(
    summaries: list,
    current_session_id: str,
    limit: int = 15,
    page: int = 0,
    snapshot_limit: int | None = None,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Pure listing logic for bare ``/resume`` — no I/O (FR 12, FR 14).

    Args:
        summaries: ``SessionSummary`` rows from ``list_sessions``, newest
            activity first (the store's own order) — the whole snapshot, so
            global indices continue across pages.
        current_session_id: The agent's current key, marked on its row.
        limit: Rows per page.
        page: 0-based page index into the snapshot.
        snapshot_limit: The fetch cap ``list_sessions`` was called with.
            When the snapshot is exactly that long the true total is
            unknown and the window indicator reads ``<cap>+`` (FR 14); None
            leaves the total exact.

    Returns:
        ``(lines, rows)`` — *lines* is a list of ``(markup, style)`` pairs
        (a header naming the visible window and the total as ``1–15 of 23``,
        one row per session as
        ``<idx>  <YYYY-MM-DD HH:MM>  <turns>  <session-id>``, and a footer
        naming the selection syntax plus ``/resume more`` while an earlier
        page is still reachable); *rows* holds each session row as plain
        text for assertions.
    """
    total = len(summaries)
    start = min(page * limit, total)
    visible = summaries[start : start + limit]
    end = start + len(visible)
    count = f"{snapshot_limit}+" if snapshot_limit is not None and total == snapshot_limit else str(total)
    # A larger snapshot sits behind the cap: name /resume more whenever
    # rows remain below the visible window; an earlier page adds back.
    deeper = total > end
    tail = " — /resume more" if deeper else ""
    if page > 0:
        tail += ", /resume back" if deeper else " — /resume back"
    lines: list[tuple[str, str]] = [
        (f"[bold]Sessions {start + 1}–{end} of {count} (newest first):[/bold]", "")
    ]
    rows: list[str] = []
    for offset, summary in enumerate(visible):
        idx = start + offset + 1
        # A naive-local last_activity (the SQLite round-trip) is already this
        # machine's local time; a UTC-aware one (the InMemory store) converts.
        # Either way the row shows local time.
        last = summary.last_activity
        local = last if last.tzinfo is None else last.astimezone(tz=None)
        current = summary.session_id == current_session_id
        mark = "  → current" if current else ""
        style = "" if current else "dim"
        row = (
            f"{idx}  {local.strftime('%Y-%m-%d %H:%M')}  {summary.turn_count}"
            f"  {summary.session_id}{mark}"
        )
        rows.append(row)
        lines.append((f"  {row}", style))
    footer = "[dim]/resume <idx> or /resume <session-id> to take over"
    footer += tail
    lines.append((f"{footer}[/dim]", ""))
    return lines, rows


def resolve_resume_target(
    summaries: list | None, arg: str, limit: int = _RESUME_SNAPSHOT_LIMIT
) -> tuple[str | None, str | None]:
    """Pure selection logic for ``/resume <idx|session-id>`` — no I/O (FR 11, FR 14).

    An all-digits argument is a 1-based index into *summaries* (the snapshot
    the last listing fetched; None when nothing has been listed yet).  The
    index resolves against the whole snapshot, not the visible page, and its
    bound is the snapshot limit the fetch was capped at.  Anything else is an
    exact session id and resolves directly — no listing is needed and none is
    consulted, so an exact key works without a prior bare ``/resume`` and the
    target's archive is read exactly once.

    Returns:
        ``(session_id, error)`` — exactly one is non-None.
    """
    if arg.isdigit():
        listed = summaries or []
        idx = int(arg)
        if not 1 <= idx <= min(len(listed), limit):
            return None, (
                f"No session at index {arg} — {len(listed)} listed. Run /resume."
            )
        return listed[idx - 1].session_id, None
    return arg, None


def render_page_result(
    summaries: list, current_session_id: str, page: int, **render_kwargs
) -> tuple[list[tuple[str, str]], list[str]] | tuple[str, str]:
    """Pure paging decision for ``/resume more`` and ``/resume back`` (FR 14).

    A cached snapshot makes the inputs total, not nullable: an empty
    snapshot IS "no listing cached", and the caller treats the navigation as
    a bare ``/resume`` (fresh fetch, page 1) instead of rendering here.

    Returns:
        Either the rendered listing for the requested page, exactly as
        ``render_session_listing`` returns it (a ``(lines, rows)`` pair),
        or a single ``(markup, style)`` pair: the one-line end notice for a
        ``more`` past the snapshot's end, or the start guard for a ``back``
        before page 1.  A *page* past the last page re-clamps to the last
        page holding rows — what ``back`` needs after a fetch shrink.
    """
    if not summaries:
        raise ValueError("render_page_result needs a cached snapshot; render a fresh listing instead")
    total = len(summaries)
    page_size = render_kwargs.get("limit", _RESUME_LIST_LIMIT)
    # The guards come first, before any windowing: passing a raw negative
    # page to the renderer would slice-wrap to the snapshot's END.
    if page < 0:
        return ("[dim]Start of list.[/dim]", "")
    if page * page_size >= total:
        return ("[dim]No more sessions — end of list.[/dim]", "")
    last_page = -(-total // page_size) - 1
    if page > last_page:
        page = last_page
    return render_session_listing(summaries, current_session_id, page=page, **render_kwargs)


def render_replay_items(history: list) -> list[object]:
    """Pure replay logic for the post-takeover transcript — no I/O (FR 13).

    Args:
        history: The restored ``ResumeResult.history`` (``Message`` rows: a
            user message and an assistant message per archived turn, the
            interrupted-turn marker already appended as the final assistant
            message when the target was cut off).

    Returns:
        Console-ready items, one per message in order: a user message
        becomes one Rich ``Text`` — a bold ``You:`` label followed by the
        message body with markup disabled, so square-bracket tags in what
        the user typed appear verbatim and can never be styled on or raise
        a markup error; an assistant message becomes the ``render_markdown``
        renderable for its text.
    """
    items: list[object] = []
    for message in history:
        text = "".join(
            block.text for block in message.content if isinstance(block, TextBlock)
        )
        if message.role == "user":
            items.append(Text.assemble(("You: ", "bold"), (text, "")))
        else:
            items.append(render_markdown(text))
    return items


def render_takeover_line(
    session_id: str, message_count: int, interrupted: bool, restore_failed: bool
) -> tuple[str, str]:
    """One console line for a completed takeover: key, count, state (FR 11)."""
    state = "restore failed" if restore_failed else ("interrupted turn" if interrupted else "ok")
    return (
        f"[green]Resumed {session_id}[/green] — {message_count} messages restored ({state}).",
        "",
    )


def _handoff_template(name: str) -> str:
    return str(SpctrConfig.model_fields[name].default)


def _format_handoff_duration(duration_s: float) -> str:
    total_seconds = max(0, int(round(duration_s)))
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes}m {seconds}s"


def render_waiting_indicator(
    agent: str,
    sent_at: datetime,
    elapsed_s: float,
    template: str | None = None,
) -> str:
    """The transient line shown while a sent message waits for output."""
    if template is None:
        template = _handoff_template("repl_waiting_indicator")
    return template.format(
        agent=agent,
        time=sent_at.astimezone().strftime("%H:%M"),
        elapsed=f"{max(0, int(elapsed_s))}s",
    )


@dataclass
class _HandoffState:
    """Mutable per-handoff bookkeeping for one running indicator (spctr-59).

    The ``AgentHandoffStart`` event stays a pure signal; this private state
    class holds what the turn loop mutates while the handoff runs
    (spctr-44 finding F2).  Field-parallel with the Zulip interface's copy.
    """

    agent: str
    frame_id: str
    started_at: float
    tool_events: int = 0


def render_handoff_start(
    agent: str, frame_id: str, template: str | None = None
) -> str:
    if template is None:
        template = _handoff_template("repl_handoff_start")
    return template.format(agent=agent, frame_id=frame_id)


def render_handoff_end(
    agent: str,
    status: str,
    duration_s: float,
    template: str | None = None,
) -> str:
    if template is None:
        template = _handoff_template("repl_handoff_end")
    return template.format(
        agent=agent,
        status=status.upper(),
        duration=_format_handoff_duration(duration_s),
    )


def render_handoff_indicator(
    agent: str, frame_id: str, elapsed_s: float, template: str | None = None
) -> str:
    """The persistent streaming-frame line for a running handoff (spctr-44)."""
    if template is None:
        template = _handoff_template("repl_handoff_indicator")
    return template.format(
        agent=agent,
        frame_id=frame_id,
        elapsed=_format_handoff_duration(elapsed_s),
    )


def _active_model_pointer() -> Path | None:
    """Path to the writable active-model pointer file, or None if unset.

    Same env var Discord's /model writes: the config itself is mounted
    read-only, so the pointer file is the only surface that survives a
    restart.
    """
    pointer = os.environ.get("SR2_ACTIVE_MODEL_FILE")
    return Path(pointer) if pointer else None


def render_change_model_command(
    arg: str | None,
    model_names: Iterable[str],
    active_model: str,
    pointer_configured: bool,
) -> tuple[list[tuple[str, str]], str | None]:
    """Pure decision logic for /model — no I/O.

    Mirrors ``interfaces.discord.handler.render_model_command``; the REPL
    renders Rich markup lines instead of Discord markdown, so the two stay
    deliberately separate (the duplication is a dozen lines).

    Args:
        arg: Model name after "/model"; None lists the models.
        model_names: Keys of the configured ``models`` map.
        active_model: The model name currently in force.
        pointer_configured: Whether ``SR2_ACTIVE_MODEL_FILE`` is set, i.e.
            whether a switch can be persisted across restarts.

    Returns:
        ``(lines, selection)`` — *lines* is a list of ``(markup, style)``
        pairs to print, *selection* is the model name the caller should
        persist and apply, or None when nothing should change (a listing,
        an error, or re-selecting the active model).
    """
    names = set(model_names)
    if arg is None:
        lines: list[tuple[str, str]] = [("[bold]Models:[/bold]", "")]
        for name in sorted(names):
            if name == active_model:
                lines.append((f"  [green]• {name}[/green]  ← active", ""))
            else:
                lines.append((f"  {name}", "dim"))
        return lines, None

    if arg not in names:
        available = ", ".join(sorted(names)) or "(none configured)"
        return (
            [(f"[red]Unknown model: {arg}[/red]", ""), (f"Available: {available}", "dim")],
            None,
        )

    if arg == active_model:
        return ([(f"Already using {arg}.", "dim")], None)

    note = (
        "Not persisted — SR2_ACTIVE_MODEL_FILE is unset, so a restart reverts."
        if not pointer_configured
        else "Takes effect on the next message."
    )
    return ([(f"[green]Switched to {arg}.[/green]", ""), (note, "dim")], arg)


# Sentinel returned by _prompt_or_interrupt when the real terminal turns a
# mid-turn Ctrl-C into a KeyboardInterrupt inside the prompt task.
_PROMPT_INTERRUPTED = object()


async def _prompt_or_interrupt(session: "PromptSession"):
    """Await one mid-turn prompt, converting a prompt-delivered Ctrl-C.

    On a real terminal the mid-turn prompt owns the tty in raw mode
    (prompt_toolkit's vt100 input clears ISIG) and converts Ctrl-C into a
    KeyboardInterrupt raised inside this task.  asyncio re-raises
    KeyboardInterrupt out of a task straight into the event loop — which dies
    before any ``except`` in the caller can run (spctr-79) — so the
    conversion must happen here, inside the task: the sentinel lets
    ``_run_turn_with_queue`` cancel the turn through the same path the SIGINT
    handler uses.  EOFError and every other exception propagate unchanged.
    """
    try:
        return await session.prompt_async()
    except KeyboardInterrupt:
        return _PROMPT_INTERRUPTED


class REPLInterface:
    """Interactive terminal REPL backed by prompt_toolkit + Rich."""

    name = "repl"

    def __init__(
        self, console: Console | None = None, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._running = False
        self.console: Console = console or Console(soft_wrap=True)
        # Monotonic clock for the handoff indicator's elapsed time
        # (spctr-44); a test seam, like the Zulip interface's `clock`.
        self._monotonic = clock
        self._session: PromptSession | None = None
        self._stop_event: asyncio.Event | None = None
        # Snapshot fetched by the last /resume listing, so /resume <idx>
        # refers to the listing the operator just looked at and paging never
        # re-fetches (FR 14); /new clears it along with the page.
        self._listing: list = []
        # 0-based page in view within self._listing (FR 14).
        self._listing_page: int = 0
        # spctr-28: in-process FIFO of messages submitted while a turn is
        # active.  Not persisted; drained after each turn completes.
        self._queue: list[str] = []

    # ------------------------------------------------------------------
    # Interface protocol
    # ------------------------------------------------------------------

    async def start(self, agent: "Agent") -> None:
        """Initialize REPL state, mint a unique session key, set run context."""
        self._running = True
        # A REPL run owns its archive key: on the constructed default identity
        # (<name>-default) the run switches to a fresh <name>-repl-<stamp>
        # before its first turn, so this run archives under a key written by
        # exactly one writer and past runs' archives stay untouched (FR 9).
        # An explicit --session-id is kept as-is.
        await self._collision_free_start_key(agent)
        # The REPL's area is the basename of the exact directory the process
        # was launched from — no CLAUDE.md or .git discovery, no ancestor
        # walk. A REPL started in /data/obsidian/topics/harbinger is the
        # "harbinger" area even though /data/obsidian holds CLAUDE.md and a
        # git root. A non-empty SR2_AREA is the only override.
        env_area = os.environ.get("SR2_AREA", "").strip()
        area = env_area or Path.cwd().name
        agent.set_run_context(RunContext(
            interface="repl",
            mode=RunMode.INTERACTIVE,
            source=os.getcwd(),
            area=area,
        ))

    async def stop(self) -> None:
        """Signal the run loop to exit (e.g. from another task)."""
        self._running = False
        if self._stop_event is not None:
            self._stop_event.set()

    async def run(self, agent: "Agent") -> None:
        """Run the interactive REPL loop until quit/EOF."""
        from prompt_toolkit.patch_stdout import patch_stdout

        self._running = True
        self.console.print(
            f"[bold cyan]spctr REPL[/bold cyan] — [bold]{_agent_name(agent)}[/bold]"
            " — type [dim]/help[/dim] for commands, /quit to exit."
        )

        completer = _SlashCompleter(_COMMANDS)
        session = _make_prompt_session(completer)
        self._session = session

        # spctr-112 AC3: route stdout/stderr through prompt_toolkit's
        # patch_stdout so async output printed while the prompt is active
        # is rendered above the prompt instead of corrupting the input row.
        # raw=True (spctr-120): a non-raw proxy funnels every write through
        # Vt100_Output.write(), which replaces each ESC byte with '?' —
        # Rich's styled turn output would render as literal '?[2K' garbage.
        # raw makes the proxy use write_raw, preserving the escape sequences.
        with patch_stdout(raw=True):
            while self._running:
                # spctr-28 FR3: show the queue one-liner at the prompt when
                # non-empty; an empty queue renders nothing.
                if self._queue and self._queue_enabled(agent):
                    self.console.print(self._queue_status_line(agent))

                # prompt_async is a real coroutine — await it directly so the event
                # loop stays free and stop() can interrupt between turns.  (Do NOT
                # wrap in asyncio.to_thread: that would freeze Ctrl-C handling.)
                try:
                    text = await session.prompt_async()
                except EOFError:
                    break
                except KeyboardInterrupt:
                    # Ctrl-C at the prompt only abandons the half-typed input;
                    # /quit or Ctrl-D exits.  (prompt_toolkit consumes Ctrl-C as
                    # a key while prompting, so no SIGINT reaches the loop here.)
                    self.console.print("[dim]^C[/dim]")
                    continue

                if not text or not text.strip():
                    continue
                stripped = text.strip()

                if stripped.startswith("/"):
                    parts = stripped.split(None, 1)
                    cmd = parts[0].lower()
                    arg = parts[1].strip() if len(parts) > 1 else None
                    await self._handle_command(agent, cmd, arg)
                    if not self._running:
                        break
                else:
                    # No echo: the styled prompt_toolkit input line itself is the
                    # persisted user message (spctr-34) — printing one here would
                    # duplicate it.  Agent output lands after it via _run_turn.
                    if self._queue_enabled(agent):
                        await self._run_turn_with_queue(agent, text, session)
                    else:
                        await self._run_turn(agent, text)

            self.console.print("[dim]Bye.[/dim]")

    # ------------------------------------------------------------------
    # Message queue (spctr-28)
    # ------------------------------------------------------------------

    def _queue_enabled(self, agent: "Agent") -> bool:
        """True when the REPL message queue is switched on in config."""
        config = getattr(agent, "config", None)
        return bool(getattr(config, "repl_queue_enabled", True))

    def _queue_preview(self, agent: "Agent", text: str) -> str:
        """Preview a queued message using the configured length limit."""
        return _queue_preview(text, agent.config.repl_queue_preview_len)

    def _enqueue(self, agent: "Agent", text: str) -> None:
        """Capture a mid-turn submission into the FIFO and print the notice."""
        self._queue.append(text)
        config = agent.config
        self.console.print(
            f"[dim]{config.repl_queue_notice.format(count=len(self._queue), preview=self._queue_preview(agent, text))}[/dim]"
        )

    def _queue_status_line(self, agent: "Agent") -> str:
        """One-line prompt status: count + oldest message's preview."""
        config = agent.config
        return config.repl_queue_status.format(
            count=len(self._queue), preview=self._queue_preview(agent, self._queue[0])
        )

    async def _run_turn_with_queue(
        self, agent: "Agent", text: str, session: "PromptSession"
    ) -> None:
        """Run one turn while racing a mid-turn prompt for queued input.

        prompt_toolkit owns the keyboard only while prompting, so during an
        active turn we run a prompt task alongside the turn task.  A line
        submitted before the turn finishes is captured into the FIFO (FR1);
        a slash command is reported unavailable (FR6).  When the turn ends,
        the pending prompt is cancelled and the queue drains FIFO through
        the normal ``_run_turn`` path (FR2).
        """
        turn_task = asyncio.create_task(self._run_turn(agent, text))
        eof_requested = False

        while not turn_task.done():
            # The wrapper (spctr-79) converts a prompt-delivered Ctrl-C into
            # the sentinel inside the task, so it can never escape into the
            # event loop and kill the process.
            prompt_task = asyncio.create_task(_prompt_or_interrupt(session))
            done, _pending = await asyncio.wait(
                {turn_task, prompt_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if prompt_task in done:
                # The user submitted something while the turn was active.
                try:
                    submitted = prompt_task.result()
                except EOFError:
                    # Ctrl-D mid-turn: let the active turn finish, then exit.
                    eof_requested = True
                    break
                except KeyboardInterrupt:
                    # Defensive fallback for an interrupt delivered outside
                    # the wrapped prompt task (e.g. a raw session coroutine):
                    # stop the turn exactly as the sentinel path does.
                    # Unreachable while the mid-turn prompt goes through
                    # _prompt_or_interrupt.
                    self.console.print("[dim]^C[/dim]")
                    turn_task.cancel()
                    break

                if submitted is _PROMPT_INTERRUPTED:
                    # Ctrl-C mid-turn: the prompt task converted it to the
                    # sentinel.  Fall through to the shared turn cancellation
                    # below (which prints "Turn stopped." and commits partial
                    # text), then the FIFO drain still runs any queued
                    # messages — the queue is never lost (spctr-79).
                    self.console.print("[dim]^C[/dim]")
                    break

                if not submitted or not submitted.strip():
                    continue
                stripped = submitted.strip()
                if stripped.startswith("/"):
                    # FR6: slash commands are never queued mid-turn.
                    self.console.print(
                        f"[yellow]{agent.config.repl_queue_unavailable}[/yellow]"
                    )
                else:
                    self._enqueue(agent, submitted)
                continue

            # The turn finished first: cancel the pending prompt so the
            # main loop can re-prompt cleanly.
            prompt_task.cancel()
            try:
                await prompt_task
            except asyncio.CancelledError:
                pass
            break

        if not turn_task.done():
            # Interrupt or EOF mid-turn: cancel the turn, then honour it.
            turn_task.cancel()
        await turn_task

        # FR2: drain the queue FIFO, each as a full sequential turn through
        # the normal path, with no prompt gap between them.  This runs even
        # when EOF was requested mid-turn — a queued message is never lost
        # silently (FR4).
        while self._queue and self._running:
            next_text = self._queue.pop(0)
            # Match current-main turn behavior: prompt_toolkit's submitted
            # input row is the user message; do not add a separate You: echo.
            await self._run_turn(agent, next_text)

        if eof_requested:
            self._running = False
            return

    # ------------------------------------------------------------------
    # Cancellable turn
    # ------------------------------------------------------------------

    async def _run_turn(self, agent: "Agent", text: str) -> None:
        """Run one streamed turn as a task cancellable with Ctrl-C.

        prompt_toolkit only owns the keyboard while prompting, so there is
        no way to type a /stop command mid-turn.  While the prompt is idle
        the terminal sends Ctrl-C as SIGINT instead, which is handled here:
        the first press cancels the agent turn and returns to the prompt; a
        second press restores Python's default Ctrl-C handling and re-raises,
        tearing the process down — the escape hatch for a wedged tool call.

        ``loop.add_signal_handler`` is POSIX-only.  Where it is unavailable
        (Windows), the handler install is skipped and a KeyboardInterrupt
        escaping the await still cancels the turn; if it escapes the loop
        entirely, Ctrl-C behaves as it always did there: hard exit.
        """
        # Skill-file freshness (spc-1151): the seam Runtime.apply_config
        # already provides for per-message rescans (spc-110) only fires where
        # an interface calls apply_config, and the repl historically called
        # it just for /model — so a long-lived session served skill content
        # as of bootstrap. Handing the agent its UNCHANGED config before the
        # turn runs the rescan and nothing else: every other branch of
        # apply_config is gated on an observed change, and a failed rescan
        # keeps the last-good catalog and returns normally, so a turn can
        # neither crash nor block on it. An unchanged filesystem costs one
        # stat pass and no log output.
        try:
            agent.apply_config(agent.config)
        except Exception:  # noqa: BLE001 — freshness is best-effort; never eat a turn
            pass

        turn = asyncio.create_task(self._stream_turn(agent, text))
        loop = asyncio.get_running_loop()
        previous_handler = signal.getsignal(signal.SIGINT)
        stop_requested = False

        def _on_sigint() -> None:
            nonlocal stop_requested
            active_handoff = getattr(agent._session, "active_handoff", None)
            if isinstance(active_handoff, HandoffHandle):
                # Ctrl-C cancels only the active handoff (dec: dec-357).
                active_handoff.cancel()
                message = agent.config.repl_handoff_stop.format(
                    agent=active_handoff.agent
                )
                self.console.print(f"[yellow]{message}[/yellow]")
                return
            if stop_requested:
                # Second press: force quit.  Restore the default interrupt
                # handler *before* re-raising so asyncio.run still cancels
                # and drains pending tasks instead of dying on SIG_DFL.
                signal.signal(signal.SIGINT, signal.default_int_handler)
                signal.raise_signal(signal.SIGINT)
                return
            stop_requested = True
            self.console.print(
                "[yellow]⏹ Stopping turn…[/yellow] "
                "[dim](Ctrl-C again to force quit)[/dim]"
            )
            turn.cancel()

        installed = False
        try:
            loop.add_signal_handler(signal.SIGINT, _on_sigint)
            installed = True
        except (NotImplementedError, RuntimeError, ValueError):
            pass

        try:
            await turn
        except asyncio.CancelledError:
            # _stream_turn already committed the partial text.
            self.console.print("[yellow]Turn stopped.[/yellow]")
        except KeyboardInterrupt:
            # Fallback for when the loop signal handler could not be
            # installed and the interrupt landed in this coroutine instead.
            if not turn.done():
                turn.cancel()
                try:
                    await turn
                except (asyncio.CancelledError, KeyboardInterrupt):
                    pass
            self.console.print("[yellow]Turn stopped.[/yellow]")
        finally:
            if installed:
                loop.remove_signal_handler(signal.SIGINT)
                # remove_signal_handler restores SIG_DFL; put back whatever
                # disposition the process had before the turn (normally
                # Python's default KeyboardInterrupt handler).
                signal.signal(signal.SIGINT, previous_handler)

    # ------------------------------------------------------------------
    # Streaming turn
    # ------------------------------------------------------------------

    async def _stream_turn(self, agent: "Agent", text: str) -> None:
        """Consume one agent.stream_message() and render events to the console.

        Rendering model — every byte the model produces reaches scrollback
        exactly once, as Markdown:

        - Text and thinking deltas stream into a transient Rich ``Live``
          region, cropped to a tail that always fits on screen (see
          ``_tail_rows``).  That region is scratch: it is erased, never
          committed.
        - A turn can span several LLM roundtrips (narration -> tool -> answer).
          Each round's text is flushed to scrollback as Markdown at the moment
          the round ends — when its first tool call starts, or when the stream
          finishes — so interim narration is preserved in reading order
          instead of being discarded or re-printed.
        - Tool calls show as status lines between the committed rounds.
        """
        self._running = True  # keep loop alive during turn

        thinking_acc: list[str] = []
        text_acc: list[str] = []
        total_tool_calls = 0
        stream_exc: Exception | None = None
        committed_any = False
        # spctr-44: the running handoff while one is active (AC1).  Set on
        # AgentHandoffStart from the event and cleared on AgentHandoffEnd, so
        # an ordinary turn never sees it and renders byte-identically (AC3).
        # spctr-59 F2: private state, never the event object itself.
        handoff: _HandoffState | None = None
        waiting = {
            "sent_at": datetime.now().astimezone(),
            "started_at": self._monotonic(),
            "active": True,
        }

        from rich.live import Live

        def _waiting_indicator() -> str:
            config = getattr(agent, "config", None)
            template = getattr(config, "repl_waiting_indicator", None)
            # Lightweight test doubles may not model the new config field;
            # real SpctrConfig values are always strings.
            if not isinstance(template, str):
                template = None
            return render_waiting_indicator(
                _agent_name(agent),
                waiting["sent_at"],
                self._monotonic() - waiting["started_at"],
                template,
            )

        def _handoff_indicator() -> str:
            """The running handoff's line, elapsed computed at draw time."""
            return render_handoff_indicator(
                handoff.agent,
                handoff.frame_id,
                self._monotonic() - handoff.started_at,
                agent.config.repl_handoff_indicator,
            )

        def _frame() -> Text:
            """The live scratch frame: handoff indicator + thinking + text.

            Two rows of headroom below the cap keep the frame strictly shorter
            than the terminal even as the prompt and status lines move around,
            so Rich's erase walk can always reach every row it drew.
            """
            size = self.console.size
            width = size.width
            max_rows = max(3, size.height - 4)

            out = Text()
            # One transient line from submission until the first agent output
            # (spctr-156).  It shares the existing transient Live frame, so
            # its erase leaves no scrollback copy and no refresh rate changes.
            if waiting["active"]:
                out.append(_waiting_indicator(), style="dim")
                out.append("\n")
            # The persistent running-handoff line stays at the top of the
            # frame so the running agent is visible at any moment (spctr-44).
            if handoff is not None:
                out.append(_handoff_indicator(), style="yellow")
                out.append("\n")

            body = _tail_rows("".join(text_acc), width, max_rows) if text_acc else ""
            remaining = max_rows - _rows(body, width) if body else max_rows

            if thinking_acc and remaining > 1:
                head = _tail_rows("".join(thinking_acc), width, remaining - 1)
                if head:
                    out.append(head, style="dim italic")
                    out.append("\n")
            if body:
                out.append(body)
            return out

        def _commit(live: "Live") -> None:
            """Flush the round's accumulated text to scrollback as Markdown.

            The live region is emptied *first* so the console.print below draws
            into a cleared area — Rich erases the previous frame, prints the
            committed Markdown above, then redraws the (now empty) frame.
            """
            nonlocal committed_any
            body = "".join(text_acc)
            text_acc.clear()
            thinking_acc.clear()
            live.update(_frame())
            if body.strip():
                no_color = _no_color()
                # The agent background (spctr-29, FR2) goes on the print, not
                # the renderable, so it stays out of the streaming frame and
                # vanishes with NO_COLOR, which strips backgrounds.
                self.console.print(
                    render_markdown(body),
                    highlight=not no_color,
                    soft_wrap=True,
                    style=None if no_color else AGENT_MSG_STYLE,
                )
                committed_any = True

        # transient=True: the scratch frame erases itself on exit.  Combined
        # with the row cap in _frame() that erase is always complete, which is
        # what keeps the streamed (unparsed) copy out of scrollback.
        # No refresh_per_second override (obsidian-aqj6): spctr-44's 1000 fps
        # background refresh thread raced Live.stop()'s erase sequence and
        # intermittently leaked the scratch frame into scrollback (the AC5
        # guard failed 2/3 batch runs at the merged head; green at the
        # default 4/s everywhere).  The indicator still redraws promptly —
        # the handoff-event path below calls live.refresh() synchronously on
        # the event thread, which is exactly the promptness spctr-44 wanted,
        # with no background thread racing the erase.
        # spctr-128: a terminal resize mid-turn leaves the live frame erased
        # against stale geometry — Rich's erase walk clears exactly the rows
        # of the last render from wherever the cursor now sits, and the next
        # redraw waits for the next delta or the 4 fps refresh thread, so the
        # old frame's leftovers (duplicated status bar, stray fragments) sit
        # on screen.  prompt_toolkit owns SIGWINCH only while its prompt is
        # active — never mid-turn — so the handler is installed here for the
        # Live's lifetime: re-crop the frame to the fresh size and erase +
        # redraw synchronously.  Re-cropping is the point: the row cap is
        # baked into the queued Text at update time, and re-rendering that
        # stale Text at a smaller terminal wraps it taller than the new cap,
        # which is exactly the erase-totality breach the cap exists to
        # prevent.  POSIX-only like the SIGINT install in _run_turn; where
        # the loop refuses the handler, the 4 fps refresh thread stays the
        # only redraw path and behaviour is unchanged.
        def _on_winch() -> None:
            live.update(_frame())
            live.refresh()

        with Live(
            _frame(),
            console=self.console,
            transient=True,
            get_renderable=_frame,
        ) as live:
            loop = asyncio.get_running_loop()
            previous_winch = signal.getsignal(signal.SIGWINCH)
            winch_installed = False
            try:
                loop.add_signal_handler(signal.SIGWINCH, _on_winch)
                winch_installed = True
            except (NotImplementedError, RuntimeError, ValueError):
                pass
            try:
                async for ev in agent.stream_message(text):
                    # The first output event replaces the waiting line before
                    # anything from the turn is drawn (spctr-156 AC2).
                    waiting["active"] = False
                    if isinstance(ev, AgentHandoffStart):
                        _commit(live)
                        self.console.print(render_handoff_start(
                            ev.agent,
                            ev.frame_id,
                            agent.config.repl_handoff_start,
                        ))
                        # Keep the frame showing who is running while the
                        # handoff lasts (spctr-44, AC1).  `started_at` is the
                        # event arrival on the same monotonic clock the
                        # indicator reads, held on a private _HandoffState so
                        # the event stays an unmutated signal (spctr-59 F2);
                        # HandoffHandle.started stays untouched (FR 7).
                        handoff = _HandoffState(
                            agent=ev.agent,
                            frame_id=ev.frame_id,
                            started_at=self._monotonic(),
                        )
                        # Re-render on each forwarded foreign event so the
                        # indicator's elapsed time visibly advances during a
                        # long handoff; caller events (frame_id None) render
                        # as they always did.  The synchronous refresh keeps
                        # spctr-44's promptness without the 1000 fps refresh
                        # thread (obsidian-aqj6).
                        if ev.frame_id is not None:
                            live.update(_frame())
                            live.refresh()
                    elif isinstance(ev, AgentHandoffEnd):
                        # The indicator leaves the frame before the return
                        # line prints (AC1).
                        handoff = None
                        live.update(_frame())
                        _commit(live)
                        self.console.print(render_handoff_end(
                            ev.agent,
                            ev.status,
                            ev.duration_s,
                            agent.config.repl_handoff_end,
                        ))
                    elif isinstance(ev, AgentTextDelta):
                        text_acc.append(ev.text)
                        live.update(_frame())
                    elif isinstance(ev, AgentThinkingDelta):
                        thinking_acc.append(ev.text)
                        live.update(_frame())
                    elif isinstance(ev, AgentToolStart):
                        # The round is over: its text is the narration that led
                        # to this call, so commit it above the status line.
                        _commit(live)
                        # Forwarded foreign event during a handoff: redraw the
                        # indicator synchronously (obsidian-aqj6 — no refresh
                        # thread to do it for us).
                        if handoff is not None and ev.frame_id is not None:
                            live.update(_frame())
                            live.refresh()
                        input_preview = ""
                        if ev.input:
                            input_preview = f"({str(ev.input)[:60]})"
                        self.console.print(f"[dim]⚙ {ev.name}{input_preview}[/dim]")
                    elif isinstance(ev, AgentToolResult):
                        if ev.is_error:
                            self.console.print(f"[red]✗ {ev.name} failed[/red]")
                        else:
                            self.console.print(f"[green]✓ {ev.name} done[/green]")
                        if handoff is not None and ev.frame_id is not None:
                            live.update(_frame())
                            live.refresh()
                    elif isinstance(ev, AgentDone):
                        total_tool_calls = ev.tool_calls_executed
            except asyncio.CancelledError:
                # Ctrl-C stopped this turn (see _run_turn): commit whatever
                # already streamed so scrollback keeps the partial answer,
                # then unwind.
                waiting["active"] = False
                _commit(live)
                raise
            except Exception as exc:
                stream_exc = exc
                if waiting["active"]:
                    waiting["active"] = False
                    live.update(_frame())
                    live.refresh()
                self.console.print(f"[red]Stream error: {exc}[/red]")
            finally:
                waiting["active"] = False
                # Remove before the final commit so a resize landing between
                # the last frame erase and the footer print cannot redraw a
                # frame that is about to be erased anyway.
                if winch_installed:
                    loop.remove_signal_handler(signal.SIGWINCH)
                    signal.signal(signal.SIGWINCH, previous_winch)

            # Whatever the last round produced — including a partial round cut
            # short by the error above — is committed here, inside the Live so
            # the scratch frame is cleared before the Markdown lands.
            had_thinking = bool(thinking_acc)
            _commit(live)

        if not committed_any and not had_thinking and stream_exc is None:
            self.console.print("[dim](no response)[/dim]")

        if stream_exc is not None:
            self.console.print(f"[red]Turn failed: {stream_exc}[/red]")
        else:
            session_id = getattr(agent, "session_id", "unknown")
            msg_count = len(getattr(agent, "history", []))
            est_tokens = estimate_history_stats(getattr(agent, "history", [])).tokens
            self.console.print(
                f"[dim]— {_agent_name(agent)}"
                f" · session {session_id[:8]} · {msg_count} msgs · {total_tool_calls} tools"
                f" · ~{est_tokens} tok est. · ended {_turn_end_stamp()} —[/dim]"
            )

    # ------------------------------------------------------------------
    # Slash command handlers
    # ------------------------------------------------------------------

    async def _handle_command(self, agent: "Agent", cmd: str, arg: str | None) -> None:
        """Route slash commands to their handlers."""
        handlers = {
            "/quit": self._cmd_quit,
            "/exit": self._cmd_exit,
            "/new": lambda a: self._cmd_reset(agent),
            "/help": lambda a: self._cmd_help(agent, a),
            "/tools": lambda a: self._cmd_tools(agent),
            "/history": lambda a: self._cmd_history(agent),
            "/context": lambda a: self._cmd_context(agent),
            "/save": lambda a: self._cmd_save(agent, arg),
            "/load": lambda a: self._cmd_load(agent, arg),
            "/resume": lambda a: self._cmd_resume(agent, arg),
            "/model": lambda a: self._cmd_change_model(agent, arg),
            "/queue": lambda a: self._cmd_queue(agent, arg),
        }
        handler = handlers.get(cmd)
        if handler is None:
            self.console.print(f"[red]Unknown command: {cmd}[/red]")
            return
        await handler(arg)

    async def _cmd_quit(self, _arg: str | None) -> None:
        self._running = False

    async def _cmd_exit(self, _arg: str | None) -> None:
        self._running = False

    async def _cmd_queue(self, agent: "Agent", arg: str | None) -> None:
        """Handle /queue — list queued messages, or /queue clear to empty."""
        config = agent.config
        if not self._queue_enabled(agent):
            self.console.print(f"[dim]{config.repl_queue_disabled}[/dim]")
            return
        if arg and arg.strip().lower() == "clear":
            count = len(self._queue)
            self._queue.clear()
            self.console.print(
                f"[yellow]{config.repl_queue_cleared.format(count=count)}[/yellow]"
            )
            return
        if not self._queue:
            self.console.print(f"[dim]{config.repl_queue_empty}[/dim]")
            return
        self.console.print(
            f"[bold]{config.repl_queue_list_header.format(count=len(self._queue))}[/bold]"
        )
        for index, item in enumerate(self._queue, start=1):
            self.console.print(
                config.repl_queue_list_item.format(
                    index=index, preview=self._queue_preview(agent, item)
                )
            )

    async def _cmd_reset(self, agent: "Agent") -> None:
        # Whatever key is in force (minted, --session-id or taken over by
        # /resume), /new moves to one no other session can hold — never the
        # shared <name>-default — and the old key's archive stays untouched
        # (FR 15).
        config = getattr(agent, "config", None)
        name = getattr(getattr(config, "agent", None), "name", None)
        if isinstance(name, str) and name:
            agent.new_session(_fresh_session_key(name))
        else:
            agent.new_session()
        self._listing = []
        self._listing_page = 0
        self.console.print("[green]New session started[/green]")

    async def _cmd_help(self, agent: "Agent", _arg: str | None) -> None:
        config = agent.config
        for line in _HELP.splitlines():
            self.console.print(
                line.format(
                    repl_queue_help=config.repl_queue_help,
                    repl_queue_clear_help=config.repl_queue_clear_help,
                )
            )

    async def _cmd_tools(self, agent: "Agent") -> None:
        names = agent.registry.list_names()
        self.console.print(f"Available tools: {', '.join(names)}")

    async def _cmd_history(self, agent: "Agent") -> None:
        summary = format_history_summary(agent.history)
        for line in summary.splitlines():
            self.console.print(line)

    async def _cmd_context(self, agent: "Agent", _arg: str | None = None) -> None:
        """Handle /context — estimated context size for the current session.

        Read-only.  The token figure is CharacterTokenCounter over
        ``agent.history`` (see ``estimate_history_stats``), not LLM-reported
        usage; extra arguments are ignored.
        """
        session_id = getattr(agent, "session_id", "unknown")
        stats = estimate_history_stats(agent.history)
        self.console.print(
            f"{_agent_name(agent)}"
            f" · Session {session_id[:8]} · {stats.messages} msgs · ~{stats.tokens} tokens est."
        )
        if stats.messages > 0:
            by_role = " · ".join(
                f"{role} ~{tokens}"
                for role, tokens in sorted(
                    stats.by_role.items(), key=lambda item: (-item[1], item[0])
                )
            )
            self.console.print(f"By role: {by_role}")

    # ------------------------------------------------------------------
    # Session identity and /resume
    # ------------------------------------------------------------------

    def _next_key(self, agent: "Agent") -> str | None:
        """Unique key this agent should move to, or None to keep its own.

        Only the constructed default identity (<name>-default) is replaced:
        an explicit --session-id is the operator's own choice and survives
        untouched (FR 9).
        """
        config = getattr(agent, "config", None)
        name = getattr(getattr(config, "agent", None), "name", None)
        if not name:
            return None
        session_id = getattr(agent, "session_id", "")
        if not _needs_repl_key(session_id, name):
            return None
        return _mint_repl_key(name)

    async def _collision_free_start_key(self, agent: "Agent") -> None:
        """Switch an agent still on its constructed identity to a unique key.

        Sub-second restarts collide on the stamp, so the fresh mint is checked
        against the archive (the contract is async; this runs inside
        ``start()``) and moves to the next second while the collision holds.
        """
        key = self._next_key(agent)
        if key is None:
            return
        store = getattr(agent, "provenance_store", None)
        if store is not None:
            try:
                archived = {
                    s.session_id
                    for s in await self._list_sessions(store, _RESUME_LIST_LIMIT)
                }
                while key in archived:
                    key = _mint_repl_key(agent.config.agent.name)
            except Exception as exc:
                logger.warning("Key-collision probe skipped, store unreadable: %s", exc)
        # The setter swaps in a fresh Session under the new identity.
        # Its archive (none: the key was just minted) stays untouched.
        agent.session_id = key

    async def _list_sessions(self, store, limit: int) -> list:
        """Fetch archived-session summaries through the store contract (FR 10)."""
        from sr2.pipeline.provenance import TURN_ARCHIVE_LAYER

        return await store.list_sessions(TURN_ARCHIVE_LAYER, limit)

    async def _cmd_resume(self, agent: "Agent", arg: str | None) -> None:
        """Handle /resume — list archived sessions, page, or take one over.

        Bare: fetch one listing snapshot (up to ``_RESUME_SNAPSHOT_LIMIT``
        sessions, newest first) and show page 1 — 15 rows under a window
        indicator naming the total, the current key marked.  ``more`` and
        ``back`` page through that cached snapshot without re-fetching, so
        indices stay stable while other processes archive new sessions; with
        nothing cached either behaves as a bare ``/resume``.  ``<idx>``
        selects against the whole snapshot, ``<session-id>`` selects by exact
        key without a prior listing.  A takeover restores the target's
        resumable history (interrupted marker and rewinds included — the
        increment-1 reconstruction), adopts the key as this agent's identity,
        and reads archive continuation for the adopted Session off the
        archive, so the next turn continues the target's turn numbering and
        this run's previous key receives no further entries (FR 11).
        """
        store = getattr(agent, "provenance_store", None)
        if store is None:
            self.console.print(
                "[red]No provenance store configured — cannot list or resume sessions.[/red]"
            )
            return

        # Navigation words first: they are never session-id lookups, even
        # when the store keys a session "more" (FR 14).
        if arg in _RESUME_NAV:
            if self._listing:
                # Ask for the neighbouring page; the pure helper renders it,
                # or answers a one-line notice for a step off either end
                # (the page in view then stays put).
                step = 1 if arg == "more" else -1
                page = self._listing_page + step
                result = render_page_result(
                    self._listing,
                    getattr(agent, "session_id", ""),
                    page,
                    limit=_RESUME_LIST_LIMIT,
                    snapshot_limit=_RESUME_SNAPSHOT_LIMIT,
                )
                # render_page_result returns render_session_listing's
                # (lines, rows) pair on a rendering, or a single
                # (markup, style) pair of strings for an end/start notice:
                # two elements whose first is a list means lines/rows.
                if len(result) == 2 and isinstance(result[0], list):
                    rendered, _plain_rows = result
                    self._listing_page = page
                    for markup, style in rendered:
                        self.console.print(markup, style=style or None)
                    return
                self.console.print(*result)
                return
            arg = None  # nothing cached: navigate means fetch fresh, page 1

        if arg:
            # The indexed form resolves against the shared snapshot cache —
            # the rows /resume last fetched, the whole snapshot, not the
            # visible page.  With nothing listed yet it fetches once (an
            # index implies the list the operator expects to pick from) and
            # stores it as the shared snapshot.  An exact session id needs no
            # listing at all; its archive read is the single store access of
            # the takeover.
            listing = self._listing
            if listing and arg.isdigit():
                summaries = listing
            else:
                try:
                    summaries = await self._list_sessions(store, _RESUME_SNAPSHOT_LIMIT)
                except Exception as exc:
                    self.console.print(f"[red]Could not list archived sessions: {exc}[/red]")
                    return
                if arg.isdigit():
                    self._listing = list(summaries)
                    self._listing_page = 0
            session_id, error = resolve_resume_target(
                summaries, arg, _RESUME_SNAPSHOT_LIMIT
            )
            if error is not None:
                self.console.print(f"[red]{error}[/red]")
                return
            await self._takeover(agent, store, session_id)
            return

        try:
            summaries = await self._list_sessions(store, _RESUME_SNAPSHOT_LIMIT)
        except Exception as exc:
            self.console.print(f"[red]Could not list archived sessions: {exc}[/red]")
            return
        if not summaries:
            self._listing = []
            self._listing_page = 0
            self.console.print("[dim]No archived sessions found.[/dim]")
            return
        self._listing = list(summaries)
        self._listing_page = 0
        lines, _rows = render_session_listing(
            summaries,
            getattr(agent, "session_id", ""),
            _RESUME_LIST_LIMIT,
            snapshot_limit=_RESUME_SNAPSHOT_LIMIT,
        )
        for markup, style in lines:
            self.console.print(markup, style=style or None)

    async def _takeover(self, agent: "Agent", store, session_id: str) -> None:
        """Adopt the key only once SR2 has loaded a nonempty archive."""
        try:
            result = await agent.restore_history(session_id)
        except Exception:  # defensive: surface a read failure, no switch
            self.console.print(f"[red]Could not restore {session_id}.[/red]")
            return
        if result.failed:
            self.console.print(
                f"[red]Could not read the archive for {session_id}[/red] "
                "[dim](restore failed, empty history) — no switch.[/dim]"
            )
            return
        if not result.messages:
            self.console.print(f"[red]No archived conversation for {session_id}.[/red]")
            return
        self._listing = []
        markup, style = render_takeover_line(
            session_id,
            result.messages,
            interrupted=result.interrupted,
            restore_failed=result.failed,
        )
        self.console.print(markup, style=style or None)
        # FR 13: the transcript the terminal lost on restart, replayed below
        # the takeover line.  Presentation only — every item comes from the
        # conversation SR2 just loaded; the interrupted-turn marker needs no
        # special case because it is that history's final assistant message.
        for item in render_replay_items(agent.history):
            self.console.print(item)

    async def _cmd_save(self, agent: "Agent", arg: str | None) -> None:
        path = Path(arg) if arg else default_save_path()
        save_session(agent.history, path)
        self.console.print(f"[green]Session saved to {path}[/green]")

    async def _cmd_load(self, agent: "Agent", arg: str | None) -> None:
        if not arg:
            self.console.print("[red]Usage: /load <path>[/red]")
            return
        path = Path(arg)
        if not path.exists():
            self.console.print(f"[red]Error: file not found: {path}[/red]")
            return
        try:
            messages = load_session(path)
            await _import_session(agent, messages)
            self.console.print(f"[green]Session loaded from {path} ({len(messages)} messages)[/green]")
        except Exception as e:
            self.console.print(f"[red]Error loading session: {e}[/red]")

    async def _cmd_change_model(self, agent: "Agent", arg: str | None) -> None:
        """Handle /model — list models or switch the active one.

        Terminal counterpart of Discord's /model (spc-956).  A switch is
        applied in-process through ``agent.apply_config`` — the Runtime
        re-seats the LLM via ``LiveLLM.retarget`` — and persisted, when
        possible, by writing the pointer file *first*: a failed write aborts
        the switch so the pointer and the in-process model never diverge.
        """
        config = getattr(agent, "config", None)
        models = getattr(config, "models", None)
        if not models:
            self.console.print("[red]No models are configured.[/red]")
            return

        pointer = _active_model_pointer()
        lines, selection = render_change_model_command(
            arg, set(models), getattr(config, "active_model", ""), pointer is not None
        )
        if selection is None:
            # A listing, an error, or a no-op: print and stop.
            for markup, style in lines:
                self.console.print(markup, style=style or None)
            return

        if pointer is not None:
            # Persist first: a failed write must leave the in-process model
            # untouched, so the pointer and the running session never diverge.
            try:
                pointer.write_text(f"{selection}\n")
            except OSError as exc:
                self.console.print(
                    f"[red]Could not persist the switch: {exc}[/red] "
                    "[dim]Active model unchanged.[/dim]"
                )
                return

        new_config = config.model_copy(update={"active_model": selection})
        try:
            agent.apply_config(new_config)
        except Exception as exc:
            self.console.print(f"[red]Could not apply the switch: {exc}[/red]")
            return
        for markup, style in lines:
            self.console.print(markup, style=style or None)


__all__ = ["REPLInterface", "render_markdown"]

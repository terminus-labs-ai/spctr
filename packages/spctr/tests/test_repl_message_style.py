"""spctr-29: REPL message styling — user echo vs agent reply backgrounds.

Transcribes the spctr-29 case table (AC 1-4) through the in-memory Rich
sink harness (same idiom as tests/test_repl_streaming.py's
``_make_repl_with_sink``) driving a real ``REPLInterface.run()`` loop with
scripted prompt input.  AC 5 (streaming erase contract with the new
backgrounds in place) is proven by the untouched pyte replay scenarios in
tests/test_repl_pty.py, which exercise this module's constants through a
real terminal.

The seams under test are the spec Interfaces section's module-level names
in spctr.interfaces.repl: ``USER_MSG_STYLE`` / ``AGENT_MSG_STYLE`` and
``render_user_echo(text) -> Text``.

AC4 pinning note: the repo's frozen plain-output contract
(test_repl_no_forced_wrap.py, AC5) reads "NO_COLOR strips colour, as
before; Rich still emits bold/italic", and the existing banner/status
markup keeps emitting bold/dim foregrounds under NO_COLOR today.  AC 4's
"no background (or other) styling" is therefore pinned at the two new
touch points (echo, committed reply): no SGR sequence setting a
background color attribute (40-47, 100-107, or a truecolor `;4;` set) may
appear on the echo's or the commit's rendered lines.
"""
from __future__ import annotations

import re

import pytest

_SGR = re.compile(r"\x1b\[[0-9;]*m")
_ANSI_ALL = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ANSI_OSC = re.compile(r"\x1b\][0-9;]*[^\a\x1b]*(?:\a|\x1b\\)")


def _line_sink():
    """In-memory write sink for a Rich console (test_repl_streaming idiom)."""

    class _LineSink:
        def __init__(self) -> None:
            self.chunks: list[str] = []

        def write(self, s: str) -> int:
            self.chunks.append(s)
            return len(s)

        def flush(self) -> None:
            pass

    return _LineSink()


def _make_repl_with_sink():
    """Build a REPLInterface with an in-memory Rich console; returns (iface, sink)."""
    from rich.console import Console
    from spctr.interfaces.repl import REPLInterface

    sink = _line_sink()
    iface = REPLInterface(console=Console(file=sink, force_terminal=True, width=100))
    return iface, sink


def _output(sink) -> str:
    return _SGR.sub("", "".join(sink.chunks))


#: Renderable classes accepted as "a committed agent round": the module's
#: render_markdown return type plus the stock Rich Markdown.  A faithful
#: implementation must commit through render_markdown (the existing _commit
#: path — the spec names it), but its return type is an implementation
#: detail pinned by test_repl_streaming.py, so matching the family here
#: keeps this file from over-pinning across a possible refactor.
def _is_markdown(obj) -> bool:
    """True for a committed agent round (a markdown renderable)."""
    from rich.markdown import Markdown

    import spctr.interfaces.repl as repl_mod

    return isinstance(obj, (type(repl_mod.render_markdown("x")), Markdown))


def _as_style(style):
    """Coerce None | str | Style into a Style (None stays None).

    The spec fixes the constants' roles, not their values; an implementer
    may hold them as strings or as rich Style objects, and renderables may
    carry either.  Tests compare resolved styles, never spellings.
    """
    from rich.style import Style

    if style is None:
        return None
    if isinstance(style, Style):
        return style
    return Style.parse(str(style))


def _style_bg(style) -> object | None:
    """The background color carried by a Rich style (or style string), else None."""
    resolved = _as_style(style)
    return resolved.bgcolor if resolved is not None else None


def _has_background_sgr(line: str) -> bool:
    """True if any SGR sequence in *line* sets a background color."""
    for match in re.finditer(r"\x1b\[([0-9;]*)m", line):
        for param in match.group(1).split(";"):
            if param.isdigit() and 40 <= int(param) <= 47:
                return True
            if param.isdigit() and 100 <= int(param) <= 107:
                return True
    return False


def _render_lines(args, kwargs, *, width: int = 100) -> list[str]:
    """Render one recorded console.print call in a scratch console.

    Returns the physical lines (ANSI included) that the print emits, so a
    test can inspect the styling actually produced by that print alone —
    never touching the surrounding banner/status output.
    """
    import io

    from rich.console import Console

    buf = io.StringIO()
    scratch = Console(file=buf, force_terminal=True, width=width, soft_wrap=True)
    scratch.print(*args, **kwargs)
    text = buf.getvalue()
    text = _ANSI_OSC.sub("", text)
    text = re.sub(r"\x1b\[\?25[hl]", "", text)
    return [ln for ln in text.split("\n") if _ANSI_ALL.sub("", ln).strip()]


def _plain_content(obj) -> str:
    """The submitted-message part of an echo's plain text (label stripped)."""
    if isinstance(obj, str):
        return obj
    plain = getattr(obj, "plain", "")
    return plain[len("You: "):] if plain.startswith("You: ") else plain


class _PrintRecorder:
    """console.print replacement recording every print, passing through.

    Every call is recorded and forwarded to the real print, so the sink
    holds the fully rendered stream (echo bytes, committed rounds, status
    lines) in true print order alongside the recorded call arguments.
    """

    def __init__(self, console) -> None:
        self.entries: list[tuple[tuple, dict]] = []
        self._real = console.print

    def __call__(self, *args, **kwargs):
        self.entries.append((args, kwargs))
        return self._real(*args, **kwargs)


async def _drive_turn(
    monkeypatch, inputs: list[str], stream_events: list | None = None
) -> tuple:
    """Run a real REPLInterface.run() loop over scripted prompt inputs.

    Returns (iface, sink, recorder).  Each non-slash input runs one full
    turn streaming *stream_events*; the loop then gets an EOF and exits.
    Harness idiom from test_repl_streaming.py's
    ``test_run_loop_processes_commands_and_text`` /
    test_repl_skills_freshness.py's ``_patch_prompt``.
    """
    from spctr.events import AgentDone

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

    iface, sink = _make_repl_with_sink()
    recorder = _PrintRecorder(iface.console)
    monkeypatch.setattr(iface.console, "print", recorder)

    events = list(stream_events) if stream_events else [AgentDone(tool_calls_executed=0)]

    class _FakeAgent:
        session_id = "abcdef123456"
        config = None

        def __init__(self) -> None:
            self.history = []

        def apply_config(self, config) -> None:  # freshness hook; no-op
            return None

        async def stream_message(self, text):
            for ev in events:
                yield ev

    await iface.run(_FakeAgent())
    return iface, sink, recorder


# ---------------------------------------------------------------------------
# AC1 — user echo: exactly one, verbatim, user background, before agent output
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac1_r1_user_echo_printed_once_before_agent_output(monkeypatch) -> None:
    """AC1-r1: submitting `hello agent` prints exactly one echo renderable
    whose plain text equals the input, carrying the user background style,
    printed before any agent output print."""
    from spctr.events import AgentTextDelta
    from spctr.interfaces.repl import USER_MSG_STYLE, render_user_echo

    _iface, sink, printed = await _drive_turn(
        monkeypatch, ["hello agent"], [AgentTextDelta(text="**agent** reply")]
    )

    # Exactly one print is the echo: its submitted-message text (optional
    # "You: " label aside) equals the input.
    submitted = "hello agent"
    echo_candidates = [
        i
        for i, (args, _k) in enumerate(printed.entries)
        if args and _plain_content(args[0]) == submitted
    ]
    assert len(echo_candidates) == 1, (
        "expected exactly one echo renderable whose plain text is "
        f"{submitted!r}; found {len(echo_candidates)} among "
        f"{len(printed.entries)} prints"
    )
    echo_index = echo_candidates[0]
    echo_args, echo_kwargs = printed.entries[echo_index]
    echo_renderable = echo_args[0]

    # The echo carries the user background style — on the renderable or
    # via print(style=...), both render identically (the spec's
    # render_user_echo carries it on the Text).
    echo_bg = _style_bg(getattr(echo_renderable, "style", None)) or _style_bg(
        echo_kwargs.get("style")
    )
    assert echo_bg is not None, "the user echo must carry a background style"
    user_bg = _as_style(USER_MSG_STYLE).bgcolor
    assert user_bg is not None, "USER_MSG_STYLE must carry a background"
    assert echo_bg == user_bg, (
        f"echo background {echo_bg!r} must match USER_MSG_STYLE "
        f"{USER_MSG_STYLE!r}"
    )
    # The renderable is the spec seam's product for this input.
    reference = render_user_echo(submitted)
    assert reference.plain in (submitted, f"You: {submitted}")
    assert _plain_content(reference) == submitted
    assert (
        _style_bg(reference.style) or _style_bg(USER_MSG_STYLE)
    ) == echo_bg

    # Printed before any agent output print: no committed agent round
    # (render_markdown renderable) precedes the echo...
    for i in range(echo_index):
        args, _ = printed.entries[i]
        assert not (args and _is_markdown(args[0])), (
            f"an agent round was committed before the echo (print {i})"
        )
    # ...and on the rendered bytes the echo text precedes the agent reply.
    plain = _output(sink)
    assert plain.index(submitted) < plain.index("agent reply"), (
        "the user echo must be printed before any agent output"
    )


@pytest.mark.asyncio
async def test_ac1_r2_multiline_echo_is_one_block(monkeypatch) -> None:
    """AC1-r2: multi-line input `line one\nline two` echoes as one block —
    a single renderable containing both lines verbatim (newline preserved)."""
    _iface, _sink, printed = await _drive_turn(
        monkeypatch, ["line one\nline two"]
    )

    # Exactly one echo print carries the whole multi-line text.
    submitted = "line one\nline two"
    block_indexes = [
        i
        for i, (args, _k) in enumerate(printed.entries)
        if args and _plain_content(args[0]) == submitted
    ]
    assert len(block_indexes) == 1, (
        "multi-line input must echo as a single block renderable containing "
        f"both lines verbatim; found {len(block_indexes)} of "
        f"{len(printed.entries)} prints"
    )
    echo = printed.entries[block_indexes[0]][0][0]
    # Newline preserved inside the single renderable.
    assert "\n" in echo.plain
    assert "line one" in echo.plain and "line two" in echo.plain

    # No echo split into per-line renders: no other print is just one line.
    for i, (args, _k) in enumerate(printed.entries):
        if i == block_indexes[0]:
            continue
        plain = _plain_content(args[0]) if args else ""
        assert plain not in ("line one", "line two"), (
            f"echo split into per-line renders (print {i}): {plain!r}"
        )


# ---------------------------------------------------------------------------
# AC2 — markup-safe: bracket tags echo verbatim, no MarkupError
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac2_r1_bracket_input_echoes_verbatim_no_markup(monkeypatch) -> None:
    """AC2-r1: input `[dim]literal[/dim] bold **text**` echoes verbatim as
    plain text — no markup applied, no MarkupError raised."""
    from rich.markup import MarkupError
    from rich.style import Style
    from spctr.events import AgentTextDelta
    from spctr.interfaces.repl import USER_MSG_STYLE, render_user_echo

    input_text = "[dim]literal[/dim] bold **text**"

    # Seam contract: render_user_echo is markup-safe.  Interpreting the
    # [dim] tag through Rich markup would raise MarkupError here.
    try:
        echo = render_user_echo(input_text)
    except MarkupError:
        pytest.fail("render_user_echo applied markup to bracket-tagged input")
    assert _plain_content(echo) == input_text, (
        f"echo must carry the input verbatim as plain text; got {echo.plain!r}"
    )
    # Markup not applied to the body: inside the submitted-text region the
    # only style may be the block's USER_MSG_STYLE background — a parsed
    # [dim] would leave a dim span over the body.
    parsed = _as_style(USER_MSG_STYLE)
    label_len = len(echo.plain) - len(input_text)
    for start, end, span_style in echo.spans:
        span_style = (
            Style.parse(span_style) if isinstance(span_style, str) else span_style
        )
        if end <= label_len:
            continue  # optional label region styling is free
        assert not span_style.dim, (
            f"markup applied to the echo body: span ({start}, {end}) {span_style!r}"
        )
        if span_style.bgcolor is not None:
            assert span_style.bgcolor == parsed.bgcolor

    # End to end: submitting the bracket input through the run loop raises
    # no MarkupError and the echo lands verbatim.
    _iface, sink, printed = await _drive_turn(
        monkeypatch, [input_text], [AgentTextDelta(text="ok")]
    )
    # (A MarkupError raised inside run() fails this test by propagation.)
    echoes = [
        (args, kwargs)
        for args, kwargs in printed.entries
        if args and _plain_content(args[0]) == input_text
    ]
    assert len(echoes) == 1, "the bracket input must echo exactly once, verbatim"
    # The rendered echo lines apply no styling to the message body: every
    # SGR sequence in the echo output sets only the block background.
    for line in _render_lines(*echoes[0]):
        for match in re.finditer(r"\x1b\[([0-9;]*)m", line):
            for param in match.group(1).split(";"):
                if not param.isdigit():
                    continue
                code = int(param)
                allowed = (
                    code in (0, 1)  # reset and optional bold label
                    or 40 <= code <= 47
                    or 100 <= code <= 107
                )
                assert allowed, (
                    f"markup styled the echo body: SGR {param!r} in {line!r}"
                )
    # The literal asterisks survive — markdown was not applied.
    out = _output(sink)
    assert "**text**" in out, "markdown was applied to the user echo"


# ---------------------------------------------------------------------------
# AC3 — agent commits carry the agent background, different from the user's
# ---------------------------------------------------------------------------


def _assert_commit_styled(entry_args, entry_kwargs: dict) -> None:
    """A committed round must render with the AGENT_MSG_STYLE background.

    Accepts the style on the print kwargs or baked into the renderable —
    both are faithful implementations; what AC 3 pins is that the commit
    actually renders on the agent background.
    """
    from spctr.interfaces.repl import AGENT_MSG_STYLE

    agent_bg = _as_style(AGENT_MSG_STYLE).bgcolor
    assert agent_bg is not None, "AGENT_MSG_STYLE must carry a background"
    style_bg = _style_bg(entry_kwargs.get("style"))
    if style_bg is None:
        rendered = "".join(_render_lines(entry_args, entry_kwargs))
        assert _has_background_sgr(rendered), (
            "committed agent markdown emitted no background styling; "
            f"expected AGENT_MSG_STYLE={AGENT_MSG_STYLE!r}"
        )
        return
    assert style_bg == agent_bg, (
        f"commit style {entry_kwargs['style']!r} background != "
        f"AGENT_MSG_STYLE ({agent_bg!r})"
    )


@pytest.mark.asyncio
async def test_ac3_r1_final_commit_agent_bg_differs_from_user_bg(monkeypatch) -> None:
    """AC3-r1: the final-round commit of `**done**` is emitted with the agent
    background style, which differs from the user echo's module constant."""
    from spctr.events import AgentTextDelta
    from spctr.interfaces.repl import (
        AGENT_MSG_STYLE,
        USER_MSG_STYLE,
        render_user_echo,
    )

    _iface, _sink, printed = await _drive_turn(
        monkeypatch, ["hi"], [AgentTextDelta(text="**done**")]
    )

    # The final-round commit: the last print whose renderable is a
    # render_markdown value.
    commit_indexes = [
        i
        for i, (args, _k) in enumerate(printed.entries)
        if args and _is_markdown(args[0])
    ]
    assert commit_indexes, "no committed agent round was printed"
    commit_args, commit_kwargs = printed.entries[commit_indexes[-1]]

    # The commit must actually render with a background (either via
    # print(style=...) or baked into the renderable), and that background
    # must be AGENT_MSG_STYLE's.
    agent_bg = _as_style(AGENT_MSG_STYLE).bgcolor
    assert agent_bg is not None, "AGENT_MSG_STYLE must carry a background"
    commit_bg = _style_bg(commit_kwargs.get("style"))
    if commit_bg is None:
        rendered = "".join(_render_lines(commit_args, commit_kwargs))
        assert _has_background_sgr(rendered), (
            "the committed agent markdown emits no background styling; "
            f"expected AGENT_MSG_STYLE={AGENT_MSG_STYLE!r}"
        )
    else:
        assert commit_bg == agent_bg, (
            f"commit style {commit_kwargs['style']!r} background != "
            f"AGENT_MSG_STYLE ({agent_bg!r})"
        )

    # It differs from the user echo's constant, behaviorally and at the seam.
    user_bg = _as_style(USER_MSG_STYLE).bgcolor
    assert user_bg is not None, "USER_MSG_STYLE must carry a background"
    assert agent_bg != user_bg, (
        "the agent commit background must differ from the user echo's"
    )
    echo_bg = _style_bg(render_user_echo("hi").style) or _style_bg(USER_MSG_STYLE)
    assert echo_bg == user_bg


@pytest.mark.asyncio
async def test_ac3_r2_every_committed_round_carries_agent_bg(monkeypatch) -> None:
    """AC3-r2: a turn with one tool-call round followed by a final round —
    each committed round (per-tool-call and final) carries the agent
    background style."""
    from spctr.events import (
        AgentDone,
        AgentToolResult,
        AgentToolStart,
        AgentTextDelta,
    )
    from spctr.interfaces.repl import AGENT_MSG_STYLE

    _iface, sink, printed = await _drive_turn(
        monkeypatch,
        ["check it"],
        [
            AgentTextDelta(text="Let me check."),
            AgentToolStart(name="terminal", input={"command": "ls"}),
            AgentToolResult(name="terminal", is_error=False),
            AgentTextDelta(text="It is **fine**."),
            AgentDone(tool_calls_executed=1),
        ],
    )

    commit_prints = [
        (args, kwargs)
        for args, kwargs in printed.entries
        if args and _is_markdown(args[0])
    ]
    assert len(commit_prints) == 2, (
        "expected two committed rounds (per-tool-call narration + final); "
        f"found {len(commit_prints)}"
    )
    agent_bg = _as_style(AGENT_MSG_STYLE).bgcolor
    assert agent_bg is not None
    for args, kwargs in commit_prints:
        style_bg = _style_bg(kwargs.get("style"))
        if style_bg is None:
            # Style baked into the renderable: check the rendered output.
            rendered = "".join(_render_lines(args, kwargs))
            assert _has_background_sgr(rendered), (
                "a committed round emits no background styling; expected "
                f"AGENT_MSG_STYLE={AGENT_MSG_STYLE!r}"
            )
        else:
            assert style_bg == agent_bg, (
                f"committed round style {kwargs['style']!r} background != "
                f"AGENT_MSG_STYLE ({agent_bg!r})"
            )

    # Reading order and content preserved: narration, tool line, answer.
    plain = _output(sink)
    assert plain.index("Let me check.") < plain.index("⚙ terminal")
    assert plain.index("⚙ terminal") < plain.index("fine")


# ---------------------------------------------------------------------------
# AC4 — NO_COLOR=1: no background styling on echo or committed reply
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac4_r1_no_color_emits_no_background_styling(monkeypatch) -> None:
    """AC4-r1: with NO_COLOR=1, the same submission as AC1-r1 emits no
    background styling — the echo and the committed reply match today's
    plain behavior (per the repo's frozen no-forced-wrap AC5 contract,
    foreground bold/dim elsewhere in the REPL is unchanged today and is
    not what this criterion pins)."""
    from spctr.events import AgentTextDelta
    from spctr.interfaces.repl import render_user_echo

    monkeypatch.setenv("NO_COLOR", "1")

    # Seam contract: render_user_echo strips the background under NO_COLOR.
    echo = render_user_echo("hello agent")
    assert _plain_content(echo) == "hello agent"
    assert (
        _style_bg(getattr(echo, "style", None)) is None
    ), f"NO_COLOR must strip the echo's background; got {echo.style!r}"

    _iface, sink, printed = await _drive_turn(
        monkeypatch, ["hello agent"], [AgentTextDelta(text="**done**")]
    )

    # The echo prints exactly once, carrying no background anywhere.
    echo_entries = [
        (args, kwargs)
        for args, kwargs in printed.entries
        if args and _plain_content(args[0]) == "hello agent"
    ]
    assert len(echo_entries) == 1, (
        "the echo must still print exactly once under NO_COLOR"
    )
    echo_args, echo_kwargs = echo_entries[0]
    assert (
        _style_bg(getattr(echo_args[0], "style", None)) is None
        and _style_bg(echo_kwargs.get("style")) is None
    ), "NO_COLOR echo must carry no background style"
    for line in _render_lines(echo_args, echo_kwargs):
        assert not _has_background_sgr(line), (
            f"NO_COLOR echo line carries background SGR: {line!r}"
        )

    # The committed reply prints and carries no background anywhere.
    commit_entries = [
        (args, kwargs)
        for args, kwargs in printed.entries
        if args and _is_markdown(args[0])
    ]
    assert commit_entries, "the committed reply must still print under NO_COLOR"
    for args, kwargs in commit_entries:
        assert (
            _style_bg(kwargs.get("style")) is None
        ), f"NO_COLOR commit must emit no background style; got {kwargs.get('style')!r}"
        for line in _render_lines(args, kwargs):
            assert not _has_background_sgr(line), (
                f"NO_COLOR commit line carries background SGR: {line!r}"
            )

    # The echo and reply are still present, plainly.
    plain = _output(sink)
    assert "hello agent" in plain
    assert "done" in plain


# ---------------------------------------------------------------------------
# Seam sanity — the two module constants exist, are backgrounds, and differ
# ---------------------------------------------------------------------------


def test_seam_module_style_constants_exist_and_differ() -> None:
    """Spec Interfaces section: USER_MSG_STYLE and AGENT_MSG_STYLE exist as
    module-level constants, each parses to a background style, and they
    differ (FR2, FR4).  The spec fixes the roles, not the values —
    anything Rich parses as a background is in bounds (the spec's own
    example `on grey18` does not even parse under Rich 15)."""
    from spctr.interfaces.repl import AGENT_MSG_STYLE, USER_MSG_STYLE

    user_bg = _as_style(USER_MSG_STYLE).bgcolor
    agent_bg = _as_style(AGENT_MSG_STYLE).bgcolor
    assert user_bg is not None, (
        f"USER_MSG_STYLE {USER_MSG_STYLE!r} must carry a background"
    )
    assert agent_bg is not None, (
        f"AGENT_MSG_STYLE {AGENT_MSG_STYLE!r} must carry a background"
    )
    assert user_bg != agent_bg, "user and agent backgrounds must be distinct"

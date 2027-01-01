"""Tests for TerminalTool.

These exercise the tool against REAL subprocesses (echo/printf/sleep/sh).
The subprocess is the tool's system boundary, so we drive real commands
rather than mocking asyncio internals like communicate() — that keeps the
tests grounded in observable behavior and robust to implementation changes
(e.g. switching from communicate() to incremental stream pumping).
"""
import asyncio
import os

import pytest

from spctr.tools.registry import ToolRegistry
from tests.conftest import _new_cleanup_token, _wait_no_pids


# ---------------------------------------------------------------------------
# Schema / class-attribute contract
# ---------------------------------------------------------------------------

def test_terminal_class_attributes() -> None:
    from spctr.tools.builtins.terminal import TerminalTool

    assert isinstance(TerminalTool.name, str) and TerminalTool.name
    assert isinstance(TerminalTool.description, str) and TerminalTool.description
    assert isinstance(TerminalTool.input_schema, dict)


def test_terminal_input_schema_requires_command() -> None:
    from spctr.tools.builtins.terminal import TerminalTool

    schema = TerminalTool.input_schema
    assert schema["properties"]["command"] == {
        "type": "string",
        "description": "The shell command to execute.",
    }
    assert schema["properties"]["timeout"] == {
        "type": "number",
        "description": "Optional per-call execution time limit in seconds.",
    }
    assert schema["required"] == ["command"]


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------

def test_terminal_registers_via_class_path() -> None:
    reg = ToolRegistry()
    reg.register_from_class_path("spctr.tools.builtins.terminal.TerminalTool")
    assert "terminal" in reg


# ---------------------------------------------------------------------------
# bash alias (FR 10 / sr2-215, AC4)
# ---------------------------------------------------------------------------

def test_terminal_declares_bash_alias() -> None:
    from spctr.tools.builtins.terminal import TerminalTool

    assert TerminalTool.aliases == ["bash"]


def test_terminal_registers_bash_alias_via_class_path() -> None:
    """AC4-r1: with terminal configured, the registry offers both names."""
    reg = ToolRegistry()
    reg.register_from_class_path("spctr.tools.builtins.terminal.TerminalTool")
    assert set(reg.list_names()) == {"terminal", "bash"}

    defs = {d.name: d for d in reg.to_sr2_definitions()}
    assert defs["bash"].description == defs["terminal"].description
    assert defs["bash"].input_schema == defs["terminal"].input_schema


@pytest.mark.asyncio
async def test_bash_alias_runs_same_command_as_terminal(tmp_path) -> None:
    """AC4-r2: a bash call runs in the same folder with the same time limit
    as terminal — both names share one callable and one configuration."""
    from spctr.tools.builtins.terminal import TerminalTool

    reg = ToolRegistry()
    reg.register_from_class_path(
        "spctr.tools.builtins.terminal.TerminalTool",
        {"timeout": 5, "workspace_root": str(tmp_path)},
    )
    # Same cwd and output through either name.
    out_terminal = await reg.execute("terminal", {"command": "pwd"})
    out_bash = await reg.execute("bash", {"command": "pwd"})
    assert out_terminal.strip() == str(tmp_path)
    assert out_bash.strip() == str(tmp_path)
    # Same time limit: a slow command times out identically through bash.
    with pytest.raises(TimeoutError):
        await reg.execute("bash", {"command": "sleep 30"})


@pytest.mark.asyncio
async def test_bash_alias_not_offered_without_terminal() -> None:
    """AC4-r3: an agent without terminal gets no bash — registering some
    other tool must not produce the alias."""
    from spctr.tools.builtins.file_read import FileReadTool

    reg = ToolRegistry()
    reg.register_from_class_path("spctr.tools.builtins.file_read.FileReadTool")
    assert "bash" not in reg
    assert "terminal" not in reg


# ---------------------------------------------------------------------------
# Per-call timeout (spctr-174)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["terminal", "bash"])
async def test_registry_accepts_per_call_timeout(name: str) -> None:
    """AC1-r1/r2: a model-supplied timeout no longer kills dispatch."""
    reg = ToolRegistry()
    reg.register_from_class_path(
        "spctr.tools.builtins.terminal.TerminalTool",
        {"timeout": 0.1},
    )

    result = await reg.execute(name, {"command": "echo ok", "timeout": 5})

    assert result == "ok\n"


@pytest.mark.asyncio
async def test_per_call_timeout_preserves_partial_output_and_kills_children() -> None:
    """AC1-r3: the per-call budget uses the existing timeout cleanup path."""
    reg = ToolRegistry()
    reg.register_from_class_path(
        "spctr.tools.builtins.terminal.TerminalTool",
        {"timeout": 60},
    )
    token = _new_cleanup_token()

    with pytest.raises(TimeoutError) as exc_info:
        await reg.execute(
            "terminal",
            {
                "command": f"echo $((21+21)); sh -c 'sleep {token}'",
                "timeout": 0.2,
            },
        )

    message = str(exc_info.value)
    assert "timed out after 0.2s" in message
    assert "42" in message
    assert await _wait_no_pids(token) == []


@pytest.mark.asyncio
async def test_omitted_per_call_timeout_uses_constructor_budget() -> None:
    """A direct call without timeout retains the constructor's time limit."""
    from spctr.tools.builtins.terminal import TerminalTool

    tool = TerminalTool(timeout=0.2)

    with pytest.raises(TimeoutError, match="timed out after 0.2s"):
        await tool(command="echo $((21+21)); sleep 10")


@pytest.mark.asyncio
async def test_longer_per_call_timeout_returns_full_output() -> None:
    """A longer budget lets a command that outlives the default finish."""
    from spctr.tools.builtins.terminal import TerminalTool

    result = await TerminalTool(timeout=0.1)(
        command="sleep 0.3; echo $((21+21))", timeout=2
    )

    assert result == "42\n"


# ---------------------------------------------------------------------------
# Successful execution
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_terminal_returns_stdout() -> None:
    from spctr.tools.builtins.terminal import TerminalTool

    tool = TerminalTool()
    result = await tool(command="echo hello world")

    assert "hello world" in result


@pytest.mark.asyncio
async def test_terminal_combines_stdout_and_stderr() -> None:
    from spctr.tools.builtins.terminal import TerminalTool

    tool = TerminalTool()
    result = await tool(command="printf 'out\\n'; printf 'err\\n' >&2")

    assert "out" in result
    assert "err" in result


@pytest.mark.asyncio
async def test_terminal_empty_output_returns_empty_string() -> None:
    from spctr.tools.builtins.terminal import TerminalTool

    tool = TerminalTool()
    result = await tool(command="true")

    assert result == ""


# ---------------------------------------------------------------------------
# Non-zero exit code — output returned, no exception
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_terminal_nonzero_exit_returns_output_not_raises() -> None:
    from spctr.tools.builtins.terminal import TerminalTool

    tool = TerminalTool()
    result = await tool(command="printf 'command not found\\n' >&2; exit 127")

    assert "command not found" in result


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_terminal_timeout_raises_timeout_error() -> None:
    from spctr.tools.builtins.terminal import TerminalTool

    tool = TerminalTool(timeout=1)
    with pytest.raises(TimeoutError, match="sleep 999"):
        await tool(command="sleep 999")


@pytest.mark.asyncio
async def test_terminal_timeout_message_contains_command() -> None:
    from spctr.tools.builtins.terminal import TerminalTool

    cmd = "sleep 999 # some_long_running_command --flag"
    tool = TerminalTool(timeout=1)
    with pytest.raises(TimeoutError) as exc_info:
        await tool(command=cmd)

    assert cmd in str(exc_info.value)


@pytest.mark.asyncio
async def test_terminal_timeout_includes_partial_output() -> None:
    """On timeout, output produced before the kill is preserved in the error.

    Prints a line, then sleeps past the timeout. The raised TimeoutError must
    carry BOTH the timeout signal and the partial output already emitted, so
    the model is not starved of what actually ran. Regression for the
    silent-stop bug: timed-out pytest discarded all output, leaving the model
    with nothing and ending the turn.

    The marker is COMPUTED by the shell (21+21=42), so "42" appears in the
    subprocess OUTPUT but never in the command literal — proving the assertion
    passes because output was captured, not because the command string is
    echoed back in the error message.
    """
    from spctr.tools.builtins.terminal import TerminalTool

    tool = TerminalTool(timeout=1)
    with pytest.raises(TimeoutError) as exc_info:
        await tool(command="echo $((21+21)); sleep 10")

    msg = str(exc_info.value)
    assert "42" in msg  # partial output captured before the kill
    assert "timed out" in msg.lower()  # timeout still signalled


# ---------------------------------------------------------------------------
# Custom timeout constructor arg
# ---------------------------------------------------------------------------

def test_terminal_custom_timeout_stored() -> None:
    from spctr.tools.builtins.terminal import TerminalTool

    tool = TerminalTool(timeout=60)
    assert tool.timeout == 60


# ---------------------------------------------------------------------------
# Process-group cleanup (spc-947): timeout and cancel must not orphan children
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_terminal_timeout_kills_child_processes(tmp_path) -> None:
    """On the tool's own timeout, children of the shell must die with it.

    `sh -c 'sleep <token>'` spawns a child sleep; killing only the shell
    (the pre-fix behavior) left it running until it finished on its own.
    Per-run token (spc-1081), numeric: the token IS the child sleep's
    duration, so it stays visible in the sleeper's cmdline without
    changing what sleep does.
    """
    from spctr.tools.builtins.terminal import TerminalTool

    token = _new_cleanup_token()
    tool = TerminalTool(timeout=1)
    with pytest.raises(TimeoutError):
        await tool(command=f"sh -c 'sleep {token}'")
    assert await _wait_no_pids(token) == []


@pytest.mark.asyncio
async def test_terminal_cancel_kills_child_processes(tmp_path) -> None:
    """An outside cancel (a dispatch turn timeout) must kill the group too.

    CancelledError takes a different path than the tool's timeout: the
    pre-fix code only killed the shell on TimeoutError, so a cancelled turn
    orphaned the child (e.g. role C's pytest outliving its dispatch).
    """
    from spctr.tools.builtins.terminal import TerminalTool

    token = _new_cleanup_token()
    tool = TerminalTool(timeout=60)
    task = asyncio.create_task(tool(command=f"sh -c 'sleep {token}'"))
    await asyncio.sleep(0.5)  # let the shell and child start
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await _wait_no_pids(token) == []


# ---------------------------------------------------------------------------
# SPCTR_SESSION_ID injection (spc-137): per-turn session identity for
# subprocesses, via the current_session_id ContextVar.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_terminal_exports_session_id_when_context_set(
    monkeypatch,
) -> None:
    """With current_session_id set, the command sees it in $SPCTR_SESSION_ID."""
    from spctr.session_identity import current_session_id
    from spctr.tools.builtins.terminal import TerminalTool

    monkeypatch.setenv("SPC137_INHERIT_PROBE", "inherited-ok")
    token = current_session_id.set("20261014T142141Z-role-g-default-f83b786d")
    try:
        out = await TerminalTool()(
            command='echo "$SPCTR_SESSION_ID"; echo "$SPC137_INHERIT_PROBE"'
        )
    finally:
        current_session_id.reset(token)
    lines = out.splitlines()
    assert lines[0] == "20261014T142141Z-role-g-default-f83b786d"
    # The env is a merge over os.environ, not a replacement.
    assert lines[1] == "inherited-ok"


@pytest.mark.asyncio
async def test_terminal_no_session_id_outside_turn_env_inherited(
    monkeypatch,
) -> None:
    """Unset context and unset parent var: SPCTR_SESSION_ID is absent.

    The test isolates SPCTR_SESSION_ID so the assertion holds regardless
    of the parent environment (spc-1005: once bots export the variable,
    pytest runs through the terminal tool inherit it, and an unisolated
    "absent" assertion fails while production behaves correctly).
    """
    from spctr.tools.builtins.terminal import TerminalTool

    monkeypatch.delenv("SPCTR_SESSION_ID", raising=False)
    monkeypatch.setenv("SPC137_INHERIT_PROBE", "inherited-ok")
    probe = (
        '[ -n "${SPCTR_SESSION_ID+x}" ] && echo present || echo absent; '
        'echo "$SPC137_INHERIT_PROBE"'
    )
    out = await TerminalTool()(command=probe)
    lines = out.splitlines()
    assert lines[0] == "absent"
    # Inheritance is otherwise unchanged: the probe variable still arrives.
    assert lines[1] == "inherited-ok"


@pytest.mark.asyncio
async def test_terminal_inherited_session_id_passes_through(
    monkeypatch,
) -> None:
    """Unset context, exported parent value: the command sees it unchanged.

    spc-137 AC3: outside a turn the tool passes no env override, so an
    inherited SPCTR_SESSION_ID from the parent environment reaches the
    command verbatim (the behavior spc-1005's "absent" assertion was
    breaking when the parent exported the variable).
    """
    from spctr.tools.builtins.terminal import TerminalTool

    monkeypatch.setenv("SPCTR_SESSION_ID", "parent-x")
    out = await TerminalTool()(command='echo "$SPCTR_SESSION_ID"')
    assert out.splitlines()[0] == "parent-x"

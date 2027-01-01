"""Terminal tool — run shell commands as a subprocess."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

from spctr.session_identity import current_session_id
from spctr.subprocess_utils import kill_process_group
from spctr.tools.workspace_floor import parse_workspace_roots


class TerminalTool:
    """Execute shell commands and return combined stdout+stderr.

    When *workspace_root* is set, the subprocess runs with ``cwd`` set to
    the workspace root (FR4 — workspace floor).
    """

    name = "terminal"
    # sr2-215 FR 10: ``bash`` is offered alongside ``terminal`` with the same
    # description, arguments and callable, so a model that reaches for the
    # familiar name still gets a working call. The config may declare its own
    # ``bash`` tool, which then wins over this alias.
    aliases = ["bash"]
    description = (
        "Run a shell command and return its output (stdout and stderr). Use "
        "it to build, fix, test, or inspect the workspace: git, bd (beads), "
        "tests, scripts, builds."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to execute.",
            },
            "timeout": {
                "type": "number",
                "description": "Optional per-call execution time limit in seconds.",
            },
        },
        "required": ["command"],
    }

    def __init__(
        self, timeout: int = 30, workspace_root: str | None = None
    ) -> None:
        """Initialize the terminal tool.

        Args:
            timeout: Maximum execution time in seconds.
            workspace_root: When set, commands run with cwd set to this
                directory. When None, cwd is inherited (back-compat).
        """
        self.timeout = timeout
        if workspace_root is not None:
            # Multi-root (spc-1200): the subprocess cwd is a single directory,
            # so a colon-separated SR2_WORKSPACE anchors at the first root.
            self.workspace_root = str(parse_workspace_roots(workspace_root)[0])
        else:
            self.workspace_root = None

    async def __call__(
        self, command: str, timeout: float | None = None
    ) -> str:
        effective_timeout = self.timeout if timeout is None else timeout
        kwargs: dict = {}
        if self.workspace_root is not None:
            kwargs["cwd"] = self.workspace_root
        # spc-137: during a session turn, name the session to the command
        # (interaction-signal capture reads $SPCTR_SESSION_ID, mirroring
        # ${CLAUDE_CODE_SESSION_ID:--} / ${CODEX_THREAD_ID:--}). When unset
        # (outside a turn) pass no env at all: byte-identical inherited
        # behavior.
        session_id = current_session_id.get()
        if session_id is not None:
            kwargs["env"] = {**os.environ, "SPCTR_SESSION_ID": session_id}

        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            # Own session/process group: on timeout or cancellation we kill
            # the group so children cannot outlive the command.
            start_new_session=True,
            **kwargs,
        )

        # Pump stdout/stderr into buffers concurrently rather than using
        # communicate(). communicate() is all-or-nothing: on timeout its
        # buffered reads are discarded, so a killed command (e.g. a slow
        # pytest) returns nothing and a small model treats the empty result as
        # a dead end and silently ends its turn. By accumulating into buffers
        # as the process runs, output already produced survives the kill.
        stdout_buf = bytearray()
        stderr_buf = bytearray()

        async def _pump(reader: asyncio.StreamReader | None, buf: bytearray) -> None:
            if reader is None:
                return
            while True:
                chunk = await reader.read(4096)
                if not chunk:
                    break
                buf.extend(chunk)

        pumps = asyncio.gather(
            _pump(proc.stdout, stdout_buf),
            _pump(proc.stderr, stderr_buf),
        )
        try:
            await asyncio.wait_for(pumps, timeout=effective_timeout)
            await proc.wait()
        except asyncio.CancelledError:
            # A cancel from outside (dispatch turn timeout, REPL Ctrl-C)
            # arrives here, not via the timeout path above: the shell and
            # its children must not survive the turn. Kill the group, then
            # let the cancellation propagate unchanged.
            kill_process_group(proc)
            pumps.cancel()
            raise
        except (asyncio.TimeoutError, TimeoutError):
            kill_process_group(proc)
            # Cancel the pumps and reap them; whatever was read before the
            # timeout is already in the buffers.
            pumps.cancel()
            try:
                await pumps
            except (asyncio.CancelledError, Exception):
                pass
            # Best-effort reap so the transport is cleaned up. Bounded: a
            # killed shell can leave an orphaned child (e.g. `sleep`) holding
            # the pipes open, which makes an unbounded wait() hang. We don't
            # need the exit status, so cap the wait and move on.
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.5)
            except Exception:
                pass
            partial = (
                stdout_buf.decode(errors="replace")
                + stderr_buf.decode(errors="replace")
            )
            msg = f"Command timed out after {effective_timeout}s: {command}"
            if partial:
                msg += f"\n\nPartial output before timeout:\n{partial}"
            raise TimeoutError(msg)

        return stdout_buf.decode(errors="replace") + stderr_buf.decode(errors="replace")

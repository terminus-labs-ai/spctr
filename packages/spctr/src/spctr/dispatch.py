"""Dispatch subcommand — headless single-shot run with a machine-readable envelope.

Usage:
    spctr dispatch --agent liara --prompt "..."
    spctr dispatch --agent liara --prompt-file /tmp/p.txt --out /tmp/result.json

Runs one single_shot-style turn in-process (same config resolution, same
RunContext as ``--interface single_shot``) and emits a JSON envelope:
the agent's final message, a verdict parsed from the response contract,
extracted ``WROTE`` artifact paths, and a status mapped to a process
exit code.  The envelope goes to ``--out`` (a file) or to stdout.

The intended response contract (embedded by the dispatcher in the prompt)
is: end with one block, first line ``VERDICT: <DONE|FAILED|NEEDS-INPUT|
ESCALATION>`` (trailing reason text on the same line is allowed, and the
keyword is case-insensitive), optional ``WROTE <absolute-path>`` lines for
artifacts. A clean run without a VERDICT line is classified ``done``
(lenient).

Exit codes: 0 done, 1 failed, 2 needs-input, 3 escalation, 4 timeout,
5 error (crash / bad usage / config failure).
"""
from __future__ import annotations

import argparse
import asyncio
import faulthandler
import io
import json
import logging
import os
import re
import sys
import tempfile
import time
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path

from spctr.agent import Agent
from spctr.cli import _configure_logging, resolve_agent_config_path, resolve_config
from spctr.interfaces.single_shot import SingleShotInterface

logger = logging.getLogger(__name__)

# Raw-stdout capture is a debugging aid (what the turn printed besides the
# final message).  Cap it so the envelope stays small on chatty runs.
_RAW_STDOUT_CAP = 100_000

# Trailing text on the VERDICT line (e.g. "VERDICT: ESCALATION: tests need a
# DB") is a reason, not part of the keyword: capture only the keyword and let
# the rest of the line fall through. The prefix is case-insensitive per the
# response contract; unknown keywords still classify as no verdict.
_VERDICT_RE = re.compile(
    r"^\s*VERDICT:\s*([A-Za-z][A-Za-z-]*)",
    re.MULTILINE | re.IGNORECASE,
)
_WROTE_RE = re.compile(r"^\s*WROTE\s+(\S+)\s*$", re.MULTILINE)

# Contract verdict keyword -> envelope status.
_VERDICT_STATUS = {
    "DONE": "done",
    "FAILED": "failed",
    "NEEDS-INPUT": "needs-input",
    "ESCALATION": "escalation",
}

STATUS_EXIT_CODES = {
    "done": 0,
    "failed": 1,
    "needs-input": 2,
    "escalation": 3,
    "timeout": 4,
    "error": 5,
    "cancelled": 6,
}

# spc-1140: while a turn runs, a SIGALRM-repeating faulthandler dump keeps
# writing full per-thread Python stacks into a file next to the dispatch
# log, so the next CPU-bound hang is self-diagnosing without ptrace/py-spy.
# The repeating interval is a SpctrConfig field (spc-1175, dispatch.
# hang_dump_interval_s); this env seam stays for tests and emergency
# overrides: env wins when set to a positive number, otherwise the config
# value is used.
_HANG_DUMP_INTERVAL_ENV = "SPCTR_DISPATCH_HANG_DUMP_INTERVAL"
_HANG_DUMP_SUFFIX = ".hang-dumps"


def _hang_dump_interval(config_interval: float) -> float:
    """Repeating-dump interval: env override wins, config value otherwise.

    ``config_interval`` comes from ``SpctrConfig.dispatch.
    hang_dump_interval_s`` (the deployment default). A non-numeric or
    non-positive env value falls back to the config value rather than
    crashing the dispatch before the turn starts.
    """
    raw = os.environ.get(_HANG_DUMP_INTERVAL_ENV)
    if raw is None:
        return config_interval
    try:
        value = float(raw)
    except ValueError:
        return config_interval
    return value if value > 0 else config_interval


def _hang_dump_file() -> Path:
    """Dump destination: ``<dispatch log dir>/<log stem>.hang-dumps``."""
    log = _dispatch_log_file()
    return log.with_name(log.stem + _HANG_DUMP_SUFFIX)


# The dump file stays open for the process lifetime: faulthandler writes
# to it from the signal, and a closed handle means silent no dumps.
_hang_dump_handle = None


def arm_hang_dump(interval_s: float) -> bool:
    """Arm the repeating per-thread stack dump for the process lifetime.

    ``interval_s`` is the effective repeating interval, resolved by the
    caller from config plus the env seam (see ``_hang_dump_interval``).
    Returns True when armed. Fails quiet (returns False) where SIGALRM is
    unavailable or the dump file cannot be created — the turn must still
    run, self-diagnosis just cannot.
    """
    global _hang_dump_handle
    try:
        file = _hang_dump_file()
        file.parent.mkdir(parents=True, exist_ok=True)
        handle = open(file, "a", encoding="utf-8")
        faulthandler.dump_traceback_later(interval_s, file=handle, repeat=True)
        _hang_dump_handle = handle
        return True
    except Exception:
        logger.exception("dispatch: could not arm the hang dump watchdog")
        return False


def cancel_hang_dump() -> None:
    """Stop the repeating dump (and close the dump file); quiet no-op if
    it was never armed."""
    global _hang_dump_handle
    try:
        faulthandler.cancel_dump_traceback_later()
    except Exception:
        logger.exception("dispatch: could not cancel the hang dump watchdog")
    if _hang_dump_handle is not None:
        try:
            _hang_dump_handle.close()
        except OSError:
            pass
        _hang_dump_handle = None


def _thread_cpu_snapshots() -> dict[str, tuple[int, int]]:
    """Per-thread (utime, stime) clock ticks from /proc/self/task.

    Keys are "tid <comm>" — the raw kernel fields, whitespace-separated
    and never containing spaces of their own (comm is truncated to 15
    chars with spaces by the kernel, tids are numeric), so a table row's
    columns can be parsed positionally. Returns {} where /proc is absent
    or unreadable: diagnosis must degrade quietly, never crash the turn.
    """
    snapshots: dict[str, tuple[int, int]] = {}
    try:
        task_dir = Path("/proc/self/task")
        tids = sorted(task_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return {}
    for task in tids:
        try:
            raw = (task / "stat").read_text(encoding="ascii")
        except OSError:
            continue
        # The comm field is the first parentheses pair and may contain
        # spaces or parentheses of its own; anchor on the LAST ')'.
        end = raw.rfind(")")
        if end < 0:
            continue
        comm = raw[raw.find("(") + 1 : end]
        fields = raw[end + 2 :].split()
        # state(0) ppid(1) pgrp(2) session(3) tty(4) tpgid(5) flags(6)
        # minflt(7) cminflt(8) majflt(9) cmajflt(10) utime(11) stime(12)
        if len(fields) <= 12:
            continue
        try:
            utime, stime = int(fields[11]), int(fields[12])
        except ValueError:
            continue
        snapshots[f"{task.name} {comm}"] = (utime, stime)
    return snapshots


def _thread_cpu_table(
    before: dict[str, tuple[int, int]],
    after: dict[str, tuple[int, int]],
    elapsed_s: float,
    hertz: int,
) -> str:
    """Per-thread utime/stime delta table for the interval between two
    snapshots; the busiest thread is the one to suspect on a stall."""
    lines = [f"{'thread':<40} {'d-utime':>9} {'d-stime':>9} {'cpu%':>7}"]
    for label in sorted(set(before) | set(after)):
        b_utime, b_stime = before.get(label, (0, 0))
        a_utime, a_stime = after.get(label, (0, 0))
        d_utime, d_stime = a_utime - b_utime, a_stime - b_stime
        # Guard the same-second timeout (elapsed 0): the raw tick deltas
        # still show the spinner; the share just stays at 0.
        share = (d_utime + d_stime) / hertz / elapsed_s * 100.0 if elapsed_s > 0 else 0.0
        lines.append(f"{label:<40} {d_utime:>9} {d_stime:>9} {share:>6.1f}%")
    return "\n".join(lines)


def final_message(output: str) -> str:
    """The last non-empty blank-line-separated block of a run's output.

    Same convention as harbinger's dispatch: everything before the final
    block is chatter; the final block is the answer.
    """
    blocks = [block.strip() for block in re.split(r"\n\s*\n", output)]
    blocks = [block for block in blocks if block]
    return blocks[-1] if blocks else ""


def parse_verdict(message: str) -> str | None:
    """Status from the final block's VERDICT line, or None if absent."""
    match = _VERDICT_RE.search(final_message(message))
    if match is None:
        return None
    return _VERDICT_STATUS.get(match.group(1).upper())


def extract_wrote(message: str) -> list[str]:
    """Artifact paths named by WROTE lines in the final block, in order."""
    return _WROTE_RE.findall(final_message(message))


def classify(message: str, *, error: bool = False, timed_out: bool = False) -> str:
    """Envelope status from the run outcome and the agent's verdict."""
    if timed_out:
        return "timeout"
    if error:
        return "error"
    return parse_verdict(message) or "done"


@dataclass
class DispatchEnvelope:
    """Machine-readable result of one dispatch run."""

    agent: str
    session_id: str
    status: str
    exit_code: int
    duration_s: float
    message: str
    frame_id: str = ""
    wrote: list[str] = field(default_factory=list)
    wrote_missing: list[str] = field(default_factory=list)
    raw_stdout: str = ""

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)


def _parse_dispatch_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="spctr dispatch",
        description=(
            "Run one headless agent turn and emit a JSON envelope with the "
            "final message, parsed verdict, WROTE paths, and status."
        ),
    )
    parser.add_argument(
        "--agent",
        required=True,
        help="Agent name — resolves to <agents_dir>/<name>.yaml "
             "(agents dir defaults to $SR2_HOME/agents/, override with --agents-dir).",
    )
    parser.add_argument(
        "--agents-dir",
        type=str,
        default=None,
        help="Directory containing agent YAML files "
             "(default: $SR2_HOME/agents/, or ~/.sr2/agents/)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Prompt text (mutually exclusive with --prompt-file; "
             "neither reads stdin).",
    )
    parser.add_argument(
        "--prompt-file",
        default=None,
        help="Read the prompt from this file instead of --prompt.",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Session ID (default: dispatch-<agent>-<unix-seconds>).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Turn timeout in seconds (default: 600).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Write the envelope JSON to this file instead of stdout.",
    )
    return parser.parse_args(argv)


def _resolve_prompt(args: argparse.Namespace) -> str:
    if args.prompt is not None and args.prompt_file is not None:
        raise SystemExit(
            "dispatch: --prompt and --prompt-file are mutually exclusive "
            "(or pass neither to read the prompt from stdin)"
        )
    if args.prompt is not None:
        prompt = args.prompt
    elif args.prompt_file is not None:
        try:
            prompt = Path(args.prompt_file).read_text(encoding="utf-8")
        except OSError as exc:
            raise SystemExit(f"dispatch: cannot read prompt file: {exc}")
    else:
        prompt = sys.stdin.read()
    if not prompt.strip():
        raise SystemExit("dispatch: empty prompt")
    return prompt


async def _dispatch_async(
    config,
    agent_name: str,
    prompt: str,
    session_id: str,
    timeout: float,
) -> DispatchEnvelope:
    """Run one turn and build the envelope. Never raises (except on cancel)."""
    agent = Agent(config=config, session_id=session_id)
    # The single_shot interface owns the RunContext (HEADLESS mode); we drive
    # the turn ourselves so the final text is captured, not printed.
    interface = SingleShotInterface(prompt=prompt)

    started = time.monotonic()
    message = ""
    raw_stdout = ""
    error = False
    timed_out = False
    # spc-1140: per-thread CPU accounting for the timeout post-mortem.
    cpu_before = _thread_cpu_snapshots()
    try:
        await agent.initialize()
        await interface.start(agent)
        try:
            async with asyncio.timeout(timeout):
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    result = await agent.handle_user_message(prompt)
                message = result.text or ""
                raw_stdout = buffer.getvalue()
        except TimeoutError:
            logger.warning("dispatch: turn timed out after %.0fs", timeout)
            timed_out = True
            # Name the spinning thread(s) before the envelope goes out:
            # the per-thread utime/stime delta over the turn shows who
            # burned the wall time (spc-1140).
            cpu_after = _thread_cpu_snapshots()
            logger.warning(
                "dispatch: thread CPU over the timed-out turn (%.1fs):\n%s",
                time.monotonic() - started,
                _thread_cpu_table(
                    cpu_before, cpu_after, time.monotonic() - started, os.sysconf("SC_CLK_TCK")
                ),
            )
    except Exception:
        logger.exception("dispatch: agent run failed")
        error = True
    finally:
        await interface.stop()
        await agent.aclose()

    status = classify(message, error=error, timed_out=timed_out)
    wrote = extract_wrote(message)
    return DispatchEnvelope(
        agent=agent_name,
        session_id=session_id,
        status=status,
        exit_code=STATUS_EXIT_CODES[status],
        duration_s=round(time.monotonic() - started, 1),
        message=message,
        wrote=wrote,
        wrote_missing=[p for p in wrote if not Path(p).exists()],
        raw_stdout=raw_stdout[:_RAW_STDOUT_CAP],
    )


def _dispatch_log_file() -> Path:
    """Log file for a dispatched agent turn (spc-1153).

    ``~/.spctr`` is fine on a normal workstation but is hostile to
    hardened containers where the home directory root is a read-only
    image layer and only bind mounts are writable. Operators can point
    the log anywhere with ``SPCTR_DISPATCH_LOG``; otherwise a default
    that cannot be created falls back to the temp dir instead of
    crashing the dispatch before it starts.
    """
    env = os.environ.get("SPCTR_DISPATCH_LOG")
    if env:
        return Path(env)
    default = Path.home() / ".spctr" / "spctr-dispatch.log"
    try:
        default.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return Path(tempfile.gettempdir()) / "spctr-dispatch.log"
    return default


def run_dispatch(argv: list[str]) -> int:
    """Synchronous entry point for 'spctr dispatch ...'. Returns the exit code."""
    args = _parse_dispatch_args(argv)
    prompt = _resolve_prompt(args)

    _configure_logging("INFO", str(_dispatch_log_file()))

    try:
        config_path = resolve_agent_config_path(
            args.agent,
            agents_dir=Path(args.agents_dir) if args.agents_dir else None,
        )
        config = resolve_config(config_path, cwd=Path.cwd(), env=dict(os.environ))
    except Exception as exc:
        print(f"dispatch: config error: {exc}", file=sys.stderr)
        return STATUS_EXIT_CODES["error"]

    agent_name = config.agent.name
    session_id = args.session_id or f"dispatch-{agent_name}-{int(time.time())}"

    # spc-1140: arm before asyncio.run — the turn is the only code that
    # must be diagnosable while running, and run_dispatch returns after the
    # turn ends. The CLI exits via os._exit (spc-1112), so interpreter
    # teardown will NOT cancel the dump for us: the cancel below is the
    # only thing that stops it. spc-1175: the repeating interval comes
    # from the loaded config (dispatch.hang_dump_interval_s) with the
    # env seam on top.
    arm_hang_dump(
        _hang_dump_interval(config.dispatch.hang_dump_interval_s)
    )
    try:
        envelope = asyncio.run(_dispatch_async(
            config, agent_name, prompt, session_id, args.timeout
        ))
    except BaseException as exc:
        # Cancel or crash outside the turn (e.g. asyncio.run teardown): report,
        # never leak a traceback onto the JSON stdout.
        logger.exception("dispatch: run aborted: %s", exc)
        envelope = DispatchEnvelope(
            agent=agent_name,
            session_id=session_id,
            status="error",
            exit_code=STATUS_EXIT_CODES["error"],
            duration_s=0.0,
            message="",
        )
    finally:
        cancel_hang_dump()

    payload = envelope.to_json()
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    else:
        print(payload)
    return envelope.exit_code

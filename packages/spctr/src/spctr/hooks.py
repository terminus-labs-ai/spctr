"""Lifecycle hook runner (spc-1180, spec: autohooks FR 2–4).

``run_hooks`` executes the configured hook chain for one lifecycle event.
It is fire-and-forget by contract: callers (the emission slice) schedule it
as a task and never await it. It filters entries by their optional
``interfaces`` list, then runs each surviving entry's shell command
sequentially, in list order, with the event payload as JSON on stdin.

Failures (non-zero exit, timeout, spawn failure) are logged to
``spctr.hooks`` and never raised: a hook must not affect the turn, the
session, or later entries in the chain.
"""
from __future__ import annotations

import asyncio
import json
import logging

from spctr.config import HookConfig
from spctr.subprocess_utils import kill_process_group, reap

logger = logging.getLogger("spctr.hooks")

#: Known lifecycle event names. ``AskUserQuestion`` is accepted as reserved
#: (valid in config) but never emitted in this increment.
EVENTS: frozenset[str] = frozenset(
    {"SessionStart", "UserPromptSubmit", "Stop", "AskUserQuestion"}
)

#: Fixed per-entry timeout in seconds (NFR: not configurable in increment 1).
HOOK_TIMEOUT_S: float = 10.0


async def run_hooks(
    hooks: list[HookConfig],
    event: str,
    payload: dict,
    interface: str | None,
) -> None:
    """Run the hook chain for one event. Fire-and-forget: callers schedule
    this as a task and never await it. Never raises. Filters entries by
    `interfaces` against the passed `interface`, runs each surviving
    entry's command through the shell with the payload JSON on stdin,
    sequentially, in list order."""
    try:
        payload_bytes = json.dumps(payload).encode("utf-8")
    except (TypeError, ValueError) as e:  # payload not JSON-serialisable — never escape
        logger.info(
            "hook chain for event %s skipped: payload not JSON serialisable: %s",
            event, e,
        )
        return
    for entry in hooks:
        if entry.interfaces is not None and interface not in entry.interfaces:
            continue
        try:
            proc = await asyncio.create_subprocess_shell(
                entry.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                # Own session/process group: on timeout we kill the group so
                # a hung command's children cannot outlive the entry.
                start_new_session=True,
            )
        except (OSError, ValueError) as e:  # spawn failed (no shell, closed loop)
            logger.info(
                "hook %r for event %s could not spawn: %s",
                entry.command, event, e,
            )
            continue
        try:
            await asyncio.wait_for(
                proc.communicate(input=payload_bytes),
                timeout=HOOK_TIMEOUT_S,
            )
            if proc.returncode != 0:
                logger.info(
                    "hook %r for event %s exited with code %d",
                    entry.command, event, proc.returncode,
                )
        except asyncio.CancelledError:
            kill_process_group(proc)
            raise
        except TimeoutError:  # asyncio.TimeoutError is TimeoutError (3.11+)
            kill_process_group(proc)
            await reap(proc)
            logger.info(
                "hook %r for event %s timed out after %ss",
                entry.command, event, HOOK_TIMEOUT_S,
            )
        except Exception as e:  # noqa: BLE001 — a hook must never escape
            kill_process_group(proc)
            await reap(proc)
            logger.info(
                "hook %r for event %s failed: %s",
                entry.command, event, e,
            )

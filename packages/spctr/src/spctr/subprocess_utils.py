"""Shared process-group kill/reap helpers for spawned subprocesses (spc-1106).

Every site that spawns a child with ``start_new_session=True`` needs the same
timeout/cancel cleanup: SIGKILL the child's whole process group, not just the
direct child, then reap the child without hanging. Killing only the direct
child would leave grandchildren alive — holding the stdout/stderr pipes open,
which makes ``proc.wait()`` block past the timeout instead of honouring it
(FR29, spc-1091), or simply outliving a timed-out or cancelled tool call
(spc-947 defect class).

``kill_process_group`` is synchronous (kill only, no wait); ``reap`` is the
bounded async wait that follows it where a site reaps. Call sites keep their
own spawn, ordering and exception handling; this module only centralises the
two operations.
"""
from __future__ import annotations

import asyncio
import os
import signal


def kill_process_group(proc: asyncio.subprocess.Process) -> None:
    """SIGKILL the child's whole process group.

    The child runs in its own session, so its PGID is the child's PID —
    ``os.getpgid`` resolves it, and takes down forked grandchildren the
    direct-child kill would leave holding the pipes open. Falls back to
    killing just the child if the group is already gone, swallowing
    ``ProcessLookupError``/``OSError`` so cleanup never raises.
    """
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except (ProcessLookupError, OSError):
            pass


async def reap(proc: asyncio.subprocess.Process) -> None:
    """Best-effort reap so the transport is cleaned up. Bounded: a killed
    shell can leave an orphaned child holding the pipes open, which makes an
    unbounded wait() hang; the exit status is not needed here.
    CancelledError must never be swallowed: it re-raises so an outside
    cancellation keeps propagating."""
    try:
        await asyncio.wait_for(proc.wait(), timeout=0.5)
    except asyncio.CancelledError:
        raise
    except Exception:
        pass

"""Shared attachment helpers for spctr chat interfaces.

Used by the Discord interface (spc-1143) and reusable by the planned
Zulip increments (spc-1142). Covers the attachment reference record,
filename sanitization, collision-safe destination resolution, the
prompt block shown to the agent, and the async download itself.

Scope note (spc-1142 slice 1): sanitization here is deliberately
minimal — strip to a safe basename with an ``attachment`` fallback.
Hostile-name hardening, the size cap and richer failure paths land in
spc-1144.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class AttachmentRef:
    """One inbound chat attachment, as seen by the agent's prompt.

    ``path`` is None when the attachment was skipped or its download
    failed; ``skipped_reason`` then carries the human-readable cause.
    """

    filename: str
    size: int
    content_type: str
    path: Path | None
    skipped_reason: str | None


def sanitize_filename(name: str) -> str:
    """Strip a client-supplied filename to a safe basename.

    ``../x.png`` and ``a/b.png`` keep only ``x.png``/``b.png``. A name
    that sanitizes to empty falls back to ``attachment``.
    """
    base = Path(name).name
    if not base:
        return "attachment"
    return base


def unique_destination(directory: Path, filename: str) -> Path:
    """Resolve a collision-free destination path in ``directory``.

    Returns ``directory/filename`` when free, otherwise the first
    ``stem-1.ext``, ``stem-2.ext`` … that does not exist yet. The caller
    writes the file with an exclusive create (``xb``) so a race between
    the existence check and the write can never overwrite a file — it
    surfaces as ``FileExistsError`` and the caller re-resolves.
    """
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while True:
        candidate = directory / f"{stem}-{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def attachment_prompt_block(refs: list[AttachmentRef]) -> str:
    """Render the attachments block appended to the agent's prompt.

    One line per reference: the absolute saved path, filename, byte
    size and content type — or, for a skipped/failed attachment, its
    filename, size, content type and the reason it was not saved.
    """
    lines = ["Attachments:"]
    for ref in refs:
        if ref.path is not None:
            lines.append(
                f"- {ref.path.resolve()} | {ref.filename} | "
                f"{ref.size} bytes | {ref.content_type}"
            )
        else:
            lines.append(
                f"- {ref.filename} | NOT SAVED ({ref.skipped_reason}) | "
                f"{ref.size} bytes | {ref.content_type}"
            )
    return "\n".join(lines)


async def download_attachment(session: Any, url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` via an aiohttp session.

    Opens the destination exclusively (``xb``) so an existing file is
    never overwritten; a race with a concurrent write raises
    ``FileExistsError`` instead. Raises on HTTP errors and timeouts —
    callers translate exceptions into a skipped ``AttachmentRef``.
    """
    async with session.get(url) as resp:
        resp.raise_for_status()
        data = await resp.read()
    with open(dest, "xb") as fh:
        fh.write(data)

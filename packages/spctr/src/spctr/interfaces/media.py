"""Shared attachment helpers for spctr chat interfaces.

Used by the Discord interface (spc-1143) and reusable by the planned
Zulip increments (spc-1142). Covers the attachment reference record,
filename sanitization, collision-safe destination resolution, the
prompt block shown to the agent, and the async download itself.

Scope note (spc-1142 slice 2, spc-1144, spc-1147): sanitization strips
every directory component — ``/`` and, because Discord clients arrive
from Windows too, ``\\`` — and falls back to ``attachment`` for a name
that sanitizes to empty or to pure dots. There is deliberately no
extension allowlist and no case folding. Destination claiming creates
the file exclusively, so a saved file is never overwritten even by a
concurrent writer; the download claims its name before streaming begins
and deletes the claimed file if the stream fails, so a failed fetch
leaves nothing behind.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# How much of the response body to buffer and write per chunk. The body
# is streamed to disk in chunks of this size (spc-1147) so a large
# attachment never accumulates in memory; it is a performance seam, not
# a configurable behavior.
CHUNK_SIZE = 64 * 1024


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

    ``../x.png``, ``a/b.png`` and ``..\\x.png`` all keep only ``x.png``:
    both separators count as directory separators, so a Windows-style
    hostile name cannot smuggle a path out of the author directory on
    POSIX, where ``Path`` treats ``\\`` as an ordinary character. A name
    that sanitizes to empty or to pure dots (``""``, ``"/"``, ``".."``,
    ``"..."``) falls back to ``attachment``, so a file is never written
    under a hidden or self-referential name. No extension allowlist, no
    case folding.
    """
    # ``replace`` before ``name`` so ``a\\b.png`` cannot survive as one
    # oddly named file on a POSIX filesystem.
    base = Path(name.replace("\\", "/")).name
    if not base.strip("."):
        return "attachment"
    return base


def unique_destination(directory: Path, filename: str) -> Path:
    """Claim a collision-free destination in ``directory``, atomically.

    Returns ``directory/filename`` when it can create it, otherwise the
    first free ``stem-1.ext``, ``stem-2.ext`` … that it creates. The
    create is exclusive (``O_CREAT | O_EXCL``), so the returned path is
    held by the caller the moment it is returned: two racing resolvers
    cannot both claim one name, and a file already on disk (an earlier
    message's attachment — the inbox persists) is never overwritten.
    The claim leaves a 0-byte placeholder; the caller writing bytes opens
    the claimed path with ``wb``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 0
    while True:
        # counter 0 is the plain name; collisions suffix before the
        # extension: ``x-1.png``, ``x-2.png`` …
        candidate = (
            directory / filename
            if counter == 0
            else directory / f"{stem}-{counter}{suffix}"
        )
        try:
            # ``O_BINARY`` keeps a Windows-hosted inbox from translating
            # bytes; it is an alias for 0 on POSIX.
            fd = os.open(
                candidate,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
            )
        except FileExistsError:
            counter += 1
            continue
        os.close(fd)
        return candidate


def attachment_prompt_block(refs: list[AttachmentRef], *, header: str) -> str:
    """Render the attachments block appended to the agent's prompt.

    ``header`` is the block's first line. It is text sent to the model,
    so the caller supplies it from configuration (mandate: no hardcoded
    message strings) — the Discord interface passes
    ``DiscordConfig.attachments_header`` (spc-1145); later interfaces
    pass their own field.

    One line per reference: the absolute saved path, filename, byte
    size and content type — or, for a skipped/failed attachment, its
    filename, size, content type and the reason it was not saved.
    """
    lines = [header]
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


async def download_attachment(session: Any, url: str, directory: Path, filename: str) -> Path:
    """Download ``url`` into ``directory`` as ``filename``; return the saved path.

    The destination is claimed first through :func:`unique_destination`
    (an exclusive create); the response body is then streamed into it in
    chunks of :data:`CHUNK_SIZE`, never buffered whole. A name already on
    disk — an earlier message's attachment, since the inbox persists — is
    therefore never overwritten, and a 0-byte body is a successful
    download of an empty file. If the stream fails after the claim (HTTP
    errors fail earlier, at ``raise_for_status``, before any claim), the
    claimed partial file is deleted so a failed download leaves no trace
    behind. Raises on HTTP errors and timeouts — callers translate
    exceptions into a skipped ``AttachmentRef``.
    """
    async with session.get(url) as resp:
        resp.raise_for_status()
        dest = unique_destination(directory, filename)
        try:
            with open(dest, "wb") as fh:
                async for chunk in resp.content.iter_chunked(CHUNK_SIZE):
                    fh.write(chunk)
        except Exception:
            dest.unlink(missing_ok=True)
            raise
    return dest

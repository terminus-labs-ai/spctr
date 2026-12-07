"""Tests for shared attachment helpers (spc.interfaces.media).

Covers sanitize_filename, unique_destination, attachment_prompt_block
and download_attachment (against a fake aiohttp session — no network).
"""
from __future__ import annotations

import asyncio
import base64
import math
import sys
from pathlib import Path

import pytest

from sr2.models import ImageBlock

from spctr.interfaces.media import (
  CHUNK_SIZE,
  AttachmentRef,
  attachment_prompt_block,
  download_attachment,
  image_blocks_for,
  is_image_content_type,
  sanitize_filename,
  unique_destination,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aiohttp_session_support import FakeSession  # noqa: E402


class _CountingAsyncIterator:
    """Async-only wrapper counting every chunk the consumer receives.

    No ``__iter__``: a synchronous ``for`` over it must raise ``TypeError``,
    like the real aiohttp contract the shared double mirrors.
    """

    def __init__(self, inner: object, session: "_CountingFakeSession") -> None:
        self._inner = inner
        self._session = session

    def __aiter__(self) -> "_CountingAsyncIterator":
        return self

    async def __anext__(self) -> bytes:
        chunk = await self._inner.__anext__()  # type: ignore[union-attr]
        self._session.delivered_chunks += 1
        return chunk


class _CountingFakeSession(FakeSession):
    """Local spc-1147 AC5 double: counts chunks delivered through the loop.

    Subclasses the shared ``FakeSession`` and wraps its
    ``iter_chunked`` result so every chunk the production
    ``download_attachment`` write loop consumes via ``__anext__`` is
    counted — delivered chunks, not merely the chunks the fake could
    produce.
    """

    def __init__(self, data: bytes = b"", **kwargs: object) -> None:
        super().__init__(data, **kwargs)
        self.delivered_chunks = 0

    def get(self, url: str) -> "object":
        resp = super().get(url)
        content = resp.content  # type: ignore[union-attr]
        real_iter_chunked = content.iter_chunked

        def counted_iter_chunked(n: int) -> _CountingAsyncIterator:
            return _CountingAsyncIterator(real_iter_chunked(n), self)

        resp.content.iter_chunked = counted_iter_chunked  # type: ignore[union-attr]
        return resp


class TestSanitizeFilename:
    def test_plain_name_unchanged(self) -> None:
        assert sanitize_filename("crash.log") == "crash.log"

    def test_parent_traversal_stripped(self) -> None:
        assert sanitize_filename("../x.png") == "x.png"

    def test_nested_path_stripped(self) -> None:
        assert sanitize_filename("a/b.png") == "b.png"

    def test_backslash_traversal_stripped(self) -> None:
        """AC3-r6: `\\` is a separator too — naive Path(name).name keeps it all."""
        assert sanitize_filename("..\\x.png") == "x.png"

    def test_backslash_nested_path_stripped(self) -> None:
        assert sanitize_filename("a\\b\\x.png") == "x.png"

    def test_mixed_separators_stripped(self) -> None:
        assert sanitize_filename("..\\a/../x.png") == "x.png"

    def test_empty_falls_back(self) -> None:
        assert sanitize_filename("") == "attachment"

    def test_dotdot_falls_back(self) -> None:
        """AC3-r5: a name that sanitizes to empty never yields an empty name."""
        assert sanitize_filename("..") == "attachment"

    def test_root_separator_falls_back(self) -> None:
        assert sanitize_filename("/") == "attachment"

    def test_backslash_only_falls_back(self) -> None:
        assert sanitize_filename("\\") == "attachment"


class TestUniqueDestination:
    def test_free_name_returned(self, tmp_path: Path) -> None:
        assert unique_destination(tmp_path, "x.png") == tmp_path / "x.png"

    def test_collision_gets_suffix(self, tmp_path: Path) -> None:
        (tmp_path / "x.png").write_bytes(b"a")
        assert unique_destination(tmp_path, "x.png") == tmp_path / "x-1.png"

    def test_suffixes_increment(self, tmp_path: Path) -> None:
        (tmp_path / "x.png").write_bytes(b"a")
        (tmp_path / "x-1.png").write_bytes(b"b")
        assert unique_destination(tmp_path, "x.png") == tmp_path / "x-2.png"

    def test_creates_directory(self, tmp_path: Path) -> None:
        d = tmp_path / "inbox" / "author"
        unique_destination(d, "x.png")
        assert d.is_dir()

    def test_earlier_file_is_never_touched(self, tmp_path: Path) -> None:
        """AC3-r4's invariant: resolving a collision leaves the old bytes."""
        first = tmp_path / "x.png"
        first.write_bytes(b"original-bytes")
        second = unique_destination(tmp_path, "x.png")
        assert second == tmp_path / "x-1.png"
        assert first.read_bytes() == b"original-bytes"

    def test_claim_is_exclusive_against_a_racing_writer(self, tmp_path: Path) -> None:
        """The returned name is created by this call, so a race cannot share it.

        A concurrent writer that wins the plain name first makes this call
        hand back ``x-1.png`` instead; either way exactly one file per name.
        """
        claimed = unique_destination(tmp_path, "x.png")
        # The claim exists on disk already (0-byte placeholder), so a second
        # resolution for the same name cannot land on it.
        assert claimed.exists()
        assert claimed.stat().st_size == 0
        assert unique_destination(tmp_path, "x.png") == tmp_path / "x-1.png"

    def test_no_extension_name_suffixes(self, tmp_path: Path) -> None:
        (tmp_path / "attachment").write_bytes(b"a")
        assert unique_destination(tmp_path, "attachment") == tmp_path / "attachment-1"


class TestAttachmentPromptBlock:
    def test_saved_ref_names_path_size_type(self) -> None:
        ref = AttachmentRef(
            filename="crash.log",
            size=1234,
            content_type="text/plain",
            path=Path("/tmp/inbox/gui/crash.log"),
            skipped_reason=None,
        )
        block = attachment_prompt_block([ref], header="Attachments:")
        assert "- /tmp/inbox/gui/crash.log | crash.log | 1234 bytes | text/plain" in block

    def test_skipped_ref_names_reason(self) -> None:
        ref = AttachmentRef(
            filename="dump.bin",
            size=999,
            content_type="application/octet-stream",
            path=None,
            skipped_reason="download failed: timeout",
        )
        block = attachment_prompt_block([ref], header="Attachments:")
        assert "dump.bin | NOT SAVED (download failed: timeout)" in block
        assert "999 bytes" in block

    def test_over_cap_ref_names_size_and_cap(self) -> None:
        """AC4-r1's rendering: filename, its size and the cap in one line."""
        ref = AttachmentRef(
            filename="huge.zip",
            size=31457280,
            content_type="application/zip",
            path=None,
            skipped_reason="over size cap: 31457280 bytes > 25 MB cap",
        )
        block = attachment_prompt_block([ref], header="Attachments:")
        assert "huge.zip | NOT SAVED" in block
        assert "31457280 bytes" in block
        assert "25 MB cap" in block

    def test_header_lands_first_line_verbatim(self) -> None:
        """spc-1145: the header is caller-supplied config text, not a literal."""
        ref = AttachmentRef(
            filename="crash.log",
            size=1234,
            content_type="text/plain",
            path=Path("/tmp/inbox/gui/crash.log"),
            skipped_reason=None,
        )
        block = attachment_prompt_block([ref], header="Anhang:")
        assert block.splitlines()[0] == "Anhang:"
        assert "Attachments:" not in block

    def test_requires_a_header(self) -> None:
        """No default header literal survives in media.py (mandate)."""
        import inspect

        with pytest.raises(TypeError):
            attachment_prompt_block([])  # type: ignore[call-arg]
        assert "Attachments:" not in inspect.getsource(attachment_prompt_block)


class _FailingSession:
    """Fake session whose request raises — stands in for an HTTP error or timeout."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def get(self, url: str) -> "_FailingResponse":
        return _FailingResponse(self._error)


class _FailingContent:
    """Content shim whose chunk iteration raises the scripted error.

    ``iter_chunked`` returns an async-only object whose ``__anext__``
    raises, matching aiohttp: the error surfaces while the stream is being
    consumed, never from a synchronous ``for``.
    """

    def __init__(self, error: Exception) -> None:
        self._error = error

    def iter_chunked(self, n: int) -> "_RaisingAsyncIterator":  # pragma: no cover - unreachable in tests
        return _RaisingAsyncIterator(self._error)


class _RaisingAsyncIterator:
    """Async iterator that raises as soon as the first chunk is requested."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def __aiter__(self) -> "_RaisingAsyncIterator":
        return self

    async def __anext__(self) -> bytes:
        raise self._error


class _FailingResponse:
    def __init__(self, error: Exception) -> None:
        self._error = error
        self.content = _FailingContent(error)

    def raise_for_status(self) -> None:
        raise self._error

    async def __aenter__(self) -> "_FailingResponse":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class _MidStreamFailingSession:
    """Fake session that fails while the body streams, after the claim.

    ``yield_chunks`` chunks arrive before the exception, so the
    destination is claimed and partially written when the failure hits.
    """

    def __init__(self, error: Exception, chunks: list[bytes]) -> None:
        self._error = error
        self._chunks = chunks

    def get(self, url: str) -> "_MidStreamFailingResponse":
        return _MidStreamFailingResponse(self._error, self._chunks)


class _MidStreamFailingContent:
    """Content shim that hands out the scripted chunks, then raises mid-stream."""

    def __init__(self, error: Exception, chunks: list[bytes]) -> None:
        self._error = error
        self._chunks = chunks

    def iter_chunked(self, n: int) -> "_MidStreamAsyncIterator":
        return _MidStreamAsyncIterator(self._chunks, self._error)


class _MidStreamAsyncIterator:
    """Async iterator yielding the given chunks and then raising ``error``."""

    def __init__(self, chunks: list[bytes], error: Exception) -> None:
        self._chunks = chunks
        self._error = error
        self._index = 0

    def __aiter__(self) -> "_MidStreamAsyncIterator":
        return self

    async def __anext__(self) -> bytes:
        if self._index >= len(self._chunks):
            raise self._error
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk


class _MidStreamFailingResponse:
    def __init__(self, error: Exception, chunks: list[bytes]) -> None:
        self.content = _MidStreamFailingContent(error, chunks)

    def raise_for_status(self) -> None:
        pass

    async def __aenter__(self) -> "_MidStreamFailingResponse":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class TestDownloadAttachment:
    def test_fetches_then_saves_under_the_requested_name(self, tmp_path: Path) -> None:
        async def run() -> Path:
            return await download_attachment(
                FakeSession(b"abc"), "http://x/f.bin", tmp_path, "f.bin"
            )

        dest = asyncio.run(run())
        assert dest == tmp_path / "f.bin"
        assert dest.read_bytes() == b"abc"

    def test_zero_byte_body_lands_as_empty_file(self, tmp_path: Path) -> None:
        """AC4-r4: an empty body is a successful download, not an error."""

        async def run() -> Path:
            return await download_attachment(
                FakeSession(b""), "http://x/empty.bin", tmp_path, "empty.bin"
            )

        dest = asyncio.run(run())
        assert dest.exists()
        assert dest.stat().st_size == 0

    def test_existing_name_is_never_overwritten(self, tmp_path: Path) -> None:
        """The inbox persists: a repeat name saves alongside, bytes intact."""
        (tmp_path / "f.bin").write_bytes(b"original")

        async def run() -> Path:
            return await download_attachment(
                FakeSession(b"new"), "http://x/f.bin", tmp_path, "f.bin"
            )

        dest = asyncio.run(run())
        assert dest == tmp_path / "f-1.bin"
        assert dest.read_bytes() == b"new"
        assert (tmp_path / "f.bin").read_bytes() == b"original"

    def test_failed_download_leaves_no_file_behind(self, tmp_path: Path) -> None:
        """AC4-r5: a fetch that raises must not claim a name or leave a stub."""
        session = _FailingSession(RuntimeError("boom"))

        async def run() -> None:
            await download_attachment(session, "http://x/f.bin", tmp_path, "f.bin")

        with pytest.raises(RuntimeError):
            asyncio.run(run())
        assert list(tmp_path.iterdir()) == []

    def test_failure_mid_stream_deletes_the_claimed_file(self, tmp_path: Path) -> None:
        """spc-1147 AC3: a stream that dies after the claim leaves no trace.

        The destination is claimed before bytes arrive, so the invariant
        now depends on cleanup: chunks are delivered, then the iterator
        raises. The claimed partial file must be deleted and the error
        must propagate unchanged.
        """
        (tmp_path / "f.bin").write_bytes(b"earlier")  # plain name taken: forces x-1 claim
        session = _MidStreamFailingSession(
            ConnectionError("stream died"), [b"partial", b"-payload"]
        )

        async def run() -> Path:
            return await download_attachment(session, "http://x/f.bin", tmp_path, "f.bin")

        with pytest.raises(ConnectionError, match="stream died"):
            asyncio.run(run())
        # The claimed partial file is gone; the earlier file is untouched,
        # and no other entry lingers in the directory.
        assert (tmp_path / "f.bin").read_bytes() == b"earlier"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["f.bin"]

    def test_multi_chunk_body_reassembles_byte_for_byte(self, tmp_path: Path) -> None:
        """spc-1147 AC5: several chunks are written, in order, as one file.

        The payload spans two full production ``CHUNK_SIZE`` chunks plus a
        remainder, so the real ``iter_chunked(CHUNK_SIZE)`` contract of the
        shared double delivers three chunks through the download path. The
        counting double pins that chunk COUNT, not just the bytes: a
        single-giant-chunk delivery would reassemble byte-identical but
        must fail the exact-count assertion.
        """
        payload = bytes(range(256)) * ((2 * CHUNK_SIZE // 256) + 1)

        session = _CountingFakeSession(payload)

        async def run() -> Path:
            return await download_attachment(
                session,
                "http://x/big.bin",
                tmp_path,
                "big.bin",
            )

        dest = asyncio.run(run())
        assert dest == tmp_path / "big.bin"
        assert dest.read_bytes() == payload
        assert len(payload) > 2 * CHUNK_SIZE  # genuinely multi-chunk
        # spc-1147 AC5: the production write loop consumed exactly ceil of
        # CHUNK_SIZE-sized chunks — with this payload, three.
        assert session.delivered_chunks == math.ceil(len(payload) / CHUNK_SIZE)
        assert session.delivered_chunks == 3
        assert session.delivered_chunks > 1


# ---------------------------------------------------------------------------
# Vision passthrough (spc-1149): image refs become base64 ImageBlocks, and
# the prompt block carries a capability note in both directions.
# ---------------------------------------------------------------------------

def _image_ref(tmp_path: Path, name: str = "pose.png", data: bytes = b"png-bytes") -> AttachmentRef:
    path = tmp_path / name
    path.write_bytes(data)
    return AttachmentRef(
        filename=name,
        size=len(data),
        content_type="image/png",
        path=path,
        skipped_reason=None,
    )


def _text_ref() -> AttachmentRef:
    return AttachmentRef(
        filename="crash.log",
        size=10,
        content_type="text/plain",
        path=Path("/tmp/inbox/gui/crash.log"),
        skipped_reason=None,
    )


class TestIsImageContentType:
    def test_image_types_match(self) -> None:
        assert is_image_content_type("image/png")
        assert is_image_content_type("image/jpeg")

    def test_non_images_do_not(self) -> None:
        assert not is_image_content_type("text/plain")
        assert not is_image_content_type("application/octet-stream")

    def test_case_insensitive(self) -> None:
        assert is_image_content_type("Image/PNG")


class TestImageBlocksFor:
    def test_saved_image_ref_loads_as_block(self, tmp_path: Path) -> None:
        ref = _image_ref(tmp_path)
        blocks = image_blocks_for([ref])
        assert len(blocks) == 1
        assert isinstance(blocks[0], ImageBlock)
        assert blocks[0].media_type == "image/png"
        assert base64.b64decode(blocks[0].data) == b"png-bytes"

    def test_non_image_refs_are_skipped(self, tmp_path: Path) -> None:
        assert image_blocks_for([_text_ref()]) == []

    def test_skipped_refs_are_skipped(self) -> None:
        ref = AttachmentRef(
            filename="x.png", size=1, content_type="image/png",
            path=None, skipped_reason="no download URL",
        )
        assert image_blocks_for([ref]) == []

    def test_unreadable_file_is_skipped_not_raised(self, tmp_path: Path) -> None:
        ref = AttachmentRef(
            filename="gone.png", size=1, content_type="image/png",
            path=tmp_path / "gone.png", skipped_reason=None,
        )
        assert image_blocks_for([ref]) == []

    def test_multiple_images_keep_order(self, tmp_path: Path) -> None:
        refs = [
            _image_ref(tmp_path, "a.png", b"first"),
            _text_ref(),
            _image_ref(tmp_path, "b.png", b"second"),
        ]
        blocks = image_blocks_for(refs)
        assert [base64.b64decode(b.data) for b in blocks] == [b"first", b"second"]


class TestPromptBlockVisionNotes:
    def test_vision_model_with_images_notes_pixels_visible(self, tmp_path: Path) -> None:
        block = attachment_prompt_block(
            [_image_ref(tmp_path)], header="Attachments:", vision=True, image_count=1
        )
        assert "vision content" in block
        assert "you can see the pixels" in block

    def test_non_vision_model_notes_pixels_invisible(self, tmp_path: Path) -> None:
        block = attachment_prompt_block(
            [_image_ref(tmp_path)], header="Attachments:", vision=False, image_count=1
        )
        assert "no vision" in block
        assert "cannot see their pixels" in block

    def test_no_images_adds_no_note(self, tmp_path: Path) -> None:
        block = attachment_prompt_block(
            [_text_ref()], header="Attachments:", vision=True, image_count=0
        )
        assert "pixels" not in block

    def test_vision_kwargs_default_off(self, tmp_path: Path) -> None:
        block = attachment_prompt_block([_image_ref(tmp_path)], header="Attachments:")
        assert "pixels" not in block

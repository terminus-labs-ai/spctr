"""Tests for shared attachment helpers (spc.interfaces.media).

Covers sanitize_filename, unique_destination, attachment_prompt_block
and download_attachment (against a fake aiohttp session — no network).
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from spctr.interfaces.media import (
  AttachmentRef,
  attachment_prompt_block,
  download_attachment,
  sanitize_filename,
  unique_destination,
)


class TestSanitizeFilename:
    def test_plain_name_unchanged(self) -> None:
        assert sanitize_filename("crash.log") == "crash.log"

    def test_parent_traversal_stripped(self) -> None:
        assert sanitize_filename("../x.png") == "x.png"

    def test_nested_path_stripped(self) -> None:
        assert sanitize_filename("a/b.png") == "b.png"

    def test_empty_falls_back(self) -> None:
        assert sanitize_filename("") == "attachment"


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


class TestAttachmentPromptBlock:
    def test_saved_ref_names_path_size_type(self) -> None:
        ref = AttachmentRef(
            filename="crash.log",
            size=1234,
            content_type="text/plain",
            path=Path("/tmp/inbox/gui/crash.log"),
            skipped_reason=None,
        )
        block = attachment_prompt_block([ref])
        assert "- /tmp/inbox/gui/crash.log | crash.log | 1234 bytes | text/plain" in block

    def test_skipped_ref_names_reason(self) -> None:
        ref = AttachmentRef(
            filename="dump.bin",
            size=999,
            content_type="application/octet-stream",
            path=None,
            skipped_reason="download failed: timeout",
        )
        block = attachment_prompt_block([ref])
        assert "dump.bin | NOT SAVED (download failed: timeout)" in block
        assert "999 bytes" in block


class _FakeResponse:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        pass

    async def read(self) -> bytes:
        return self._data

    async def __aenter__(self) -> "_FakeResponse":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakeSession:
    """Fake aiohttp session serving fixed bytes — no network."""

    def __init__(self, data: bytes = b"file-bytes") -> None:
        self._data = data

    async def __aenter__(self) -> "_FakeSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def get(self, url: str) -> _FakeResponse:
        return _FakeResponse(self._data)


class TestDownloadAttachment:
    def test_writes_bytes_exclusively(self, tmp_path: Path) -> None:
        dest = tmp_path / "f.bin"

        async def run() -> None:
            await download_attachment(_FakeSession(b"abc"), "http://x/f.bin", dest)

        asyncio.run(run())
        assert dest.read_bytes() == b"abc"

    def test_never_overwrites_existing(self, tmp_path: Path) -> None:
        dest = tmp_path / "f.bin"
        dest.write_bytes(b"original")

        async def run() -> None:
            await download_attachment(_FakeSession(b"new"), "http://x/f.bin", dest)

        with pytest.raises(FileExistsError):
            asyncio.run(run())
        assert dest.read_bytes() == b"original"

"""Shared fake aiohttp session/response doubles for the spctr test modules (spc-1146).

``test_media.py`` and ``test_discord_interface.py`` each hand-rolled their own
``_FakeSession``/``_FakeResponse`` aiohttp doubles with divergent shapes; this
module is the single definition. Import it as a plain top-level module, as
``reminders_turn_support`` is: ``tests/__init__.py`` puts the tests directory on
``sys.path`` via pytest's rootdir-based
``consider_namespace_packages``/rootdir insertion, and the sibling test modules
import it the same way.

``FakeSession`` serves fixed bytes and covers both usage shapes at once:
direct construction with explicit bytes (``FakeSession(b"abc")``, as
``test_media.py`` passes one into ``download_attachment``) and use as the
replacement class patched over the real ``aiohttp.ClientSession`` (the
constructor swallows whatever arguments production code passes and serves the
module default, as ``test_discord_interface.py`` requires).
"""
from __future__ import annotations


class AsyncChunkIterator:
    """Async-only chunk iterator mirroring aiohttp's ``AsyncStreamIterator``.

    ``resp.content.iter_chunked(n)`` answers an object with
    ``__aiter__``/``__anext__`` and *no* ``__iter__``, so a synchronous
    ``for`` over it raises ``TypeError`` (spc-1147). The fake reproduces
    that exactly — it must not be sync-iterable, or it could not catch an
    ``async for`` → ``for`` regression in production code.
    """

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self._index = 0

    def __aiter__(self) -> "AsyncChunkIterator":
        return self

    async def __anext__(self) -> bytes:
        if self._index >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk


class FakeContent:
    """Emulates aiohttp's ``resp.content`` chunked-read surface (spc-1147)."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def iter_chunked(self, n: int) -> AsyncChunkIterator:
        chunks = [self._data[i : i + n] for i in range(0, len(self._data), n)]
        return AsyncChunkIterator(chunks)


class FakeResponse:
    """Fake aiohttp response serving fixed bytes.

    Carries both consumption surfaces of the real response: ``read()`` and
    the chunked ``content`` stream (spc-1147 moved ``download_attachment``
    to the latter; ``content.iter_chunked`` yields an async-only iterator,
    like real aiohttp).
    """

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.content = FakeContent(data)

    def raise_for_status(self) -> None:
        pass

    async def read(self) -> bytes:
        return self._data

    async def __aenter__(self) -> "FakeResponse":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class FakeSession:
    """Fake aiohttp session serving fixed bytes — no network.

    ``data`` may be omitted when the class stands in for the real
    ``aiohttp.ClientSession`` under ``patch``: extra keyword arguments
    (production passes ``timeout=``) are ignored and ``get`` serves the
    module default bytes.
    """

    def __init__(self, data: bytes = b"attachment-bytes", **kwargs: object) -> None:
        self._data = data

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def get(self, url: str) -> FakeResponse:
        return FakeResponse(self._data)

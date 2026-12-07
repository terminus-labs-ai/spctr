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


class FakeResponse:
    """Fake aiohttp response serving fixed bytes."""

    def __init__(self, data: bytes) -> None:
        self._data = data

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
    ``aiohttp.ClientSession`` under ``patch``: the constructor then ignores
    its arguments (production passes a ``timeout=`` keyword) and ``get``
    serves the module default bytes.
    """

    def __init__(self, data: bytes = b"attachment-bytes", **kwargs: object) -> None:
        self._data = data

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def get(self, url: str) -> FakeResponse:
        return FakeResponse(self._data)

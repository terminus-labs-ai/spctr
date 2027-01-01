"""Session map — endpoint session keys to spctr Sessions.

SR2 owns the conversation. The map holds Session handles created lazily
through the given factory (the shared Runtime's public seam, spctr-47) and
never a copy of any history: spctr does not keep its own record of the
conversation — SR2 loads each frame's turns from the shared store.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

# Called with the SR2 frame id, returns a session-like object the runner
# drives (the real factory is Agent.create_session).
SessionFactory = Callable[[str], Any]


class SessionMap:
    """Maps an endpoint session key to its session, creating on first use."""

    def __init__(self, factory: SessionFactory) -> None:
        self._factory = factory
        self._sessions: dict[str, Any] = {}

    def get_or_create(self, frame_id: str) -> Any:
        """The session for ``frame_id``.

        The frame id is what SR2 loads the conversation from, so a reused
        id continues its conversation and an unknown id starts fresh.
        """
        if frame_id not in self._sessions:
            self._sessions[frame_id] = self._factory(frame_id)
        return self._sessions[frame_id]

    def created(self) -> list[str]:
        """Frame ids that have a session so far."""
        return list(self._sessions)

    def history(self, frame_id: str) -> list[dict[str, str]]:
        """The session's prior turns as ``{role, text}`` pairs (FR-2 replay).

        The conversation lives in the SR2 shared store; the session reads
        it through its public ``history`` property (spctr-47), and this
        map only renders it for the attach stream. Messages without text
        content (pure tool blocks) are skipped. Safe to call on an unknown
        frame id: the session is created lazily, as on any other access.
        """
        session = self.get_or_create(frame_id)
        history = getattr(session, "history", None)
        if history is None:
            return []
        pairs: list[dict[str, str]] = []
        for message in history:
            role = getattr(message, "role", None)
            content = getattr(message, "content", None)
            if not isinstance(content, list):
                continue
            text = "".join(
                getattr(part, "text", "")
                for part in content
                if getattr(part, "type", None) == "text"
            )
            if role in ("user", "assistant") and text:
                pairs.append({"role": role, "text": text})
        return pairs

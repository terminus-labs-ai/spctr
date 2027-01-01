"""Endpoint configuration — every behaviour a deployment may vary.

Lives as the ``serve:`` block of the same YAML config the agent loads
(the entry point reads the slice; the agent tiers go to ``SpctrConfig``).
No message or threshold in the endpoint is hardcoded.
"""
from __future__ import annotations

import os
import re

from pydantic import BaseModel, field_validator

_VAR_RE = re.compile(r"\$\{([^}]+)\}")


def _resolve_env(raw: str) -> str:
    """Resolve ``${VAR}`` tokens in a string using os.environ.

    Unresolved tokens are left as-is (non-fatal for token strings).
    """
    return _VAR_RE.sub(
        lambda match: os.environ.get(match.group(1), match.group(0)), raw
    )


class ServeConfig(BaseModel):
    """Configuration for the OpenAI-compatible endpoint.

    Attributes:
        token: Static bearer token (dec-1374). ``${VAR}`` tokens resolve
               from the environment. An empty token denies every request
               (fail closed): the server never serves unauthenticated
               traffic just because no token was set.
        host: Interface to bind. The tailnet IP for a deployed persona.
        port: TCP port to bind.
        default_session_id: Conversation used when a request carries no
               ``X-Session-Id`` header (FR-2: one default session).
        frame_prefix: Prefix for the SR2 frame id derived from a session
               key, so endpoint conversations are namespaced in the shared
               store (``<prefix>-<session key>``).
        model_name: Value of the response ``model`` field when the request
               does not name one.
        invalid_json_error: 400 message for a body that does not parse.
        missing_messages_error: 400 message for a body without ``messages``.
        no_user_message_error: 400 message when no user message carries
               non-empty text.
        unauthorized_error: 401 message for a wrong or absent bearer token.
        turn_error: 500 message when the agent turn fails; the response
               never carries exception detail.
        turn_in_flight_error: 409 message when a second send targets a
               session with a turn in flight. ``{session}`` is replaced
               with the endpoint session key.
        no_turn_error: 409 message when interrupt is requested with no
               turn in flight. ``{session}`` is replaced with the key.
    """

    token: str = ""
    host: str = "127.0.0.1"
    port: int = 8080
    default_session_id: str = "default"
    frame_prefix: str = "openai"
    model_name: str = "spctr"
    invalid_json_error: str = "Request body is not valid JSON."
    missing_messages_error: str = "Request body must include a 'messages' array."
    no_user_message_error: str = "Request must include a non-empty user message."
    unauthorized_error: str = "Invalid or missing API key."
    turn_error: str = "The agent failed to complete this turn."
    turn_in_flight_error: str = (
        "A turn is already in flight for session {session}."
    )
    no_turn_error: str = "No turn is in flight for session {session}."

    @field_validator("token", mode="before")
    @classmethod
    def _resolve_token_env(cls, v: str) -> str:
        """Resolve ${VAR} tokens in the bearer token."""
        if isinstance(v, str):
            return _resolve_env(v)
        return v

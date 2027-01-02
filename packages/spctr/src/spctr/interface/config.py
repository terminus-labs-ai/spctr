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
        turn_in_flight_error: 409 message when a send arrives while a turn
               is in flight on that session (FR-6).
        no_turn_in_flight_error: 409 message for an interrupt with no turn
               in flight (FR-5).
        pwa_*: User-facing phone PWA strings (FR-7). Defaults preserve the
               original shell; the app fetches them from /app/config.json.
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
    turn_in_flight_error: str = "A turn is already in flight on this session."
    no_turn_in_flight_error: str = "No turn in flight."

    # Phone PWA strings (spctr-182). These are deliberately flat serve:
    # fields, like the other endpoint messages. The session placeholder and
    # the client's empty-session fallback both use default_session_id.
    pwa_title: str = "spctr remote"
    pwa_heading: str = "spctr remote"
    pwa_settings_heading: str = "Connection settings"
    pwa_token_label: str = "API token"
    pwa_token_placeholder: str = "Bearer token"
    pwa_session_label: str = "Session key"
    pwa_save_label: str = "Save & connect"
    pwa_message_placeholder: str = "Message"
    pwa_send_label: str = "Send"
    pwa_interrupt_label: str = "Stop"
    pwa_status_offline: str = "offline"
    pwa_status_settings_needed: str = "settings needed"
    pwa_status_connecting: str = "connecting"
    pwa_status_auth_failed: str = "auth failed"
    pwa_status_live: str = "live"
    pwa_status_idle: str = "idle"
    pwa_status_disconnected: str = "disconnected"
    pwa_prompt_settings: str = "Enter your token and session key to connect."
    pwa_error_token_required: str = "A token is required."
    pwa_error_turn_failed: str = "turn failed"
    pwa_error_send_failed: str = "Send failed ({status})"
    pwa_error_send_network: str = "Send failed: network error"
    pwa_error_interrupt_network: str = "Interrupt failed: network error"
    pwa_tool_start_format: str = "→ {name}"
    pwa_tool_result_format: str = "← {name}: {summary}"
    pwa_manifest_name: str = "spctr remote"
    pwa_manifest_short_name: str = "spctr"
    pwa_manifest_description: str = (
        "Watch and steer a spctr session from your phone."
    )

    def pwa_strings(self) -> dict[str, str]:
        """The client-facing strings, without credentials or endpoints.

        Template fields use the same names as :class:`ServeConfig`; the
        session placeholder and the app's default session value are the
        configured ``default_session_id``.
        """
        strings = {
            key: value
            for key, value in self.model_dump().items()
            if key.startswith("pwa_")
        }
        strings["pwa_default_session"] = self.default_session_id
        return strings

    @field_validator("token", mode="before")
    @classmethod
    def _resolve_token_env(cls, v: str) -> str:
        """Resolve ${VAR} tokens in the bearer token."""
        if isinstance(v, str):
            return _resolve_env(v)
        return v

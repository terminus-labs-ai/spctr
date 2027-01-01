"""The OpenAI-compatible chat-completions endpoint (afterlife-54, FR-1).

``POST /v1/chat/completions``: agent-as-model. One request drives one full
spctr agent turn (tool use included); the response body carries the agent's
final message in OpenAI response shape. Companion markup is stripped before
the response leaves (dec-1378); the ``X-Session-Id`` header selects the
conversation (FR-2); auth is a static bearer token (dec-1374).

The turn itself is owned by a per-session :class:`SessionHub`, not by the
HTTP handler.  A requester disconnect therefore does not cancel the turn
(spctr-179, FR-4).  ``POST /v1/sessions/{key}/interrupt`` explicitly ends an
in-flight turn, and a second send to a busy session receives a 409.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

from aiohttp import web

from spctr.interface.agent_adapter import TurnRunner
from spctr.interface.auth import is_authorized
from spctr.interface.config import ServeConfig
from spctr.interface.hub import SessionHub, TurnBusyError
from spctr.interface.markup import StreamingMarkupStripper, extract_companion_markup
from spctr.interface.sessions import SessionFactory, SessionMap

logger = logging.getLogger("spctr.interface.server")

# OpenAI chat-completions protocol vocabulary — response shape, not prose.
_OBJECT_CHAT_COMPLETIONS = "chat.completions"
_OBJECT_CHUNK = "chat.completion.chunk"
_ROLE_ASSISTANT = "assistant"
_FINISH_STOP = "stop"
_ERROR_REQUEST = "invalid_request_error"
_ERROR_AUTH = "authentication_error"
_ERROR_SERVER = "server_error"

_CONTENT_TYPE_SSE = "text/event-stream"
_SSE_DONE: bytes = b"data: [DONE]\n\n"

_SESSION_HEADER = "X-Session-Id"

# Typed application keys (aiohttp AppKey) for the endpoint's collaborators.
_CONFIG_KEY: web.AppKey[ServeConfig] = web.AppKey("config", ServeConfig)
_SESSIONS_KEY: web.AppKey[SessionMap] = web.AppKey("sessions", SessionMap)
_RUNNER_KEY: web.AppKey[TurnRunner] = web.AppKey("runner", TurnRunner)
_HUB_KEY: web.AppKey[SessionHub] = web.AppKey("hub", SessionHub)


def create_app(
    config: ServeConfig,
    session_factory: SessionFactory,
    runner: TurnRunner,
) -> web.Application:
    """Build the endpoint application.

    Args:
        config: The ServeConfig in force (messages, token, session keys).
        session_factory: Creates a session per SR2 frame id — the real one
            through the shared Runtime; tests stand a fake in.
        runner: Drives one agent turn on a session.
    """
    app = web.Application()
    hub = SessionHub()
    app[_CONFIG_KEY] = config
    app[_SESSIONS_KEY] = SessionMap(session_factory)
    app[_RUNNER_KEY] = runner
    app[_HUB_KEY] = hub
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_post("/v1/sessions/{key}/interrupt", handle_interrupt)

    async def _close_hub(app: web.Application) -> None:
        await hub.aclose()

    app.on_cleanup.append(_close_hub)
    return app


def _error_body(message: str, error_type: str) -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type}}


def _extract_user_text(messages: Any) -> str | None:
    """The last user message's text (string content, or its text parts)."""
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
    return None


async def handle_chat_completions(request: web.Request) -> web.Response:
    config: ServeConfig = request.app[_CONFIG_KEY]
    if not is_authorized(config, request.headers):
        return web.json_response(
            _error_body(config.unauthorized_error, _ERROR_AUTH),
            status=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        body = await request.json()
    except Exception:
        return web.json_response(
            _error_body(config.invalid_json_error, _ERROR_REQUEST), status=400
        )
    if not isinstance(body, dict) or "messages" not in body:
        return web.json_response(
            _error_body(config.missing_messages_error, _ERROR_REQUEST),
            status=400,
        )
    user_text = _extract_user_text(body["messages"])
    if not user_text or not user_text.strip():
        return web.json_response(
            _error_body(config.no_user_message_error, _ERROR_REQUEST),
            status=400,
        )

    session_key = request.headers.get(_SESSION_HEADER) or config.default_session_id
    frame_id = f"{config.frame_prefix}-{session_key}"
    model = body.get("model") or config.model_name
    sessions: SessionMap = request.app[_SESSIONS_KEY]
    runner: TurnRunner = request.app[_RUNNER_KEY]
    hub: SessionHub = request.app[_HUB_KEY]
    session = sessions.get_or_create(frame_id)
    try:
        await hub.start_turn(session_key, session, runner, user_text)
    except TurnBusyError:
        return web.json_response(
            _error_body(
                config.turn_in_flight_error.format(session=session_key),
                _ERROR_REQUEST,
            ),
            status=409,
        )

    if body.get("stream"):
        return await _streamed_completion(
            request, config, hub, session_key, model
        )

    final_text, status = await _wait_for_turn(hub, session_key)
    if status == "error":
        # The hub logged the traceback server-side.  The response carries
        # only the configured message, never exception detail.
        return web.json_response(
            _error_body(config.turn_error, _ERROR_SERVER), status=500
        )

    clean_text, tags = extract_companion_markup(final_text)
    return web.json_response(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": _OBJECT_CHAT_COMPLETIONS,
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": _ROLE_ASSISTANT, "content": clean_text},
                    "finish_reason": _FINISH_STOP,
                }
            ],
            # Side-channel (dec-1384): markup lifted out of the text, for
            # the companion server's emotion frames.
            "emotion_tags": [list(tag) for tag in tags],
        }
    )


async def handle_interrupt(request: web.Request) -> web.Response:
    """Explicitly cancel the session's in-flight turn (FR-5)."""
    config: ServeConfig = request.app[_CONFIG_KEY]
    if not is_authorized(config, request.headers):
        return web.json_response(
            _error_body(config.unauthorized_error, _ERROR_AUTH),
            status=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
    session_key = request.match_info["key"]
    hub: SessionHub = request.app[_HUB_KEY]
    if await hub.interrupt(session_key):
        return web.json_response({"interrupted": True})
    return web.json_response(
        _error_body(
            config.no_turn_error.format(session=session_key), _ERROR_REQUEST
        ),
        status=409,
    )


async def _wait_for_turn(
    hub: SessionHub, session_key: str
) -> tuple[str, str]:
    """Wait for a hub turn and return its final text and terminal status."""
    final_text = ""
    status = "completed"
    async for event in hub.subscribe(session_key):
        if event.get("type") == "turn_end":
            final_text = event.get("text", "")
            status = event.get("status", "completed")
            break
    return final_text, status


def _sse(payload: dict[str, Any]) -> bytes:
    """One SSE data frame."""
    return f"data: {json.dumps(payload)}\n\n".encode()


async def _streamed_completion(
    request: web.Request,
    config: ServeConfig,
    hub: SessionHub,
    session_key: str,
    model: str,
) -> web.StreamResponse:
    """Stream one hub-owned turn as OpenAI SSE chunks.

    The requester is just one subscriber.  If it disconnects, only its
    subscription ends; the hub-owned turn continues and remains replayable.
    """
    response = web.StreamResponse(status=200)
    response.content_type = _CONTENT_TYPE_SSE
    await response.prepare(request)
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    stripper = StreamingMarkupStripper()

    def _chunk(delta: dict[str, Any], finish_reason: str | None = None) -> bytes:
        return _sse(
            {
                "id": completion_id,
                "object": _OBJECT_CHUNK,
                "created": created,
                "model": model,
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish_reason}
                ],
            }
        )

    try:
        # OpenAI shape: the first chunk names the role.
        await response.write(_chunk({"role": _ROLE_ASSISTANT, "content": ""}))
        async for event in hub.subscribe(session_key):
            event_type = event.get("type")
            if event_type == "text_delta":
                text = stripper.feed(event.get("text", ""))
                if text:
                    await response.write(_chunk({"content": text}))
            elif event_type == "turn_end":
                tail = stripper.flush()
                if tail:
                    await response.write(_chunk({"content": tail}))
                if event.get("status") == "error":
                    # No exception detail leaves the server: the stream
                    # carries only the configured message.
                    await response.write(
                        _sse(
                            {
                                "error": {
                                    "message": config.turn_error,
                                    "type": _ERROR_SERVER,
                                }
                            }
                        )
                    )
                else:
                    await response.write(_chunk({}, _FINISH_STOP))
                await response.write(_SSE_DONE)
                await response.write_eof()
                return response
    except asyncio.CancelledError:
        # Handler cancellation ends only this subscriber.  The hub task is
        # independent and continues the turn server-side.
        raise
    except ConnectionError:
        logger.info("client disconnected mid-stream")
    except Exception:
        logger.exception("agent turn failed during streaming")
        try:
            await response.write(
                _sse({"error": {"message": config.turn_error, "type": _ERROR_SERVER}})
            )
            await response.write(_SSE_DONE)
            await response.write_eof()
        except (ConnectionError, asyncio.CancelledError):
            pass
    return response

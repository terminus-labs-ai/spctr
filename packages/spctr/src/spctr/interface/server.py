"""The OpenAI-compatible chat-completions endpoint (afterlife-54, FR-1).

``POST /v1/chat/completions``: agent-as-model. One request drives one full
spctr agent turn (tool use included); the response body carries the agent's
final message in OpenAI response shape. Companion markup is stripped before
the response leaves (dec-1378); the ``X-Session-Id`` header selects the
conversation (FR-2); auth is a static bearer token (dec-1374).

Turns run under the per-session :class:`SessionHub` (spctr-192): the turn is
a hub-owned task, so a requester disconnect never cancels it (FR-4), every
subscriber of the session sees the turn's events (FR-1/FR-3), a second send
to a session with a turn in flight gets a 409 (FR-6), and
``POST /v1/sessions/{key}/interrupt`` is the only server-side cancel (FR-5).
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
from spctr.interface.hub import SessionHub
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
    app[_CONFIG_KEY] = config
    app[_SESSIONS_KEY] = SessionMap(session_factory)
    app[_RUNNER_KEY] = runner
    app[_HUB_KEY] = SessionHub()
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_post("/v1/sessions/{key}/interrupt", handle_interrupt)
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

    # FR-6 single-flight: a second send to this session is rejected; the
    # running turn and its subscribers are untouched. The guard is per
    # session key and clears with the turn.
    if hub.in_flight(session_key):
        return web.json_response(
            _error_body(
                f"{config.turn_in_flight_error} (session: {session_key})",
                _ERROR_REQUEST,
            ),
            status=409,
        )

    session = sessions.get_or_create(frame_id)
    if body.get("stream"):
        return await _streamed_completion(
            request, config, hub, session_key, session, runner, user_text, model
        )

    # The turn runs under the hub; the response waits on its completion.
    state = await hub.start_turn(session_key, session, runner, user_text)
    await state.done
    if state.error is not None:
        # No exception detail leaves the server: the response carries only
        # the configured message; the traceback goes to the server log.
        return web.json_response(
            _error_body(config.turn_error, _ERROR_SERVER), status=500
        )

    clean_text, tags = extract_companion_markup(state.final_text)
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
    """FR-5: cancel the in-flight turn of one session, from any client."""
    config: ServeConfig = request.app[_CONFIG_KEY]
    if not is_authorized(config, request.headers):
        return web.json_response(
            _error_body(config.unauthorized_error, _ERROR_AUTH),
            status=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
    session_key = request.match_info["key"]
    hub: SessionHub = request.app[_HUB_KEY]
    interrupted = await hub.interrupt(session_key)
    if not interrupted:
        return web.json_response(
            _error_body(config.no_turn_in_flight_error, _ERROR_REQUEST),
            status=409,
        )
    logger.info("interrupt requested for session %r", session_key)
    return web.json_response({"interrupted": True})


def _sse(payload: dict[str, Any]) -> bytes:
    """One SSE data frame."""
    return f"data: {json.dumps(payload)}\n\n".encode()


async def _streamed_completion(
    request: web.Request,
    config: ServeConfig,
    hub: SessionHub,
    session_key: str,
    session: Any,
    runner: TurnRunner,
    user_text: str,
    model: str,
) -> web.StreamResponse:
    """The same path with ``"stream": true`` — SSE (afterlife-55, AC2).

    Emits OpenAI chat-completion chunk objects as the turn produces text
    and terminates with ``data: [DONE]``. Companion markup is stripped on
    the way out, even when a tag straddles delta boundaries.

    The turn itself is a hub-owned task (FR-4): a client disconnect can
    close this response writer without cancelling the run server-side.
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

    # Subscribe to the hub before starting the turn so no event is missed.
    # The 409 guard guarantees the session was idle, so the replay buffer
    # is empty and the subscription yields only this turn's live events.
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    hub._subscribers.setdefault(session_key, []).append(queue)  # noqa: SLF001
    state = await hub.start_turn(session_key, session, runner, user_text)

    try:
        # OpenAI shape: the first chunk names the role.
        await response.write(_chunk({"role": _ROLE_ASSISTANT, "content": ""}))
        while True:
            event = await queue.get()
            etype = event.get("type")
            if etype == "text_delta":
                text = stripper.feed(event.get("text", ""))
                if text:
                    await response.write(_chunk({"content": text}))
            elif etype == "turn_end":
                break
            elif etype == "error":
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
        tail = stripper.flush()
        if tail:
            await response.write(_chunk({"content": tail}))
        await response.write(_chunk({}, _FINISH_STOP))
        await response.write(_SSE_DONE)
        await response.write_eof()
    except (asyncio.CancelledError, ConnectionError):
        # Client disconnect: the response writer stops, but the hub-owned
        # turn keeps running server-side (FR-4).
        logger.info("client disconnected mid-stream; turn continues")
    finally:
        subscribers = hub._subscribers.get(session_key)  # noqa: SLF001
        if subscribers is not None and queue in subscribers:
            subscribers.remove(queue)
    return response

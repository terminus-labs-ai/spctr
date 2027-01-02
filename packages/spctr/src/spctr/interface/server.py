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
import html
import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any

from aiohttp import web

from spctr.interface.agent_adapter import TurnRunner
from spctr.interface.auth import is_authorized
from spctr.interface.config import ServeConfig
from spctr.interface.hub import SessionHub
from spctr.interface.markup import StreamingMarkupStripper, extract_companion_markup
from spctr.interface.sessions import SessionFactory, SessionMap

logger = logging.getLogger("spctr.interface.server")

# FR-7: the phone PWA is a static, installable app served by spctr itself.
# The shell is unauthenticated (the token never appears in a URL; the shell
# is useless without it) and every asset resolves under /app/.
_STATIC_DIR = Path(__file__).with_name("static")
_PWA_PLACEHOLDER_RE = re.compile(r"\{\{ (pwa_[a-z_]+) \}\}")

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
    app.router.add_get("/v1/sessions/{key}/stream", handle_attach_stream)
    # FR-7: unauthenticated static shell at /app/ (the directory URL
    # serves index.html; unknown asset paths fall through to a 404).
    app.router.add_get("/app/", handle_static_index)
    app.router.add_get("/app/config.json", handle_static_config)
    app.router.add_get("/app/manifest.webmanifest", handle_static_manifest)
    app.router.add_static("/app/", _STATIC_DIR)
    return app


def _pwa_substitutions(config: ServeConfig) -> dict[str, str]:
    """Escaped values for the HTML shell template."""
    substitutions = config.pwa_strings()
    return {
        key: html.escape(value, quote=True)
        for key, value in substitutions.items()
    }


def _pwa_config(config: ServeConfig) -> dict[str, str]:
    """Public presentation values; never the bearer token."""
    strings = config.pwa_strings()
    strings["default_session"] = config.default_session_id
    strings["model_name"] = config.model_name
    return strings


def _pwa_config_json(config: ServeConfig) -> str:
    """JSON safe for an HTML script raw-text element."""
    return (
        json.dumps(_pwa_config(config))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


async def handle_static_index(request: web.Request) -> web.Response:
    """FR-7: the configured PWA shell, served unauthenticated at /app/."""
    config: ServeConfig = request.app[_CONFIG_KEY]
    template = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
    substitutions = _pwa_substitutions(config)
    substitutions["pwa_config_json"] = _pwa_config_json(config)
    template = _PWA_PLACEHOLDER_RE.sub(
        lambda match: substitutions[match.group(1)], template
    )
    return web.Response(text=template, content_type="text/html")


async def handle_static_config(request: web.Request) -> web.Response:
    """Public PWA presentation strings; never the bearer token."""
    config: ServeConfig = request.app[_CONFIG_KEY]
    return web.json_response(_pwa_config(config))


async def handle_static_manifest(request: web.Request) -> web.Response:
    """The install manifest with the configured display strings."""
    config: ServeConfig = request.app[_CONFIG_KEY]
    template = (_STATIC_DIR / "manifest.webmanifest").read_text(encoding="utf-8")
    for key in ("name", "short_name", "description"):
        placeholder = "{{ pwa_manifest_" + key + " }}"
        template = template.replace(
            placeholder, json.dumps(getattr(config, "pwa_manifest_" + key))
        )
    return web.Response(
        text=template, content_type="application/manifest+json"
    )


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


def _parse_last_event_id(value: str | None) -> int | None:
    """The SSE ``Last-Event-ID`` header as an int seq, or None.

    A missing or unparseable header means a fresh attach (replay from the
    start); it never blocks the stream.
    """
    if value is None:
        return None
    try:
        return int(value.strip())
    except ValueError:
        return None


def _sse_frame(event: dict[str, Any]) -> bytes:
    """One attach-stream SSE frame: ``id: <seq>`` plus the JSON data."""
    return (
        f"id: {event['seq']}\n"
        f"data: {json.dumps(event)}\n\n"
    ).encode()


async def handle_attach_stream(request: web.Request) -> web.StreamResponse:
    """FR-2: the attach stream — replay, then live, per-session seq order.

    ``GET /v1/sessions/{key}/stream`` (SSE, bearer auth). The first frame
    is a ``history`` event carrying the session's prior turns as
    ``{role, text}`` pairs from the SR2 store (sent once at attach, and
    omitted on a resume). The in-flight turn's buffered events follow,
    then live events, all in per-session monotonic ``seq`` order. Each
    frame carries ``id: <seq>`` and ``data: {\"seq\": N, \"type\": T, ...}``.
    ``Last-Event-ID`` resumes at the next seq with no duplicates.
    """
    config: ServeConfig = request.app[_CONFIG_KEY]
    if not is_authorized(config, request.headers):
        return web.json_response(
            _error_body(config.unauthorized_error, _ERROR_AUTH),
            status=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
    session_key = request.match_info["key"]
    hub: SessionHub = request.app[_HUB_KEY]
    sessions: SessionMap = request.app[_SESSIONS_KEY]
    last_event_id = _parse_last_event_id(request.headers.get("Last-Event-ID"))

    # History read through the session map (SR2 owns the conversation;
    # spctr keeps no own record — dec-1395). A fresh attach (no
    # Last-Event-ID) always gets the history frame. A resume gets it only
    # when the Last-Event-ID is older than the current turn's buffer —
    # the client is missing the turn's start and needs the prior turns
    # for context (AC2-r3). Otherwise the resume is purely seq-based.
    frame_id = f"{config.frame_prefix}-{session_key}"
    send_history = last_event_id is None
    if last_event_id is not None:
        seq_range = hub.buffered_seq_range(session_key)
        if seq_range is not None and last_event_id < seq_range[0]:
            send_history = True
    history = sessions.history(frame_id) if send_history else []

    response = web.StreamResponse(status=200)
    response.content_type = _CONTENT_TYPE_SSE
    response.headers["Cache-Control"] = "no-cache"
    await response.prepare(request)

    try:
        # History frame: a synthetic attach marker (seq 0), sent only when
        # the client has no resumable position. It carries the prior turns
        # from the SR2 store; it does not consume a hub seq.
        if history:
            await response.write(
                _sse_frame({"seq": 0, "type": "history", "messages": history})
            )
        # Subscribe with include_completed=False: completed turns are in
        # the history frame, the hub replays only the in-flight buffer.
        subscription = hub.subscribe(
            session_key,
            last_event_id=last_event_id,
            include_completed=False,
        )
        async for event in subscription:
            await response.write(_sse_frame(event))
    except (asyncio.CancelledError, ConnectionError):
        # Client disconnect: the hub-owned turn keeps running (FR-4).
        logger.info("attach stream client disconnected for session %r", session_key)
    return response

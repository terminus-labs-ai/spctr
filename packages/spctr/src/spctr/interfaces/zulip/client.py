"""Zulip credentials, failure-boundary types, and the public HTTP transport.

Credentials and errors ship here alongside the ``ZulipClient`` transport
(spc-124): authenticated calls to the configured server only — queue
registration, event polling, exact-topic history, send and edit. No CLI, retry
policy or history restoration lives here; later slices build on these
methods.

The API key never appears in a URL, a log record, or an exception message:
credential failures name the path and the reason, never the contents. Values
are read through the raw (non-interpolating) view and the file is decoded
before parsing, so a ``%(...)`` marker in a value and invalid UTF-8 bytes
both surface as sanitized credential failures, never as a raw configparser
or codec error echoing the file.
"""
from __future__ import annotations

import base64
import configparser
import json
import logging
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import aiohttp

from spctr.interfaces.zulip.config import ZulipConfig

logger = logging.getLogger(__name__)

_REQUIRED_FIELDS = ("email", "key", "site")
_API_PREFIX = "/api/v1"
_DEFAULT_REQUEST_TIMEOUT = 30.0
# GET /api/v1/events is a LONG POLL: the server holds the connection open
# until an event or a heartbeat, roughly every 90 s
# (https://zulip.com/api/get-events). The poll is therefore bounded by its
# own timeout above the heartbeat interval, so an idle poll never trips the
# 30 s request timeout and logs a spurious transport failure (spc-178).
# 300 s (5 min) stays finite — a genuinely stuck poll still fails and the
# interface's log-and-back-off path re-arms — while covering five heartbeat
# intervals of server silence. Every other request keeps ``request_timeout``.
_DEFAULT_EVENT_POLL_TIMEOUT = 300.0
# The server garbage-collects an event queue nobody polls for 10 minutes by
# default (https://zulip.com/api/register-queue). The interfaces poll
# between turns, so a long tool-heavy turn starved the queue and every later
# poll failed with BAD_EVENT_QUEUE_ID. One hour covers long turns; a queue
# that still expires is re-registered by the interface.
_DEFAULT_IDLE_QUEUE_TIMEOUT = 3600


#: spc-1156: every message read asks for raw Markdown, the form the event
#: queue delivers; the REST default is rendered HTML, in which mention,
#: ownership and stop detection (all matching ``@**Name**`` text) find nothing.
RAW_MARKDOWN = {"apply_markdown": "false"}

# spctr-88 (realm evidence spctr-69): on some Zulip 12.3 realms an
# exact-topic history request with a string anchor (``anchor=newest`` or
# ``anchor=oldest``) answers ``result: success`` with an EMPTY ``messages``
# list even when the topic has history, while a numeric anchor returns the
# messages correctly. A topic-history read that comes back empty therefore
# retries ONCE with a numeric anchor over the SAME bounded window. The
# anchor is a fixed sentinel larger than any real message id, so a bounded
# ``num_before`` with ``num_after: 0`` reads the topic's newest messages;
# it is code structure (one fixed retry, FR 8), not a deployment tunable.
_NUMERIC_FALLBACK_ANCHOR = 2**63 - 1

class ZulipError(Exception):
    """Base for the declared Zulip failure boundaries below."""


class ZulipCredentialError(Exception):
    """The zuliprc is missing, unreadable, unparseable, or incomplete.

    The message names the path and the reason only — never file contents,
    so a partial secret cannot leak through an exception or log line.
    """


class ZulipAuthError(ZulipError):
    """The server rejected the bot's credentials (generic reason only).

    Declared here for the transport slice (spc-124); raised there, never
    with secret material in the message.
    """


class ZulipQueueExpiredError(ZulipError):
    """The server no longer knows the event queue (``BAD_EVENT_QUEUE_ID``).

    The queue was garbage-collected after going unpolled; the caller must
    register a new one. Retrying the old queue ID can never succeed.
    """


class ZulipTransportError(ZulipError):
    """A transport-level failure talking to the configured server.

    Declared here for the transport slice (spc-124); raised there.
    """


@dataclass(frozen=True)
class ZulipCredentials:
    """Bot identity loaded from a zuliprc (email, api key, canonical site)."""
    email: str
    api_key: str
    site: str


# Accepted zuliprc sections, in priority order (spc-177): ``[api]`` is the
# standard format Zulip itself downloads; ``[zulip]`` is the historical
# workaround. When both are present, ``[api]`` wins.
_ACCEPTED_SECTIONS = ("api", "zulip")


def load_zulip_credentials(path: str) -> ZulipCredentials:
    """Read a bot zuliprc (``[api]`` or ``[zulip]`` section: email, key, site).

    Zulip's own downloaded zuliprcs use an ``[api]`` section; the historical
    workaround used ``[zulip]``. Both are accepted, with ``[api]`` preferred
    when both are present. Failures are explicit and carry no file contents,
    so a partial secret can never leak through an exception message or log
    line. The file is opened directly rather than through
    ``ConfigParser.read`` because that helper swallows unreadable files (a
    missing file and a file you cannot read both come back as an empty
    result).
    """
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except (OSError, UnicodeDecodeError):
        raise ZulipCredentialError(
            f"Zulip credential file could not be read: {path}"
        ) from None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ZulipCredentialError(
            f"Zulip credential file is not valid UTF-8: {path}"
        ) from None
    try:
        # The raw, non-interpolating parser: a value such as
        # ``key = secret %(missing)s`` is a literal credential, not an
        # interpolation reference, so it is preserved verbatim.
        parser = configparser.RawConfigParser()
        parser.read_string(text)
    except configparser.Error:
        raise ZulipCredentialError(
            f"Malformed zuliprc file: {path}"
        ) from None
    section = next(
        (name for name in _ACCEPTED_SECTIONS if parser.has_section(name)),
        None,
    )
    if section is None:
        raise ZulipCredentialError(
            f"zuliprc {path} has no accepted section "
            f"({', '.join(f'[{name}]' for name in _ACCEPTED_SECTIONS)})"
        )
    missing = [
        field
        for field in _REQUIRED_FIELDS
        if not parser.get(section, field, fallback="").strip()
    ]
    if missing:
        raise ZulipCredentialError(
            f"zuliprc {path} is missing required field(s) in "
            f"[{section}]: {', '.join(missing)}"
        )
    return ZulipCredentials(
        email=parser.get(section, "email").strip(),
        api_key=parser.get(section, "key").strip(),
        site=parser.get(section, "site").strip().rstrip("/"),
    )


class ZulipClient:
    """Public Zulip transport over the official REST API (spc-124, AC18).

    Every call goes to ONE explicitly configured origin: ``config.api_url``
    when set (loopback/testing override), else the zuliprc ``site``. The bot
    authenticates with HTTP Basic (email, key) on each request; redirects
    are never followed (``max_redirects=0``), so a server-supplied Location
    cannot carry the credentials to another host.

    Failure boundary: HTTP 401/403 and protocol-level ``result: error``
    answers raise :class:`ZulipAuthError`; timeouts, unreachable servers,
    severed connections and malformed success bodies raise
    :class:`ZulipTransportError`. Neither message ever contains the API key
    or a server body — servers can echo request context into error text, so
    the body is read for status classification only and then dropped.

    Args:
        credentials: The bot identity from :func:`load_zulip_credentials`.
        config: The ``zulip`` config block; only ``api_url`` and ``mode``
            (stream mode registers with ``all_public_streams``) matter here.
        request_timeout: Seconds that bound each NON-event request.
        event_poll_timeout: Seconds that bound the events long poll
            (GET /api/v1/events). Defaults to
            :data:`_DEFAULT_EVENT_POLL_TIMEOUT`, above Zulip's ~90 s
            heartbeat interval (https://zulip.com/api/get-events) so an
            idle poll is never cut off; every other request keeps
            ``request_timeout``.
    """

    def __init__(
        self,
        *,
        credentials: ZulipCredentials,
        config: ZulipConfig,
        request_timeout: float | None = None,
        event_poll_timeout: float | None = None,
    ) -> None:
        self._origin = (config.api_url or credentials.site).rstrip("/")
        self._all_public_streams = config.mode == "stream"
        self._timeout = (
            _DEFAULT_REQUEST_TIMEOUT if request_timeout is None else request_timeout
        )
        # The events long poll gets its own bound. When the caller explicitly
        # sets request_timeout (e.g. a test shrinking every timeout), the poll
        # follows it so no call can hang longer than the test expects. When
        # neither timeout is set, the poll gets the longer default so an idle
        # poll never trips the 30 s request timeout (spc-178).
        if event_poll_timeout is not None:
            self._event_poll_timeout = event_poll_timeout
        elif request_timeout is not None:
            self._event_poll_timeout = request_timeout
        else:
            self._event_poll_timeout = _DEFAULT_EVENT_POLL_TIMEOUT
        self._auth_header = "Basic " + base64.b64encode(
            f"{credentials.email}:{credentials.api_key}".encode("utf-8")
        ).decode("ascii")
        self._session = aiohttp.ClientSession(
            headers={"Authorization": self._auth_header},
            trust_env=False,
        )

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._session.close()

    # -- public API ----------------------------------------------------------

    async def register(self) -> dict[str, Any]:
        """Register an event queue (POST /api/v1/register).

        Subscribes to ``message`` events and fetches ``realm_user`` state, so
        the answer carries the bot's own ``user_id``, ``full_name`` and the
        realm's ``realm_users`` (https://zulip.com/api/register-queue). In
        stream mode the queue also registers with ``all_public_streams``,
        so every public channel delivers messages without a bot
        subscription; direct mode does not (spc-1012, FR1). The queue asks
        for ``idle_queue_timeout`` so a long turn does not let the server
        collect it.

        Returns the protocol dict; ``queue_id`` is an OPAQUE STRING passed
        through untouched, ``last_event_id`` an int.
        """
        data = {
            "event_types": json.dumps(["message"]),
            "fetch_event_types": json.dumps(["message", "realm_user"]),
            "idle_queue_timeout": str(_DEFAULT_IDLE_QUEUE_TIMEOUT),
        }
        if self._all_public_streams:
            data["all_public_streams"] = "true"
        return await self._request("POST", "/register", data=data)

    async def get_events(
        self, queue_id: str, last_event_id: int = -1
    ) -> dict[str, Any]:
        """Poll the event queue (GET /api/v1/events).

        ``queue_id`` travels byte-for-byte as given; the answer's ``events``
        key holds the event array.

        The server holds this request open until an event or a heartbeat
        (about every 90 s, https://zulip.com/api/get-events), so it is
        bounded by the longer ``event_poll_timeout`` rather than the
        per-request ``request_timeout``; exceeding the poll timeout still
        raises :class:`ZulipTransportError` like any other transport
        failure.
        """
        return await self._request(
            "GET",
            "/events",
            query={"queue_id": queue_id, "last_event_id": last_event_id},
            timeout=self._event_poll_timeout,
        )

    @staticmethod
    def _topic_narrow(channel_id: int, topic: str) -> list[dict[str, Any]]:
        """The exact-topic narrow shared by the history and opener reads."""
        return [
            {"operator": "channel", "operand": channel_id},
            {"operator": "topic", "operand": topic},
        ]

    async def get_topic_messages(
        self, channel_id: int, topic: str, *, num_before: int = 100
    ) -> dict[str, Any]:
        """Fetch one topic's history (GET /api/v1/messages).

        The narrow is JSON-encoded per the construct-narrow contract: a
        ``channel`` operator with the integer channel ID and a ``topic``
        operator with the exact topic string. The answer's ``messages``
        key holds the protocol message list. ``num_before`` bounds the
        read from the newest anchor (the cold-topic restore, FR 37,
        carries its configured ``history_restore_limit``).

        spctr-88: when the string-anchor response is successful but its
        ``messages`` list is empty, the realm may be silently dropping the
        history (spctr-69). The read then retries ONCE with a numeric
        anchor over the same bounded window and returns that response —
        non-empty or empty. A fallback that is also empty stays empty; no
        further requests are made. Transport, authentication and malformed
        responses raise before any fallback, exactly as before.
        """
        query = {
            "narrow": json.dumps(self._topic_narrow(channel_id, topic)),
            "anchor": "newest",
            "num_before": num_before,
            "num_after": 0,
            **RAW_MARKDOWN,
        }
        response = await self._request("GET", "/messages", query=query)
        messages = response.get("messages")
        if isinstance(messages, list) and not messages:
            logger.info(
                "Zulip topic history fallback: channel %s topic %r returned "
                "no messages with string anchor 'newest'; retrying once "
                "with a numeric anchor over the same window",
                channel_id,
                topic,
            )
            response = await self._request(
                "GET",
                "/messages",
                query={**query, "anchor": _NUMERIC_FALLBACK_ANCHOR},
            )
        return response

    async def get_topic_window(
        self, channel_id: int, topic: str, *, num_before: int
    ) -> dict[str, Any]:
        """The owner seed's read (FR 38): the topic's newest ``num_before``
        messages, the same request as :meth:`get_topic_messages`."""
        return await self.get_topic_messages(channel_id, topic, num_before=num_before)

    async def get_message(self, message_id: int) -> dict[str, Any]:
        """Fetch one message by id (GET /api/v1/messages/{message_id}) and
        return the protocol message itself (the answer's ``message`` key).

        The wake-anchor read (spc-1136, FR 36): fetched whatever stream it
        lives in; admission decides downstream.
        """
        answer = await self._request(
            "GET", f"/messages/{int(message_id)}", query=dict(RAW_MARKDOWN)
        )
        message = answer.get("message")
        if not isinstance(message, dict):
            raise ZulipTransportError(
                f"GET /messages/{int(message_id)} answered no message"
            )
        return message

    async def get_messages(
        self, *, anchor: int, num_after: int, stream_id: int | None = None
    ) -> dict[str, Any]:
        """Fetch up to ``num_after`` messages newer than ``anchor``
        (GET /api/v1/messages), in one channel when ``stream_id`` is given,
        otherwise in every channel the account sees (spc-1136, FR 36).
        The answer's ``messages`` key holds the protocol message list.
        """
        narrow = (
            [] if stream_id is None
            else [{"operator": "channel", "operand": stream_id}]
        )
        return await self._request(
            "GET",
            "/messages",
            query={
                "narrow": json.dumps(narrow),
                "anchor": anchor,
                "num_before": 0,
                "num_after": num_after,
                "include_anchor": "false",
                **RAW_MARKDOWN,
            },
        )

    async def get_streams(self) -> dict[str, Any]:
        """List the realm's streams (GET /api/v1/streams).

        Returns the protocol dict; the answer's ``streams`` key holds the
        stream list. Reminder channel-name resolution (FR10) is the first
        consumer.
        """
        return await self._request("GET", "/streams")

    async def send_message(
        self,
        *,
        type: str = "stream",
        to: int,
        topic: str,
        content: str,
    ) -> Any:
        """Send a message (POST /api/v1/messages) to the given destination.

        Returns the new message ID (the protocol response's ``id``).
        """
        payload = await self._request(
            "POST",
            "/messages",
            data={"type": type, "to": to, "topic": topic, "content": content},
        )
        return payload["id"]

    async def update_message(self, message_id: int, content: str) -> None:
        """Edit one message's content (PATCH /api/v1/messages/{message_id}).

        Fails like every other call: :class:`ZulipAuthError` on 401/403 or
        a protocol-level error (for example the realm's edit time limit),
        :class:`ZulipTransportError` on transport failure.
        """
        await self._request(
            "PATCH", f"/messages/{int(message_id)}", data={"content": content}
        )

    async def send_direct(self, to: int, content: str) -> Any:
        """Send one private message (POST /api/v1/messages, type=private).

        The private-message destination is a JSON-encoded LIST of recipient
        user IDs (send-message contract), so the integer *to* is encoded
        here — the one place that encoding lives, and interface code never
        repeats it (spc-992). A private message has no topic; the empty
        topic field is sent for the realms that expect it. Returns the new
        message ID like :meth:`send_message`.
        """
        return await self.send_message(
            type="private", to=json.dumps([to]), topic="", content=content
        )

    # -- request core ----------------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self._origin}{_API_PREFIX}{path}"
        if query:
            url = f"{url}?{urlencode(query)}"
        try:
            async with self._session.request(
                method,
                url,
                data=data,
                # The events long poll passes its own bound; everything
                # else keeps the per-request timeout (spc-178).
                timeout=aiohttp.ClientTimeout(
                    total=self._timeout if timeout is None else timeout
                ),
                max_redirects=0,
                allow_redirects=False,
            ) as resp:
                status = resp.status
                raw = await resp.read()
            return self._classify(method, path, status, raw)
        except ZulipError:
            raise
        except (
            aiohttp.ClientError,
            TimeoutError,
            ConnectionError,
            OSError,
        ):
            # ClientError covers redirects refused via max_redirects=0.
            # Only the method/path is named — never the exception text,
            # which can carry request context.
            raise ZulipTransportError(
                f"Zulip request failed: {method} {_API_PREFIX}{path}"
            ) from None

    def _classify(
        self, method: str, path: str, status: int, raw_body: bytes
    ) -> dict[str, Any]:
        if status in (401, 403):
            raise ZulipAuthError(
                f"Zulip server rejected authentication (HTTP {status}): "
                f"{method} {_API_PREFIX}{path}"
            )
        if status == 400 and _error_code(raw_body) == "BAD_EVENT_QUEUE_ID":
            raise ZulipQueueExpiredError(
                f"Zulip event queue expired: {method} {_API_PREFIX}{path}"
            )
        if status >= 400:
            raise ZulipTransportError(
                f"Zulip server error (HTTP {status}): "
                f"{method} {_API_PREFIX}{path}"
            )
        try:
            payload = json.loads(raw_body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ZulipTransportError(
                f"Zulip server returned a malformed response body: "
                f"{method} {_API_PREFIX}{path}"
            ) from None
        if not isinstance(payload, dict):
            raise ZulipTransportError(
                f"Zulip server returned a non-object response: "
                f"{method} {_API_PREFIX}{path}"
            )
        if payload.get("result") != "success":
            # Every field of a server error body is untrusted: msg may echo
            # request context (even the key) and code may be a string or a
            # nested object carrying it. No response field is interpolated
            # into the failure — only the method/path this client built.
            raise ZulipAuthError(
                f"Zulip server rejected the request: "
                f"{method} {_API_PREFIX}{path}"
            )
        return payload


def _error_code(raw_body: bytes) -> str | None:
    """The ``code`` of a Zulip error body, or None when absent or malformed.

    The code is only compared against known constants, never interpolated
    into a message, so an untrusted body cannot leak through it.
    """
    try:
        payload = json.loads(raw_body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    code = payload.get("code")
    return code if isinstance(code, str) else None

"""MCPClient — connects to an MCP server (stdio or http) and returns MCPToolBridges."""
from __future__ import annotations

import asyncio
import logging

from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamablehttp_client

from spctr.mcp.tool_bridge import MCPToolBridge


class MCPConnectionError(Exception):
    """Raised when the MCP transport or session handshake fails."""


class MCPClient:
    """Connects to an MCP server and exposes its tools as MCPToolBridge instances.

    Args:
        server_type: "stdio", "http" (SSE), or "streamable-http"
        **transport_kwargs:
            stdio: command (list[str]), args (list[str]=[]), env (dict={})
            http / streamable-http:  url (str)
    """

    def __init__(self, server_type: str, **transport_kwargs: object) -> None:
        self._server_type = server_type
        self._transport_kwargs = transport_kwargs
        # Held open between connect() and close()
        self._transport_ctx = None
        self._session_ctx = None

    async def connect(self) -> list[MCPToolBridge]:
        """Open the transport, initialise the session, and return one bridge per tool."""
        try:
            if self._server_type == "stdio":
                command = self._transport_kwargs.get("command", "")
                args = self._transport_kwargs.get("args", [])
                env = self._transport_kwargs.get("env", {})
                # command may be a str (real usage) or a list (test stubs).
                # StdioServerParameters requires a str; when mocked the
                # validation never runs, so we normalise here.
                if isinstance(command, list):
                    cmd_str = command[0] if command else ""
                    extra_args = list(command[1:]) + list(args)
                else:
                    cmd_str = command
                    extra_args = list(args)
                params = StdioServerParameters(command=cmd_str, args=extra_args, env=env or None)
                transport_ctx = stdio_client(params)
            elif self._server_type in ("streamable-http", "streamable_http"):
                url = self._transport_kwargs["url"]
                transport_ctx = streamablehttp_client(url=url)
            else:
                url = self._transport_kwargs["url"]
                transport_ctx = sse_client(url=url)

            # Assign each context only AFTER a successful enter (spc-5):
            # close() must never __aexit__ a context whose __aenter__ failed
            # or never ran.
            entered = await transport_ctx.__aenter__()
            self._transport_ctx = transport_ctx
            read, write = entered[0], entered[1]

            session_ctx = ClientSession(read, write)
            session = await session_ctx.__aenter__()
            self._session_ctx = session_ctx

            await session.initialize()
            result = await session.list_tools()

        except MCPConnectionError:
            raise
        except asyncio.CancelledError as exc:
            # A transport's internal anyio cancel scope can leak a
            # CancelledError out of the connect/initialize sequence mid-
            # handshake (e.g. endpoint still coming up during a boot race).
            # Same distinction as _suppress_spurious_cancel: if THIS task is
            # genuinely being cancelled, propagate; otherwise convert to
            # MCPConnectionError so Runtime.initialize()'s warning path runs,
            # and close the half-open contexts so no non-daemon transport
            # threads are stranded (obsidian-c573).
            task = asyncio.current_task()
            if task is not None and task.cancelling() > 0:
                raise  # genuine external cancellation — must propagate
            await self.close()
            raise MCPConnectionError(str(exc)) from exc
        except Exception as exc:
            # A generic transport failure (e.g. httpx.ReadError while the
            # server is still coming up) can leave the transport and/or
            # session contexts entered. Close them so neither a retry loop
            # nor the tolerate-and-warn path strands half-open contexts and
            # their threads (spc-5) — the same cleanup the spurious-
            # cancellation path above does.
            await self._close_quietly()
            raise MCPConnectionError(str(exc)) from exc

        return [
            MCPToolBridge(mcp_tool=tool, call_tool=session.call_tool)
            for tool in result.tools
        ]

    async def _close_quietly(self) -> None:
        """Best-effort close during a failed connect (spc-5).

        Teardown errors must not replace the MCPConnectionError the caller
        converts and (possibly) retries on; close() is also idempotent-safe
        here because only successfully-entered contexts are tracked.
        CancelledError is not caught: genuine external cancellation propagates.
        """
        try:
            await self.close()
        except Exception as close_exc:  # noqa: BLE001 — never mask the cause
            logging.getLogger(__name__).debug(
                "MCP close during failed connect raised (ignored): %r", close_exc
            )

    async def close(self) -> None:
        """Exit session and transport context managers. Safe to call before connect()."""
        if self._session_ctx is not None:
            try:
                await self._session_ctx.__aexit__(None, None, None)
            except (RuntimeError, GeneratorExit):
                pass  # Cancel scope mismatch on shutdown — ignore
            except asyncio.CancelledError:
                self._suppress_spurious_cancel()
            self._session_ctx = None

        if self._transport_ctx is not None:
            try:
                await self._transport_ctx.__aexit__(None, None, None)
            except (RuntimeError, GeneratorExit):
                pass  # stdio_client cancel scope crash on shutdown — ignore
            except asyncio.CancelledError:
                self._suppress_spurious_cancel()
            self._transport_ctx = None

    @staticmethod
    def _suppress_spurious_cancel() -> None:
        """Swallow a CancelledError leaked by an MCP transport's internal anyio
        cancel scope on shutdown — but re-raise if THIS task is genuinely being
        cancelled, so real cancellation/timeouts still propagate.

        The SSE / streamable-http transports wrap a background reader/writer in
        an anyio task group. Tearing that group down inside ``__aexit__`` cancels
        its scope; an in-flight HTTP request gets a CancelledError that anyio can
        leak out of ``__aexit__`` even when nobody cancelled us. Left unhandled
        it turns a successful run into a nonzero exit. ``task.cancelling()`` (>0)
        distinguishes a genuine external cancel from this spurious internal one.
        """
        task = asyncio.current_task()
        if task is not None and task.cancelling() > 0:
            raise  # genuine external cancellation — must propagate

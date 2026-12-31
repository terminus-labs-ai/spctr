"""Per-interface guidance sections, media-tool contracts and registration hooks.

Leaf module: imports only the ``session_identity`` leaf from ``spctr`` (also
cycle-free), so interface modules can register into it at import time.

Each interface owns the operating conventions its agents need (spctr-38,
spec agent-self-knowledge FR 5): the section is static text in the
interface's own module, registered here under the interface's name. The
``self_identity`` resolver selects and renders ONLY the section matching
the current interface — other interfaces' sections are never rendered,
so guidance and the active interface can never disagree.

Each interface with a media capability also owns a tool contract (spctr-39,
FR 6): name, schema and a bind from the owning interface instance to the
tool callable. The owning interface registers the contract's callable into
the normal ToolRegistry at turn start and removes it when its turn ends
(schemas consume context budget — an agent on repl must never see a
``discord_send_file`` schema), so availability rides the same interface
identity the resolver's guidance reads.
"""
from __future__ import annotations

import functools
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Callable
from weakref import WeakKeyDictionary

from spctr.session_identity import current_interface

# Interface name -> guidance section text. Interfaces register at import
# time via register_guidance_section; unregistered names (repl, tui,
# single_shot, unknown) simply have no section.
_GUIDANCE_SECTIONS: dict[str, str] = {}


def register_guidance_section(interface: str, section: str) -> None:
    """Register an interface's static guidance section.

    Overwrites any earlier registration for the same interface (a module
    importing twice must not stack sections). Empty sections are
    accepted — an interface whose section is empty renders nothing.
    """
    _GUIDANCE_SECTIONS[interface] = section


def get_guidance_section(interface: str | None) -> str | None:
    """Return the registered section for *interface*, or None.

    None when no section is registered for the name (repl/tui/
    single_shot, unknown interfaces) or for a missing interface —
    the resolver renders nothing in either case, no error.
    """
    if interface is None:
        return None
    return _GUIDANCE_SECTIONS.get(interface)


__all__ = [
    "InterfaceTool",
    "TurnToolToken",
    "current_interface_tool",
    "get_guidance_section",
    "get_interface_tool",
    "get_interface_tools",
    "register_guidance_section",
    "register_interface_tool",
    "register_interface_tools",
    "unregister_interface_tools",
]


# ---------------------------------------------------------------------------
# Interface media tools (spctr-39, spec agent-self-knowledge FR 6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InterfaceTool:
    """One interface-owned tool contract (spec FR 6).

    The interface module owns the send path; this contract carries the
    name, description and input schema the normal ToolRegistry advertises,
    plus a ``bind`` that maps the owning interface instance to the tool
    callable. ``bind`` must return an async callable taking the schema's
    arguments as keyword parameters.

    ``interface`` is the same interface name the resolver's guidance is
    keyed under — one identity, so guidance and availability can never
    disagree.
    """

    interface: str
    name: str
    description: str
    input_schema: dict[str, Any]
    bind: Callable[[Any], Callable[..., Any]]

    def bound(self, owner: Any) -> Callable[..., Any]:
        """The tool callable for *owner*, gated on the current interface.

        The gate reads the same ``current_interface`` ContextVar the
        resolver's guidance gating reads: a callable reached outside its
        own interface's turn (a stale registration, a test double) refuses
        instead of acting — availability and instructions cannot disagree.
        """
        inner = self.bind(owner)

        @functools.wraps(inner)
        async def _on_interface_turn(**kwargs: Any) -> Any:
            if current_interface.get() != self.interface:
                return (
                    f"Error: {self.name} is only available on "
                    f"{self.interface} turns."
                )
            return await inner(**kwargs)

        return _on_interface_turn


# Interface name -> its tool contracts, keyed by tool name. Interfaces
# register at import time via register_interface_tool; interfaces without
# a media capability register nothing. An interface may own SEVERAL named
# contracts (spctr-68): re-registering one name replaces only that
# contract — its siblings stay registered.
_INTERFACE_TOOLS: dict[str, dict[str, InterfaceTool]] = {}

# Interface name -> the name of its PRIMARY contract, the one
# get_interface_tool/current_interface_tool return for the FR 7 delivery
# instructions (Discord: discord_send_file, Zulip: zulip_upload_file).
# The first contract registered for an interface becomes its primary.
_PRIMARY_TOOL: dict[str, str] = {}


def register_interface_tool(tool: InterfaceTool) -> None:
    """Register one of an interface's tool contracts.

    Contracts are keyed by tool name: registering the same name again
    replaces only that contract (a module importing twice must not stack
    contracts), and registering a new name leaves its siblings intact.
    The first contract registered for an interface becomes its primary.
    """
    if tool.interface not in _PRIMARY_TOOL:
        _PRIMARY_TOOL[tool.interface] = tool.name
    _INTERFACE_TOOLS.setdefault(tool.interface, {})[tool.name] = tool


def get_interface_tool(interface: str | None) -> InterfaceTool | None:
    """The PRIMARY contract registered for *interface*, or None.

    None for repl/tui/single_shot, unknown interfaces and no interface —
    callers treat that as "this interface has no media tool", no error.
    The primary is the interface's first-registered contract, so FR 7
    delivery instructions keep naming the media file tool even when the
    interface owns further tools.
    """
    if interface is None:
        return None
    tools = _INTERFACE_TOOLS.get(interface)
    if not tools:
        return None
    primary = _PRIMARY_TOOL.get(interface)
    if primary is not None and primary in tools:
        return tools[primary]
    return next(iter(tools.values()))


def get_interface_tools(interface: str | None) -> list[InterfaceTool]:
    """Every contract registered for *interface*, for turn registration.

    The plural registration surface (spctr-68): an interface with no
    contracts — repl/tui/single_shot, unknown or no interface — answers
    an empty list, and registering tools for it is a no-op.
    """
    if interface is None:
        return []
    return list(_INTERFACE_TOOLS.get(interface, {}).values())


def current_interface_tool() -> InterfaceTool | None:
    """The active turn's interface tool, read from ``current_interface``.

    Same gate as the resolver's guidance: consumers (the media tools'
    delivery instructions, spec FR 7) name a tool only when this returns
    a contract — no phantom tools.
    """
    return get_interface_tool(current_interface.get())


# Per-registry live-turn refcounts, keyed weakly so a discarded registry
# (test run, reload) never pins the map.
_TURN_TOOL_COUNTS: "WeakKeyDictionary[Any, dict[str, int]]" = WeakKeyDictionary()


@dataclass(frozen=True)
class TurnToolToken:
    """What one turn's registration added; handed to the matching unregister.

    ``names`` carries every tool name the turn registered (an interface
    may own several contracts, spctr-68); unregistering drops each of
    them under its own refcount.
    """

    registry: Any
    names: tuple[str, ...]


def register_interface_tools(
    registry: Any, interface: str, owner: Any
) -> TurnToolToken | None:
    """Register *interface*'s tools into *registry* for one turn (spec FR 6).

    Called by the owning interface when its turn starts; the schemas are
    then advertised through the normal tool registry (SpctrToolProvider
    reads it at turn_start). Refcounted per registry AND per tool name:
    overlapping turns of the same interface share one registration of
    each tool, and a tool leaves the registry only when the LAST turn
    using it ends — a turn that outlives another never loses its tool
    mid-flight.

    Returns the token to hand to :func:`unregister_interface_tools`, or
    None when there is nothing to register (no registry, an interface with
    no tool contracts, or a non-registry test double).
    """
    if registry is None:
        return None
    tools = get_interface_tools(interface)
    if not tools:
        return None
    try:
        counts = _TURN_TOOL_COUNTS.setdefault(registry, {})
    except TypeError:
        # Not a real registry (a test double) — nothing to advertise through.
        return None
    for tool in tools:
        if counts.get(tool.name, 0) == 0:
            registry.register(
                tool.name, tool.description, tool.input_schema, tool.bound(owner)
            )
        counts[tool.name] = counts.get(tool.name, 0) + 1
    return TurnToolToken(registry=registry, names=tuple(t.name for t in tools))


def unregister_interface_tools(token: TurnToolToken | None) -> None:
    """Undo one :func:`register_interface_tools` turn registration.

    Drops each registry entry only when the last live turn's count for
    that tool name reaches zero. A None token (nothing was registered)
    is a no-op, mirroring the turn-scope token idiom.
    """
    if token is None:
        return
    counts = _TURN_TOOL_COUNTS.get(token.registry)
    if counts is None:
        return
    for name in token.names:
        remaining = counts.get(name, 0) - 1
        if remaining > 0:
            counts[name] = remaining
            continue
        with suppress(KeyError):
            del counts[name]
        token.registry.unregister(name)

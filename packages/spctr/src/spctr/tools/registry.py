"""Tool registry — discover, define, and execute tools."""
from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolSpec:
    """A registered tool with metadata."""
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Any]
    is_async: bool = field(default=False, repr=False)
    # Names this registration owns: the primary name plus any aliases the
    # tool class declared. ``unregister`` drops all of them together, so a
    # config reload that removes a tool also removes its aliases.
    owns: list[str] = field(default_factory=list)


class ToolRegistry:
    """Register tools and produce definitions for relay."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        # alias name -> the primary name of the registration that owns it.
        # Lets ``unregister(primary)`` drop the aliases it registered too.
        self._aliases: dict[str, str] = {}

    def register(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        fn: Callable[..., Any],
        aliases: list[str] | None = None,
    ) -> None:
        """Register a tool callable.

        ``aliases`` are extra offered names with the same description,
        arguments and callable (FR 10: ``bash`` for ``terminal``). Each alias
        is its own registry entry. Registering a name that another entry
        owns as an alias replaces that entry, so a config-declared tool wins
        over an alias regardless of registration order.
        """
        import asyncio
        # If this name is currently an alias of another registration, a
        # config-declared tool wins: drop only the alias entry and keep the
        # primary tool that owns it.
        if name in self._aliases:
            self._aliases.pop(name)
            self._tools.pop(name, None)
        else:
            self._retire_name(name)
        spec = ToolSpec(
            name=name,
            description=description,
            input_schema=input_schema,
            fn=fn,
            is_async=asyncio.iscoroutinefunction(fn),
            owns=[name, *(aliases or [])],
        )
        self._tools[name] = spec
        for alias in aliases or []:
            # A declared tool wins over an alias whatever the config order:
            # if the alias name is already a primary registration, keep it.
            if alias in self._tools and alias not in self._aliases:
                continue
            # Drop any previous alias entry under this name (but not a
            # primary registration that owns it).
            if alias in self._aliases:
                self._aliases.pop(alias)
                self._tools.pop(alias, None)
            self._tools[alias] = ToolSpec(
                name=alias,
                description=description,
                input_schema=input_schema,
                fn=fn,
                is_async=asyncio.iscoroutinefunction(fn),
            )
            self._aliases[alias] = name

    def _retire_name(self, name: str) -> None:
        """Drop whatever registration owns ``name`` (primary or alias).

        Only entries still tracked as aliases are dropped; if an alias name
        was later re-registered as a declared tool, that tool survives.
        """
        primary = self._aliases.pop(name, name)
        spec = self._tools.pop(primary, None)
        if spec is not None:
            for owned in spec.owns:
                if owned != primary and owned in self._aliases:
                    self._aliases.pop(owned)
                    self._tools.pop(owned, None)

    def register_from_class_path(
        self,
        class_path: str,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Dynamically load and register a tool class.

        Expects the class to have:
        - name, description, input_schema class attributes
        - __call__ (sync or async)

        Or a factory that returns an instance with those attributes.

        Returns:
            The name the tool registered under, so callers that need to track
            what a given config contributed (and later retire it) can.

        The return value is the primary name; aliases the class declared are
        registered alongside it and are retired together with it (see
        ``ToolRegistry.unregister``).
        """
        config = config or {}
        module_path, class_name = class_path.rsplit(".", 1)
        mod = importlib.import_module(module_path)
        cls = getattr(mod, class_name)
        tool_instance = cls(**config)

        self.register(
            name=tool_instance.name,
            description=tool_instance.description,
            input_schema=tool_instance.input_schema,
            fn=tool_instance.__call__ if hasattr(tool_instance, "__call__") else tool_instance,
            aliases=list(getattr(tool_instance, "aliases", []) or []),
        )
        return tool_instance.name

    def unregister(self, name: str) -> bool:
        """Drop a tool by name. Returns True if it was registered.

        Used when a config reload removes a tool that a previous config
        declared: overwriting by name is not enough, the stale entry has to
        leave the registry or the agent keeps being offered a tool its config
        no longer grants it. Aliases the tool registered are dropped too, so
        a removed ``terminal`` also removes its ``bash`` alias (FR 10).
        """
        if name in self._aliases:
            name = self._aliases[name]
        spec = self._tools.get(name)
        if spec is None:
            return False
        self._retire_name(name)
        return True

    def to_sr2_definitions(self) -> list["ToolDefinition"]:
        """Return tool definitions as SR2 ToolDefinition objects.

        This is the canonical domain shape consumed by SpctrToolProvider.
        """
        from sr2.models import ToolDefinition
        return [
            ToolDefinition(
                name=spec.name,
                description=spec.description,
                input_schema=spec.input_schema,
            )
            for spec in self._tools.values()
        ]

    async def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        """Execute a tool by name with the given arguments."""
        spec = self._tools.get(name)
        if spec is None:
            raise KeyError(f"Tool not registered: {name}")

        if spec.is_async:
            return await spec.fn(**arguments)
        else:
            return spec.fn(**arguments)

    def names_for(self, name: str) -> set[str]:
        """Every name the tool registered under ``name`` answers to."""
        primary = self._aliases.get(name, name)
        return {name, primary} | {
            alias for alias, owner in self._aliases.items() if owner == primary
        }

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

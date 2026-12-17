"""SelfIdentityResolver: tells each agent who it is and what it can do.

Renders one self-identity block per turn (spctr-38, spec
agent-self-knowledge FR 1-5), named entirely from spctr's own facts:

- the agent name (from the run-context provider — per-agent runtime
  state, not resolver config, which is shared across agents),
- the runtime (spctr),
- the current interface (from the run context),
- capability lines derived at resolve time from
  ``deps.tool_source.to_sr2_definitions()``: each known spctr capability
  tool renders one line naming the capability and its tool entry point;
  unknown tools contribute nothing; a missing ``tool_source`` renders no
  capability section (regression-safe),
- the active interface's guidance section, selected from the sections
  registered by the interfaces themselves — ONLY the current interface's
  section ever renders; unknown interfaces render none, no error.

No external-tool facts appear anywhere in the block: that boundary is
the external tools' own guidance layer's job, not spctr's.

Mirrors ``ModeGuidanceResolver`` for build/subscription shape and
``TopicAreaResolver`` for config validation and ``max_tokens``
enforcement (raise, never truncate).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from sr2.config.models import ResolverConfig
from sr2.models import TextBlock
from sr2.pipeline.dependencies import Dependencies
from sr2.pipeline.events import Event, EventPhase, EventSubscription
from sr2.pipeline.models import ResolvedContent
from sr2.pipeline.resolvers.markdown_file import MarkdownTokenBudgetError
from sr2.pipeline.token_counting import CHARS_PER_TOKEN
from sr2.pipeline.utils import PHASE_MAP, build_subscriptions

from spctr.interfaces.interface_tools import get_guidance_section

if TYPE_CHECKING:
    from sr2.pipeline.protocols import ToolSource

logger = logging.getLogger(__name__)

_DEFAULT_SUBSCRIPTION = EventSubscription(event_name="turn_start", phase=EventPhase.STARTING)

# Known spctr capability tools: tool name -> the capability line rendered
# when that tool is registered (FR 4: capabilities are derived from the
# configured tools, not hand-kept). Lines use the registered name
# verbatim, so the entry point the agent is offered and the one named in
# the line are always the same.
_CAPABILITIES: dict[str, str] = {
    "handoff": "Hand off part of the work to another agent — tool: `handoff`.",
    "schedule": "Create, list, modify and delete scheduled messages — tool: `schedule`.",
    "reminder": "Set reminders that are delivered on a future turn — tool: `reminder`.",
}

_MAX_TOKENS_DEFAULT = 400


class SelfIdentityResolver:
    """Inject the self-identity block (identity + capabilities + the
    active interface's guidance section) into the system prompt.

    Reads ``deps.run_context_provider()`` at resolve time for the agent
    name and interface, and ``deps.tool_source.to_sr2_definitions()`` for
    the capability lines.

    When ``run_context_provider`` is not available, or the interface is
    unknown, the resolver renders nothing and resolves successfully —
    behavior identical to today (NFR: no block, no error).

    Config fields
    -------------
    max_tokens: int | None
        Token budget for the whole injected block. Default 400. Exceeding
        it raises (no truncation).
    """

    name: str = "self_identity"

    def __init__(
        self,
        config: ResolverConfig,
        provider: Callable[[], dict[str, str] | None] | None = None,
        tool_source: "ToolSource | None" = None,
    ) -> None:
        max_tokens = config.config.get("max_tokens")
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens <= 0):
            raise ValueError(
                "self_identity max_tokens must be a positive integer or None."
            )
        self._config = config
        self._provider = provider
        self._tool_source = tool_source
        self._max_tokens = (
            max_tokens if max_tokens is not None else _MAX_TOKENS_DEFAULT
        )
        self.max_executions: int = config.max_executions
        self.execution_count: int = 0
        self.subscriptions: list[EventSubscription] = build_subscriptions(
            config.subscriptions, PHASE_MAP, [_DEFAULT_SUBSCRIPTION]
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls, config: ResolverConfig, deps: Dependencies
    ) -> "SelfIdentityResolver":
        return cls(
            config,
            provider=deps.run_context_provider,
            tool_source=deps.tool_source,
        )

    async def resolve(self, events: list[Event]) -> ResolvedContent:
        """Render the self-identity block for this turn.

        No run context (or no agent name) renders nothing; an unknown
        interface renders no block at all (the NFR: behavior identical to
        today, with a DEBUG log).
        """
        self.execution_count += 1
        text = self._resolve_text()
        tokens = len(text) // CHARS_PER_TOKEN
        if self._max_tokens is not None and tokens > self._max_tokens:
            raise MarkdownTokenBudgetError(
                f"SelfIdentityResolver: self-identity block exceeds token budget "
                f"({tokens} tokens; budget {self._max_tokens})."
            )
        return ResolvedContent(
            resolver_name=self.name,
            source_layer=self.name,
            content=[TextBlock(text=text)] if text else [],
            token_count=tokens,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _identity_lines(self, agent_name: str, interface: str) -> list[str]:
        """The identity section: agent name, runtime, current interface."""
        return [
            "## Self-identity",
            f"You are **{agent_name}**, an agent running in **spctr**.",
            f"Your current interface is **{interface}**.",
        ]

    def _capability_lines(self) -> list[str]:
        """Capability lines derived from the configured tools (FR 4).

        Each known spctr capability tool renders one line; unknown tools
        contribute nothing; a missing tool_source renders no section.
        """
        if self._tool_source is None:
            return []
        try:
            definitions = self._tool_source.to_sr2_definitions()
        except Exception:
            logger.warning(
                "SelfIdentityResolver: tool_source failed to yield "
                "definitions; rendering no capability section."
            )
            return []
        return _capability_lines_for([d.name for d in definitions])

    def _resolve_text(self) -> str:
        if self._provider is None:
            return ""

        ctx = self._provider()
        if not isinstance(ctx, dict):
            return ""

        agent_name = ctx.get("agent_name")
        if not isinstance(agent_name, str) or not agent_name:
            logger.debug(
                "SelfIdentityResolver: no agent name supplied; no block rendered."
            )
            return ""

        interface = ctx.get("interface")
        if not isinstance(interface, str) or not interface:
            return ""

        # Interface-scoped gating (NFR): the block exists only for
        # interfaces spctr knows. An unknown interface gets no block, no
        # error — identical to today's behavior.
        if get_guidance_section(interface) is None and interface not in _KNOWN_INTERFACES:
            logger.debug(
                "SelfIdentityResolver: unknown interface %r; no block rendered.",
                interface,
            )
            return ""

        sections: list[str] = self._identity_lines(agent_name, interface)

        capabilities = self._capability_lines()
        if capabilities:
            sections.append("")
            sections.append("## Your capabilities in spctr")
            sections.extend(f"- {line}" for line in capabilities)

        guidance = get_guidance_section(interface)
        if guidance:
            sections.append("")
            sections.append(guidance)

        return "\n".join(sections)


_KNOWN_INTERFACES = frozenset(
    {"discord", "zulip", "repl", "tui", "single_shot"}
)


def _capability_lines_for(registered: list[str]) -> list[str]:
    """The capability lines for *registered* tool names (FR 4).

    Public for tests: the resolver's lines are exactly the union over the
    tools it is handed — a line never names a tool the agent is not
    offered, and unknown names contribute nothing.
    """
    return [
        _CAPABILITIES[name] for name in registered if name in _CAPABILITIES
    ]


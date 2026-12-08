"""SkillCatalogResolver: injects the registered-skill catalog into a layer.

Reads ``deps.skill_catalog_provider()`` at resolve time and renders one line
per ``(name, description)`` pair so the agent knows which skills it can pull
in with the ``load_skill`` tool.  The provider is a callable (typically
``Runtime.skill_registry.catalog``), so a config reload that refills the
registry in place is reflected on the next turn without rewiring.

When no provider is wired (core without a harness, or a deployment that
doesn't enable skills) or the catalog is empty, the resolver injects nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from sr2.config.models import ResolverConfig
from sr2.models import TextBlock
from sr2.pipeline.dependencies import Dependencies
from sr2.pipeline.events import Event, EventPhase, EventSubscription
from sr2.pipeline.models import ResolvedContent
from sr2.pipeline.token_counting import CHARS_PER_TOKEN
from sr2.pipeline.utils import PHASE_MAP, build_subscriptions

logger = logging.getLogger(__name__)

_DEFAULT_SUBSCRIPTION = EventSubscription(event_name="turn_start", phase=EventPhase.STARTING)
_DEFAULT_ENTRY_FORMAT = "- {name}: {description}"


class SkillCatalogResolver:
    """Injects the catalog of loadable skills into the system prompt.

    Config fields (``config.config``)
    ---------------------------------
    ``header`` (str, default ``""``): optional heading line emitted before
        the entries; an empty header means no heading line.
    ``entry_format`` (str, default ``"- {name}: {description}"``): per-skill
        line template; ``{name}`` and ``{description}`` are substituted.
    """

    name: str = "skill_catalog"

    def __init__(
        self,
        config: ResolverConfig,
        provider: Callable[[], list[tuple[str, str]]] | None = None,
    ) -> None:
        self._config = config
        self._provider = provider
        header = config.config.get("header", "")
        if not isinstance(header, str):
            raise TypeError("skill_catalog header must be a string.")
        entry_format = config.config.get("entry_format", _DEFAULT_ENTRY_FORMAT)
        if not isinstance(entry_format, str) or not entry_format:
            raise ValueError("skill_catalog entry_format must be a nonempty string.")
        self._header = header
        self._entry_format = entry_format
        self.max_executions: int = config.max_executions
        self.execution_count: int = 0
        self.subscriptions: list[EventSubscription] = build_subscriptions(
            config.subscriptions, PHASE_MAP, [_DEFAULT_SUBSCRIPTION]
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def build(cls, config: ResolverConfig, deps: Dependencies) -> SkillCatalogResolver:
        return cls(config, provider=deps.skill_catalog_provider)

    async def resolve(self, events: list[Event]) -> ResolvedContent:
        """Render the current skill catalog; empty catalog injects nothing."""
        self.execution_count += 1

        text = self._resolve_text()
        tokens = len(text) // CHARS_PER_TOKEN

        return ResolvedContent(
            resolver_name=self.name,
            source_layer="skill_catalog",
            content=[TextBlock(text=text)] if text else [],
            token_count=tokens,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_text(self) -> str:
        if self._provider is None:
            return ""
        catalog = self._provider()
        if not catalog:
            return ""
        entries = "\n".join(
            self._entry_format.format(name=name, description=description)
            for name, description in catalog
        )
        if self._header:
            return f"{self._header}\n\n{entries}"
        return entries

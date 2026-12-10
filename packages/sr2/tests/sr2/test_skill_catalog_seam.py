"""Tests for spc-1131: skill_catalog_provider injection through SR2().

Verifies the skill-catalog seam: a harness can inject a callable returning
``(name, description)`` pairs, and resolvers receive it through
``Dependencies.skill_catalog_provider``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from unittest.mock import patch

from sr2.config.models import LayerConfig, PipelineConfig, ResolverConfig
from sr2.pipeline.dependencies import Dependencies
from sr2.pipeline.events import Event, EventPhase, EventSubscription
from sr2.pipeline.models import ResolvedContent
from sr2.pipeline.token_counting import CharacterTokenCounter

from conftest import MockLLM, make_minimal_config

# ---------------------------------------------------------------------------
# Test resolver that captures the catalog provider
# ---------------------------------------------------------------------------


@dataclass
class SkillCatalogCaptureResolver:
    """Minimal resolver that captures deps.skill_catalog_provider()."""

    name: str = "skill_catalog_capture"
    max_executions: int = 1
    execution_count: int = 0
    subscriptions: list[EventSubscription] = field(
        default_factory=lambda: [
            EventSubscription(event_name="turn_start", phase=EventPhase.STARTING)
        ]
    )
    captured_catalog: list[tuple[str, str]] | None = None
    provider_called: bool = False

    @classmethod
    def build(cls, config: ResolverConfig, deps: Dependencies) -> SkillCatalogCaptureResolver:
        instance = cls()
        if deps.skill_catalog_provider is not None:
            instance.captured_catalog = deps.skill_catalog_provider()
            instance.provider_called = True
        return instance

    async def resolve(self, events: list[Event]) -> ResolvedContent:
        self.execution_count += 1
        return ResolvedContent(
            resolver_name=self.name,
            source_layer="skill_catalog_capture",
            content=[],
        )


# ---------------------------------------------------------------------------
# Dependency injection
# ---------------------------------------------------------------------------


class TestSkillCatalogProviderInjection:
    """SR2(skill_catalog_provider=...) wires through to Dependencies."""

    def test_dependencies_defaults_to_none(self):
        """Dependencies() without skill_catalog_provider → field is None."""
        deps = Dependencies()
        assert deps.skill_catalog_provider is None

    def test_dependencies_accepts_provider(self):
        """Dependencies(skill_catalog_provider=fn) stores the callable."""

        def provider() -> list[tuple[str, str]]:
            return [("alpha", "First skill")]

        deps = Dependencies(skill_catalog_provider=provider)
        assert deps.skill_catalog_provider is provider
        assert deps.skill_catalog_provider() == [("alpha", "First skill")]

    def test_sr2_accepts_skill_catalog_provider(self):
        """SR2(skill_catalog_provider=callable) constructs without error."""
        from sr2.orchestrator import SR2

        sr2 = SR2(
            pipeline_config=make_minimal_config(),
            llm={"default": MockLLM()},
            token_counter=CharacterTokenCounter(),
            skill_catalog_provider=lambda: [("alpha", "First skill")],
        )
        assert sr2 is not None

    def test_no_provider_means_none(self):
        """SR2() without skill_catalog_provider → deps field stays None."""
        from sr2.orchestrator import SR2

        sr2 = SR2(
            pipeline_config=make_minimal_config(),
            llm={"default": MockLLM()},
            token_counter=CharacterTokenCounter(),
        )
        assert sr2 is not None  # Construction succeeds with None default


# ---------------------------------------------------------------------------
# Provider reaches the deps resolvers are built with
# ---------------------------------------------------------------------------


class TestSkillCatalogProviderReachesResolvers:
    """The provider lands in the Dependencies passed to resolver.build()."""

    def _layered_config(self) -> PipelineConfig:
        return PipelineConfig(
            layers=[
                LayerConfig(
                    name="system",
                    target="system",
                    resolvers=[ResolverConfig(type="skill_catalog_capture")],
                )
            ]
        )

    def test_provider_reaches_resolver_deps(self):
        """A resolver built through SR2 sees the supplied provider's output."""
        from sr2.orchestrator import SR2

        built: list[SkillCatalogCaptureResolver] = []
        original_build = SkillCatalogCaptureResolver.build

        @classmethod
        def tracking_build(cls, config, deps):
            instance = original_build(config, deps)
            built.append(instance)
            return instance

        def provider() -> list[tuple[str, str]]:
            return [("alpha", "First skill"), ("beta", "Second skill")]

        with (
            patch(
                "sr2.orchestrator._RESOLVERS.get",
                return_value=SkillCatalogCaptureResolver,
            ),
            patch.object(
                SkillCatalogCaptureResolver, "build", tracking_build
            ),
        ):
            SR2(
                pipeline_config=self._layered_config(),
                llm={"default": MockLLM()},
                token_counter=CharacterTokenCounter(),
                skill_catalog_provider=provider,
            )

        assert len(built) == 1
        assert built[0].provider_called is True
        assert built[0].captured_catalog == [
            ("alpha", "First skill"),
            ("beta", "Second skill"),
        ]

    def test_no_provider_reaches_resolver_as_none(self):
        """Without a provider, build() sees deps.skill_catalog_provider is None."""
        from sr2.orchestrator import SR2

        built: list[SkillCatalogCaptureResolver] = []
        original_build = SkillCatalogCaptureResolver.build

        @classmethod
        def tracking_build(cls, config, deps):
            instance = original_build(config, deps)
            built.append(instance)
            return instance

        with (
            patch(
                "sr2.orchestrator._RESOLVERS.get",
                return_value=SkillCatalogCaptureResolver,
            ),
            patch.object(
                SkillCatalogCaptureResolver, "build", tracking_build
            ),
        ):
            SR2(
                pipeline_config=self._layered_config(),
                llm={"default": MockLLM()},
                token_counter=CharacterTokenCounter(),
            )

        assert len(built) == 1
        assert built[0].provider_called is False
        assert built[0].captured_catalog is None

"""Tests for SkillCatalogResolver and the skill_catalog_provider wiring (spc-1131)."""

from __future__ import annotations

from unittest.mock import patch

from spctr.config import AgentConfig, ModelConfig, SpctrConfig
from spctr.skills.core import Skill, SkillRegistry
from sr2.config.models import ResolverConfig
from sr2.pipeline.dependencies import Dependencies
from sr2.pipeline.events import Event, EventPhase
from sr2.protocols.llm import StreamEvent


def _resolver_config(config: dict | None = None) -> ResolverConfig:
    return ResolverConfig(type="skill_catalog", config=config or {})


def _make_resolver(provider=None, config: dict | None = None):
    from spctr.pipeline.skill_catalog_resolver import SkillCatalogResolver

    deps = Dependencies(skill_catalog_provider=provider)
    return SkillCatalogResolver.build(_resolver_config(config), deps)


def _system_layer_config() -> dict:
    return {
        "layers": [
            {
                "name": "system",
                "target": "system",
                "resolvers": [
                    {"type": "skill_catalog", "config": {"header": "## Skills"}}
                ],
            },
            {
                "name": "conversation",
                "target": "messages",
                "resolvers": [{"type": "session"}, {"type": "input"}],
            },
        ]
    }


class _CaptureLLM:
    """Only the external LLM boundary is replaced; retain compiled requests."""

    def __init__(self):
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        yield StreamEvent(type="text", text="fixture reply")
        yield StreamEvent(type="end")

    async def complete(self, request):
        raise AssertionError("Journey must use the streaming turn entry point")


def _turn_event() -> Event:
    return Event(name="turn_start", phase=EventPhase.STARTING, source_layer="engine")


# ---------------------------------------------------------------------------
# Resolver unit tests — build() + resolve() with controlled deps
# ---------------------------------------------------------------------------


class TestSkillCatalogResolver:
    """SkillCatalogResolver renders the provider's (name, description) pairs."""

    async def test_header_and_entries_in_order(self):
        """Configured header plus one formatted entry per catalog pair, in order."""
        resolver = _make_resolver(
            provider=lambda: [
                ("alpha", "First skill"),
                ("beta", "Second skill"),
            ],
            config={"header": "## Available skills"},
        )

        result = await resolver.resolve([_turn_event()])

        assert len(result.content) == 1
        assert result.content[0].text == (
            "## Available skills\n\n- alpha: First skill\n- beta: Second skill"
        )
        assert result.source_layer == "skill_catalog"
        assert result.token_count == len(result.content[0].text) // 4

    async def test_no_header_means_entries_only(self):
        """Default header (empty) emits only the entry lines."""
        resolver = _make_resolver(provider=lambda: [("alpha", "First skill")])

        result = await resolver.resolve([_turn_event()])

        assert result.content[0].text == "- alpha: First skill"

    async def test_custom_entry_format(self):
        """A custom entry_format config key is honored."""
        resolver = _make_resolver(
            provider=lambda: [("alpha", "First skill")],
            config={"entry_format": "* {name} — {description}"},
        )

        result = await resolver.resolve([_turn_event()])

        assert result.content[0].text == "* alpha — First skill"

    async def test_no_provider_injects_nothing(self):
        """Provider None (no harness wiring) → empty content."""
        resolver = _make_resolver(provider=None)

        result = await resolver.resolve([_turn_event()])

        assert result.content == []
        assert result.token_count == 0

    async def test_empty_catalog_injects_nothing(self):
        """Provider returning [] → empty content."""
        resolver = _make_resolver(provider=list)

        result = await resolver.resolve([_turn_event()])

        assert result.content == []
        assert result.token_count == 0

    async def test_refilled_registry_visible_on_next_resolve(self):
        """A provider over a real SkillRegistry picks up refills between resolves."""
        registry = SkillRegistry()
        registry.register(Skill(name="alpha", description="First", content="a"))
        resolver = _make_resolver(provider=registry.catalog)

        first = await resolver.resolve([_turn_event()])
        assert "alpha" in first.content[0].text
        assert "beta" not in first.content[0].text

        registry.register(Skill(name="beta", description="Second", content="b"))
        second = await resolver.resolve([_turn_event()])
        assert "- alpha: First" in second.content[0].text
        assert "- beta: Second" in second.content[0].text

        registry.clear()
        third = await resolver.resolve([_turn_event()])
        assert third.content == []

    def test_subscriptions_and_max_executions_honored(self):
        """Config subscriptions/max_executions flow through like mode_guidance."""
        from spctr.pipeline.skill_catalog_resolver import SkillCatalogResolver
        from sr2.config.models import EventSubscriptionConfig

        config = ResolverConfig(
            type="skill_catalog",
            config={},
            subscriptions=[
                EventSubscriptionConfig(event="turn_end", phase="completed")
            ],
            max_executions=3,
        )
        resolver = SkillCatalogResolver.build(config, Dependencies())

        assert resolver.max_executions == 3
        assert [(s.event_name, s.phase) for s in resolver.subscriptions] == [
            ("turn_end", EventPhase.COMPLETED)
        ]


# ---------------------------------------------------------------------------
# SkillRegistry.catalog()
# ---------------------------------------------------------------------------


class TestSkillRegistryCatalog:
    """catalog() returns (name, description) pairs sorted by name."""

    def test_catalog_sorted_pairs(self):
        registry = SkillRegistry()
        registry.register(Skill(name="beta", description="Second", content="b"))
        registry.register(Skill(name="alpha", description="First", content="a"))

        assert registry.catalog() == [
            ("alpha", "First"),
            ("beta", "Second"),
        ]

    def test_catalog_empty(self):
        assert SkillRegistry().catalog() == []


# ---------------------------------------------------------------------------
# Wiring: Session → SR2, Runtime → Session
# ---------------------------------------------------------------------------


class TestSkillCatalogWiring:
    """The provider threads Runtime.skill_registry.catalog → Session → SR2."""

    async def test_session_passes_provider_into_compiled_system(self):
        """A Session built with skill_catalog_provider compiles the catalog."""
        from spctr.session import Session
        from spctr.tools.registry import ToolRegistry

        config = SpctrConfig(
            agent=AgentConfig(name="catalog-journey"),
            models={
                "default": ModelConfig(model="fixture", base_url="http://unused")
            },
            pipeline=_system_layer_config(),
        )
        registry = SkillRegistry()
        registry.register(
            Skill(name="wat-skill", description="Does the thing", content="body")
        )
        llm = _CaptureLLM()
        session = Session(
            "catalog-journey",
            config,
            llm,
            ToolRegistry(),
            skill_catalog_provider=registry.catalog,
        )

        try:
            events = [
                event async for event in session.stream_message("compile context")
            ]
            assert events
            assert len(llm.requests) == 1
            system = "\n".join(
                block.text for block in llm.requests[-1].system or []
            )
            assert "## Skills" in system
            assert "- wat-skill: Does the thing" in system
        finally:
            session.close()

    def test_runtime_session_uses_skill_registry_catalog(self):
        """Runtime.new_session wires registry.catalog as the provider."""
        from spctr.runtime import Runtime

        config = SpctrConfig(
            agent=AgentConfig(name="catalog-runtime", tools=[]),
            models={
                "default": ModelConfig(model="fixture", base_url="http://unused")
            },
            pipeline=_system_layer_config(),
        )
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=config)

        session = runtime.new_session("frame-1")
        assert session._skill_catalog_provider == runtime.skill_registry.catalog
        assert session._skill_catalog_provider() == runtime.skill_registry.catalog()

    def test_session_without_provider_defaults_none(self):
        """Session() without the kwarg leaves the provider unset (safe)."""
        from spctr.session import Session
        from spctr.tools.registry import ToolRegistry

        config = SpctrConfig(
            agent=AgentConfig(name="catalog-none"),
            models={
                "default": ModelConfig(model="fixture", base_url="http://unused")
            },
            pipeline=_system_layer_config(),
        )
        session = Session(
            "catalog-none", config, _CaptureLLM(), ToolRegistry()
        )
        assert session._skill_catalog_provider is None
        session.close()

"""SelfIdentityResolver: identity, capabilities, interface-scoped guidance (spctr-38).

Covers this bead's AC subset (spec agent-self-knowledge, FR 1-5):
  1. Replayed run contexts on every known interface receive a block naming
     agent name, spctr and the interface, with no external-tool facts; an
     unknown interface gets no block, a successful resolve, and a DEBUG log.
  2. Capability lines match the configured tools (handoff + schedule named;
     no tool_source renders no section); an over-budget block raises
     naming the resolver and the budget.
  3. Interface guidance is interface-scoped: discord renders the discord
     section and zero zulip text, and vice versa; repl renders no guidance
     section.
Plus the plumbing: the session_identity leaf carries current_interface,
Session sets/restores it per turn, the provider dict carries
interface/agent_name, and the resolver is loadable through the
entry-point registry.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from sr2.config.models import ResolverConfig
from sr2.pipeline.dependencies import Dependencies
from sr2.pipeline.events import Event, EventPhase
from sr2.pipeline.resolvers.markdown_file import MarkdownTokenBudgetError
from spctr.config import AgentConfig, ModelConfig, SpctrConfig
from spctr.core import RunContext, RunMode
from spctr.interfaces.interface_tools import (
    get_guidance_section,
    register_guidance_section,
)
from spctr.pipeline import self_identity_resolver as sir
from spctr.pipeline.self_identity_resolver import SelfIdentityResolver
from spctr.session import Session
from spctr.session_identity import current_interface
from spctr.tools.registry import ToolRegistry

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sr2_turn_double import attach, record_turn  # noqa: E402
from sr2.protocols.llm import StreamEvent  # noqa: E402

TURN_EVENT = Event(name="turn_start", phase=EventPhase.STARTING, source_layer="engine")

# Markers for the "no external-tool facts" assertion (FR 3 / NFR): these
# strings must appear nowhere in the rendered block, the resolver module,
# or the interface guidance sections.
_EXTERNAL_TOOL_FACTS = (
    "BEADS_ACTOR",
    "beads actor",
    "capture_signal",
    "capture harness",
    "capture-signal",
    "gmap",
)


def _make_config(name: str = "brokkr") -> SpctrConfig:
    return SpctrConfig(
        agent=AgentConfig(name=name),
        models={
            "default": ModelConfig(model="test-model", base_url="http://test:8000")
        },
        pipeline={
            "layers": [
                {
                    "name": "system",
                    "target": "system",
                    "resolvers": [
                        {"type": "static", "config": {"text": "You are helpful."}}
                    ],
                },
                {
                    "name": "conversation",
                    "target": "messages",
                    "resolvers": [{"type": "session"}, {"type": "input"}],
                },
            ],
        },
    )


def _resolve_config(**config) -> ResolverConfig:
    return ResolverConfig(type="self_identity", config=config, max_executions=1)


def _make_resolver(provider, tool_source=None, **config) -> SelfIdentityResolver:
    """Build through build() with a real Dependencies (the seam shape)."""
    deps = Dependencies(run_context_provider=provider, tool_source=tool_source)
    return SelfIdentityResolver.build(_resolve_config(**config), deps)


async def _block(resolver) -> str:
    result = await resolver.resolve([TURN_EVENT])
    assert result.resolver_name == "self_identity"
    assert result.source_layer == "self_identity"
    return "".join(block.text for block in result.content)


def _no_external_tool_facts(text: str) -> None:
    for fact in _EXTERNAL_TOOL_FACTS:
        assert fact not in text, f"external-tool fact {fact!r} in: {text!r}"


def _make_registry(*names) -> ToolRegistry:
    registry = ToolRegistry()
    for name in names:
        registry.register(name, f"{name} tool", {}, lambda: None)
    return registry


def _provider(interface: str, agent: str = "brokkr") -> dict[str, str]:
    """The shape Session._run_context_provider() returns (replayed)."""
    return {
        "mode": "headless",
        "source": "",
        "interface": interface,
        "agent_name": agent,
    }


# ---------------------------------------------------------------------------
# AC 1 — identity block per interface; no external-tool facts
# ---------------------------------------------------------------------------


class TestIdentityBlock:
    """AC1-r1/r2: each known interface's replayed run context gets a block
    naming agent name, spctr and the interface."""

    async def test_discord_block_names_agent_spctr_and_interface(self):
        """AC1-r1: interface discord, agent brokkr."""
        resolver = _make_resolver(lambda: _provider("discord"))
        text = await _block(resolver)
        assert "brokkr" in text
        assert "spctr" in text
        assert "discord" in text
        _no_external_tool_facts(text)

    @pytest.mark.parametrize("interface", ["zulip", "repl", "tui", "single_shot"])
    async def test_every_known_interface_block_names_its_interface(self, interface):
        """AC1-r2: each interface's block names that interface."""
        resolver = _make_resolver(
            lambda: _provider(interface, agent="miranda")
        )
        text = await _block(resolver)
        assert "miranda" in text
        assert "spctr" in text
        assert interface in text
        _no_external_tool_facts(text)

    async def test_unknown_interface_renders_no_block_with_debug_log(self, caplog):
        """AC1-r3: unknown interface — no block, resolve succeeds, DEBUG log."""
        resolver = _make_resolver(lambda: _provider("carrier_pigeon"))
        with caplog.at_level(
            logging.DEBUG, logger="spctr.pipeline.self_identity_resolver"
        ):
            result = await resolver.resolve([TURN_EVENT])
        assert result.content == []
        assert result.token_count == 0
        debug_lines = [
            record
            for record in caplog.records
            if record.levelno == logging.DEBUG
            and record.name == "spctr.pipeline.self_identity_resolver"
            and "carrier_pigeon" in record.getMessage()
        ]
        assert debug_lines, "expected a DEBUG log naming the unknown interface"

    async def test_no_run_context_renders_nothing(self):
        """NFR: no run_context_provider — no block, no error."""
        resolver = SelfIdentityResolver.build(_resolve_config(), Dependencies())
        result = await resolver.resolve([TURN_EVENT])
        assert result.content == []

    async def test_provider_none_renders_nothing(self):
        """NFR: provider present but returns None — no block, no error."""
        resolver = _make_resolver(lambda: None)
        result = await resolver.resolve([TURN_EVENT])
        assert result.content == []

    async def test_missing_agent_name_renders_nothing(self):
        """agent_name comes from the provider dict; absent means no block."""
        resolver = _make_resolver(
            lambda: {"mode": "headless", "source": "", "interface": "discord"}
        )
        result = await resolver.resolve([TURN_EVENT])
        assert result.content == []

    async def test_no_external_tool_facts_anywhere(self):
        """FR 3: no external-tool facts in the resolver, the guidance
        sections or the rendered blocks."""
        module_text = Path(inspect.getsourcefile(sir)).read_text()
        for fact in _EXTERNAL_TOOL_FACTS:
            assert fact not in module_text, f"{fact!r} in resolver module"
        for interface in ("discord", "zulip", "repl", "tui", "single_shot"):
            section = get_guidance_section(interface) or ""
            _no_external_tool_facts(section)
            _no_external_tool_facts(
                await _block(_make_resolver(lambda: _provider(interface)))
            )


# ---------------------------------------------------------------------------
# AC 2 — capability lines derived from configured tools
# ---------------------------------------------------------------------------


class TestCapabilityLines:
    async def test_handoff_and_schedule_named_as_entry_points(self):
        """AC2-r1: both configured capability tools get one line each.

        A real ToolRegistry (the real producer of to_sr2_definitions()),
        so the derivation runs end to end, not against a fake shaped to
        this test's own assumptions.
        """
        registry = _make_registry("handoff", "schedule")
        resolver = _make_resolver(
            lambda: _provider("discord"), tool_source=registry
        )
        text = await _block(resolver)
        assert "handoff" in text
        assert "schedule" in text
        lines = sir._capability_lines_for(["handoff", "schedule"])
        assert lines and all(line in text for line in lines)

    async def test_lines_match_exactly_the_registered_capability_tools(self):
        """Only the registered capability tools render lines, and every
        line names a registered tool: unknown tools contribute nothing."""
        registry = _make_registry(
            "handoff", "schedule", "reminder", "generate_image", "terminal"
        )
        resolver = _make_resolver(
            lambda: _provider("repl", agent="miranda"), tool_source=registry
        )
        text = await _block(resolver)
        lines = sir._capability_lines_for(
            ["handoff", "schedule", "reminder", "generate_image", "terminal"]
        )
        assert len(lines) == 3, "only the three known capability tools render"
        for line in lines:
            assert line in text
        assert "generate_image" not in text
        assert "terminal" not in text

    async def test_missing_tool_source_renders_no_capability_section(self):
        """AC2-r2: tool_source None — no capability section, identity still
        renders, resolve succeeds."""
        resolver = _make_resolver(lambda: _provider("repl", agent="miranda"))
        text = await _block(resolver)
        assert "miranda" in text
        assert "repl" in text
        assert "capabilit" not in text.lower()
        assert "handoff" not in text
        assert "schedule" not in text

    async def test_over_budget_raises_naming_resolver_and_budget(self):
        """AC2-r3: over max_tokens raises (no truncation), naming the
        resolver and its budget."""
        resolver = _make_resolver(lambda: _provider("discord"), max_tokens=10)
        with pytest.raises(MarkdownTokenBudgetError) as excinfo:
            await resolver.resolve([TURN_EVENT])
        message = str(excinfo.value)
        assert "SelfIdentityResolver" in message
        assert "10" in message

    @pytest.mark.parametrize("bad", [0, -1, 2.5, "400", True])
    def test_max_tokens_must_be_positive_int_or_none(self, bad):
        with pytest.raises(ValueError):
            _make_resolver(lambda: None, max_tokens=bad)


# ---------------------------------------------------------------------------
# AC 6 — interface-scoped guidance
# ---------------------------------------------------------------------------


class TestInterfaceGuidance:
    async def test_discord_turn_contains_discord_section_zero_zulip(self):
        """AC6-r1."""
        resolver = _make_resolver(lambda: _provider("discord"))
        text = await _block(resolver)
        assert "## Discord interface" in text
        assert "auto-attached" in text  # path auto-attach convention
        assert "Zulip" not in text

    async def test_zulip_turn_contains_zulip_section_zero_discord(self):
        """AC6-r2."""
        resolver = _make_resolver(lambda: _provider("zulip", agent="miranda"))
        text = await _block(resolver)
        assert "## Zulip interface" in text
        assert "Discord" not in text

    async def test_repl_turn_has_no_guidance_section(self):
        """AC6-r3: repl registers no section — identity renders, guidance
        does not."""
        resolver = _make_resolver(lambda: _provider("repl", agent="miranda"))
        text = await _block(resolver)
        assert "## Self-identity" in text
        remainder = text.split("## Self-identity", 1)[1]
        assert "## " not in remainder, "no second section on repl"

    def test_interface_modules_own_registered_sections(self):
        """FR 5: the sections are static text owned by the interface
        modules, registered under the interface names."""
        discord_section = get_guidance_section("discord")
        assert discord_section is not None
        assert "auto-attached" in discord_section
        zulip_section = get_guidance_section("zulip")
        assert zulip_section is not None
        assert "stream" in zulip_section
        for interface in ("repl", "tui", "single_shot", "carrier_pigeon", None):
            assert get_guidance_section(interface) is None

    def test_register_overwrites_does_not_stack(self):
        register_guidance_section("_test_iface", "one")
        register_guidance_section("_test_iface", "two")
        assert get_guidance_section("_test_iface") == "two"


# ---------------------------------------------------------------------------
# Session plumbing — provider keys, current_interface, entry point
# ---------------------------------------------------------------------------


class TestSessionPlumbing:
    def test_provider_dict_carries_interface_and_agent_name(self):
        """FR 1: the provider additionally returns interface and agent_name
        alongside mode/source/area."""
        with patch("spctr.session.SR2") as mock_sr2:
            mock_sr2.return_value = MagicMock()
            session = Session(
                frame_id="f",
                config=_make_config(name="miranda"),
                llm=MagicMock(),
                registry=MagicMock(),
            )
        call_kwargs = mock_sr2.call_args.kwargs
        provider = call_kwargs.get("run_context_provider")
        assert provider is not None, "run_context_provider must reach SR2"
        assert provider() is None

        session.set_run_context(
            RunContext(
                interface="discord",
                mode=RunMode.HEADLESS,
                source=None,
                area="spctr",
            )
        )
        ctx = provider()
        assert ctx["mode"] == "headless"
        assert ctx["source"] == ""
        assert ctx["interface"] == "discord"
        assert ctx["agent_name"] == "miranda"
        assert ctx["area"] == "spctr"

    async def test_turn_sets_current_interface_and_restores(self):
        """The turn sets current_interface to the run context's interface
        and restores the caller's value on exit (mirrors current_session_id
        in stream_message)."""

        async def _turn(user_input=None, **_kw):
            observed.append(current_interface.get())
            record_turn(sr2._history, user_input, [])
            yield StreamEvent(type="text", text="ok")
            yield StreamEvent(type="end")

        sr2 = attach(MagicMock())
        sr2.turn = _turn
        with patch("spctr.session.SR2", return_value=sr2):
            session = Session(
                frame_id="f2",
                config=_make_config(name="brokkr"),
                llm=MagicMock(),
                registry=MagicMock(),
            )
        session.set_run_context(
            RunContext(interface="zulip", mode=RunMode.INTERACTIVE, source=None)
        )
        session.sr2 = sr2

        observed: list[str | None] = []
        token = current_interface.set("outer")
        try:
            async for _ in session.stream_message("hi"):
                pass
        finally:
            current_interface.reset(token)

        assert observed == ["zulip"]
        assert current_interface.get() is None


def test_session_identity_module_is_a_leaf():
    """current_interface lives beside current_session_id in the leaf
    module, which imports nothing from spctr."""
    import spctr.session_identity as si

    assert si.current_interface.get() is None
    tree = ast.parse(Path(inspect.getsourcefile(si)).read_text())
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    offenders = [n for n in imported if n == "spctr" or n.startswith("spctr.")]
    assert offenders == []


def test_self_identity_entry_point_is_registered():
    """The resolver type is loadable through the sr2.resolvers entry-point
    registry (base.yaml declares it there)."""
    import importlib.metadata

    entries = {
        entry.name: entry
        for entry in importlib.metadata.entry_points(group="sr2.resolvers")
    }
    entry = entries.get("self_identity")
    assert entry is not None
    assert entry.value == (
        "spctr.pipeline.self_identity_resolver:SelfIdentityResolver"
    )
    assert entry.load() is SelfIdentityResolver

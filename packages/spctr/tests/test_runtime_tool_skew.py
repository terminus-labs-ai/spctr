"""Tool/class skew at startup — skip and warn, do not kill the process (spctr-11).

A role config can name a tool class the running harness does not have yet
(role configs move, the container image does not). Under that version skew
the whole agent-config load used to abort at ``_register_config_tools`` and
the bot exited 5 before serving anything — one stale tool line bricked an
otherwise fine agent. A declared builtin whose class_path cannot be imported
or whose class is missing from the module must therefore be skipped with a
visible WARNING, while genuine registration failures (anything else the
constructor raises) stay fatal at startup. The config-reload path
(strict=False) keeps its existing tolerate-everything behavior.

Rows (case table):
  AC1-r1  startup, module missing        -> skip + WARNING naming it; siblings register
  AC1-r2  startup, class missing         -> same graceful skip
  AC2-r1  startup, constructor TypeError -> still raises (tolerance is cause-limited)
  AC3-r1  startup, all clean             -> registered, no warnings at all
  AC3-r2  reload (strict=False)          -> unchanged: warn + keep previous, any cause
"""

from __future__ import annotations

import logging
from unittest.mock import patch

import pytest

from spctr.config import AgentConfig, ModelConfig, SpctrConfig, ToolConfig

# Existing importable builtin with an optional-arg constructor — the sibling
# that must survive alongside a skew entry, and the reload baseline.
# Real class_paths are DOT-separated: register_from_class_path does
# rsplit(".", 1) and imports the prefix as a module.
FILE_READ = "spctr.tools.builtins.file_read.FileReadTool"


def _make_config(tools: list[ToolConfig]) -> SpctrConfig:
    return SpctrConfig(
        agent=AgentConfig(name="test", tools=tools),
        models={"default": ModelConfig(model="test-model", base_url="http://test:8000")},
        pipeline={
            "layers": [
                {
                    "name": "system",
                    "target": "system",
                    "resolvers": [{"type": "static", "config": {"text": "You are helpful."}}],
                },
                {
                    "name": "tools",
                    "target": "tools",
                    "resolvers": [],
                    "tool_providers": [{"type": "spctr_tools"}],
                },
                {
                    "name": "conversation",
                    "target": "messages",
                    "resolvers": [{"type": "session"}, {"type": "input"}],
                },
            ]
        },
    )


def _warning_records(caplog) -> list:
    return [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and r.name == "spctr.runtime"
    ]


class TestStartupSkew:
    def test_ac1_r1_missing_module_skips_with_warning_and_keeps_siblings(
        self, caplog
    ):
        """Declared class_path in a nonexistent module: the Runtime constructs,
        the sibling registers, exactly one WARNING names the class_path and error."""
        from spctr.runtime import Runtime

        missing = "spctr.tools.builtins.does_not_exist_yet.SomeBrandNewTool"
        cfg = _make_config(
            tools=[
                ToolConfig(name="missing", class_path=missing, config={}),
                ToolConfig(name="file_read", class_path=FILE_READ, config={}),
            ]
        )
        with caplog.at_level(logging.WARNING, logger="spctr.runtime"):
            with patch("spctr.live_llm.LiteLLMCallable"):
                runtime = Runtime(config=cfg)

        # The load completed and the surviving tool registered.
        assert "file_read" in runtime.registry
        assert "missing" not in runtime.registry

        warnings = _warning_records(caplog)
        assert len(warnings) == 1
        msg = warnings[0].getMessage()
        assert missing in msg
        assert "No module named" in msg  # the ModuleNotFoundError text

    def test_ac1_r2_missing_class_skips_with_warning_and_keeps_siblings(
        self, caplog
    ):
        """Module imports but the class is gone (renamed upstream): same skip."""
        from spctr.runtime import Runtime

        missing = "spctr.tools.builtins.file_read.NoSuchToolAnywhere"
        cfg = _make_config(
            tools=[
                ToolConfig(name="missing", class_path=missing, config={}),
                ToolConfig(name="file_read", class_path=FILE_READ, config={}),
            ]
        )
        with caplog.at_level(logging.WARNING, logger="spctr.runtime"):
            with patch("spctr.live_llm.LiteLLMCallable"):
                runtime = Runtime(config=cfg)

        assert "file_read" in runtime.registry
        assert "missing" not in runtime.registry

        warnings = _warning_records(caplog)
        assert len(warnings) == 1
        msg = warnings[0].getMessage()
        assert missing in msg
        assert "has no attribute" in msg  # the AttributeError text

    def test_ac2_r1_construction_error_still_aborts_startup(self, caplog):
        """A bad config kwarg (TypeError from the constructor) is NOT skew —
        the load must still abort exactly as before."""
        from spctr.runtime import Runtime

        cfg = _make_config(
            tools=[
                ToolConfig(
                    name="file_read",
                    class_path=FILE_READ,
                    config={"bogus_kwarg": "not accepted by FileReadTool"},
                )
            ]
        )
        with caplog.at_level(logging.WARNING, logger="spctr.runtime"):
            with patch("spctr.live_llm.LiteLLMCallable"):
                with pytest.raises(TypeError):
                    Runtime(config=cfg)

    def test_ac3_r1_clean_registration_produces_no_warnings(self, caplog):
        """Success path unchanged: tools register, zero warning records anywhere."""
        from spctr.runtime import Runtime

        cfg = _make_config(
            tools=[ToolConfig(name="file_read", class_path=FILE_READ, config={})]
        )
        with caplog.at_level(logging.WARNING):
            with patch("spctr.live_llm.LiteLLMCallable"):
                runtime = Runtime(config=cfg)

        assert "file_read" in runtime.registry
        assert _warning_records(caplog) == []
        assert caplog.records == []


class TestReloadPathUnchanged:
    def test_ac3_r2_reload_drops_in_module_missing_class_path(
        self, runtime_factory, caplog
    ):
        """Reload (strict=False) tolerates every cause, same as today: prior
        registration kept, warning logged, no exception raised."""
        runtime = runtime_factory(
            _make_config([ToolConfig(name="file_read", class_path=FILE_READ)])
        )
        assert "file_read" in runtime.registry

        missing = "spctr.tools.builtins.does_not_exist_yet.SomeBrandNewTool"
        reloaded = _make_config(
            tools=[
                ToolConfig(name="file_read", class_path=FILE_READ),
                ToolConfig(name="missing", class_path=missing),
            ]
        )
        with caplog.at_level(logging.WARNING, logger="spctr.runtime"):
            applied = runtime.apply_config(reloaded)

        assert "agent.tools" in applied
        # Prior registration kept despite the reload's broken entry.
        assert "file_read" in runtime.registry
        assert "missing" not in runtime.registry

        warnings = _warning_records(caplog)
        assert len(warnings) == 1
        msg = warnings[0].getMessage()
        assert missing in msg
        assert "config reload" in msg

    def test_ac3_r2b_reload_construction_error_also_tolerated(
        self, runtime_factory, caplog
    ):
        """strict=False stays cause-agnostic even after the startup carve-out:
        a TypeError during reload still only warns. The re-registration of
        the same (now broken) tool fails before it can re-add its name, so
        the name is retired — but no exception escapes, which is the
        behavior the row pins."""
        runtime = runtime_factory(
            _make_config([ToolConfig(name="file_read", class_path=FILE_READ)])
        )
        assert "file_read" in runtime.registry

        reloaded = _make_config(
            tools=[
                ToolConfig(
                    name="file_read",
                    class_path=FILE_READ,
                    config={"bogus_kwarg": "would abort at startup"},
                )
            ]
        )
        with caplog.at_level(logging.WARNING, logger="spctr.runtime"):
            runtime.apply_config(reloaded)

        # Tolerated (no raise) — but since the re-registration itself failed,
        # the tool is no longer registered under its name.
        assert "file_read" not in runtime.registry
        warnings = _warning_records(caplog)
        assert len(warnings) == 1
        assert FILE_READ in warnings[0].getMessage()
        assert "config reload" in warnings[0].getMessage()


@pytest.fixture
def runtime_factory():
    """Build Runtimes with the LLM construction stubbed out."""

    def _build(config: SpctrConfig):
        from spctr.runtime import Runtime

        with patch("spctr.live_llm.LiteLLMCallable"):
            return Runtime(config=config)

    return _build

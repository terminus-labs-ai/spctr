"""Tests for config loading (Step 3: restructured config)."""
from __future__ import annotations

import pytest
from pydantic import ValidationError
from spctr.config import (
    AgentConfig,
    HookConfig,
    ModelConfig,
    SpctrConfig,
    ToolConfig,
    load_config,
)


# ---------------------------------------------------------------------------
# ModelConfig
# ---------------------------------------------------------------------------

class TestModelConfig:
    def test_minimal(self):
        cfg = ModelConfig(model="openai/gpt-4o")
        assert cfg.model == "openai/gpt-4o"
        assert cfg.base_url is None

    def test_with_base_url(self):
        cfg = ModelConfig(model="openai/qwen3:27b", base_url="http://localhost:11438/v1")
        assert cfg.base_url == "http://localhost:11438/v1"


# ---------------------------------------------------------------------------
# AgentConfig — new shape (no model/base_url/system_prompt)
# ---------------------------------------------------------------------------

class TestAgentConfig:
    def test_defaults(self):
        cfg = AgentConfig()
        assert cfg.name == "spctr"
        assert cfg.tools == []

    def test_no_model_field(self):
        """AgentConfig must NOT have model/base_url/system_prompt."""
        cfg = AgentConfig()
        assert not hasattr(cfg, "model"), "model field must be removed from AgentConfig"
        assert not hasattr(cfg, "base_url"), "base_url must be removed"
        assert not hasattr(cfg, "system_prompt"), "system_prompt must be removed"

    def test_with_tools(self):
        cfg = AgentConfig(tools=[
            ToolConfig(name="search", class_path="spctr.tools:Search")
        ])
        assert len(cfg.tools) == 1
        assert cfg.tools[0].name == "search"


# ---------------------------------------------------------------------------
# SpctrConfig — new shape with models + pipeline
# ---------------------------------------------------------------------------

class TestSpctrConfig:
    def _make_pipeline_dict(self):
        return {
            "layers": [
                {
                    "name": "system",
                    "target": "system",
                    "resolvers": [{"type": "static", "config": {"text": "Hello"}}],
                }
            ]
        }

    def test_minimal_valid_config(self):
        cfg = SpctrConfig(
            agent=AgentConfig(),
            models={"default": ModelConfig(model="openai/gpt-4o")},
            pipeline=self._make_pipeline_dict(),
        )
        assert cfg.agent.name == "spctr"
        assert "default" in cfg.models
        assert len(cfg.pipeline.layers) == 1

    def test_models_required(self):
        with pytest.raises((ValidationError, TypeError)):
            SpctrConfig(agent=AgentConfig(), pipeline=self._make_pipeline_dict())

    def test_pipeline_required(self):
        with pytest.raises((ValidationError, TypeError)):
            SpctrConfig(
                agent=AgentConfig(),
                models={"default": ModelConfig(model="openai/gpt-4o")},
            )

 


# ---------------------------------------------------------------------------
# load_config from YAML — new structure
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_load_full_config(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "agent:\n"
            "  name: my-agent\n"
            "\n"
            "models:\n"
            "  default:\n"
            "    model: openai/qwen3:27b\n"
            "    base_url: http://localhost:11438/v1\n"
            "\n"
            "pipeline:\n"
            "  token_budget: 100000\n"
            "  layers:\n"
            "    - name: system\n"
            "      target: system\n"
            "      resolvers:\n"
            "        - type: static\n"
            "          config:\n"
            "            text: You are a helpful assistant.\n"
            "    - name: tools\n"
            "      target: tools\n"
            "      resolvers: []\n"
            "      tool_providers:\n"
            "        - type: spctr_tools\n"
            "    - name: conversation\n"
            "      target: messages\n"
            "      resolvers:\n"
            "        - type: session\n"
            "        - type: input\n"
        )
        cfg = load_config(str(config_file))
        assert cfg.agent.name == "my-agent"
        assert cfg.models["default"].model == "openai/qwen3:27b"
        assert cfg.models["default"].base_url == "http://localhost:11438/v1"
        assert cfg.pipeline.token_budget == 100000
        assert len(cfg.pipeline.layers) == 3

    def test_load_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")

    def test_load_none_returns_error(self):
        """load_config(None) must raise — pipeline is now required."""
        with pytest.raises(Exception):
            load_config(None)

    def test_smoke_yaml_loads(self):
        """smoke.yaml (migrated) loads without errors."""
        import pathlib
        smoke = pathlib.Path(__file__).parent.parent / "smoke.yaml"
        if smoke.exists():
            cfg = load_config(str(smoke))
            assert cfg.agent is not None
            assert cfg.models is not None
            assert cfg.pipeline is not None


# ----------------------------------------------------------------------
# hooks — lifecycle hook config validation (spc-1180, AC 1 / FR 1)
# The runner side (AC 2, AC 3) lives in test_hooks.py.
# ----------------------------------------------------------------------


def _pipeline_dict() -> dict:
    return {
        "layers": [
            {
                "name": "system",
                "target": "system",
                "resolvers": [{"type": "static", "config": {"text": "Hello"}}],
            }
        ]
    }


def _config(**overrides) -> SpctrConfig:
    base = {
        "agent": {},
        "models": {"default": {"model": "openai/gpt-4o"}},
        "pipeline": _pipeline_dict(),
    }
    base.update(overrides)
    return SpctrConfig(**base)


class TestSpctrConfigHooksValidation:
    def test_ac1_r1_unknown_key_fails_load_naming_key(self):
        """AC1-r1: SpctrConfig fixture with hooks={"Bogus": [{"command":
        "true"}]} raises on load, and the error text contains `Bogus`."""
        with pytest.raises(ValidationError) as excinfo:
            _config(hooks={"Bogus": [{"command": "true"}]})
        assert "Bogus" in str(excinfo.value)
        # The offending key is named as the problem, not buried in a
        # generic message.
        assert "hooks" in str(excinfo.value)

    def test_ac1_r2_askuserquestion_reserved_accepted(self):
        """AC1-r2: hooks={"AskUserQuestion": [{"command": "true"}]} loads
        successfully; AskUserQuestion is accepted as reserved (in
        hooks.EVENTS). No-emission assertion lives in test_hooks.py
        (test_ac1_r2_..._and_not_emitted)."""
        cfg = _config(hooks={"AskUserQuestion": [{"command": "true"}]})
        assert cfg.hooks["AskUserQuestion"] == [HookConfig(command="true")]

    def test_mixed_valid_and_invalid_key_names_invalid(self):
        """A valid key alongside an invalid one still fails, naming the
        invalid key."""
        with pytest.raises(ValidationError) as excinfo:
            _config(hooks={
                "Stop": [{"command": "true"}],
                "Stopped": [{"command": "true"}],
            })
        message = str(excinfo.value)
        assert "Stopped" in message
        # The offending key is named in the "unknown hook event name" part
        # of the message; the known-events list that follows is not the
        # offender.
        offending = message.split("unknown hook event name", 1)[1]
        offending = offending.split(";", 1)[0].strip()
        assert offending == "'Stopped'"

    def test_known_event_keys_load(self):
        """All emitted events plus the reserved one load without error."""
        cfg = _config(hooks={
            "SessionStart": [{"command": "true"}],
            "UserPromptSubmit": [{"command": "true"}],
            "Stop": [{"command": "true"}],
            "AskUserQuestion": [{"command": "true", "interfaces": ["repl"]}],
        })
        assert set(cfg.hooks) == {
            "SessionStart", "UserPromptSubmit", "Stop", "AskUserQuestion"
        }
        assert cfg.hooks["AskUserQuestion"][0].interfaces == ["repl"]

    def test_hooks_default_empty(self):
        """FR 1: the hooks field defaults to an empty mapping."""
        cfg = _config()
        assert cfg.hooks == {}

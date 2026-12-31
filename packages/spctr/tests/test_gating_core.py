"""Selector core tests: model resolution, shared per-turn selection, fail-open."""

from __future__ import annotations

import json

import pytest
from sr2.config.models import ConfigError, ToolProviderConfig
from sr2.models import TextBlock, TokenUsage, ToolDefinition
from sr2.pipeline.dependencies import Dependencies
from sr2.pipeline.events import Event, EventPhase
from sr2.protocols.llm import CompletionResponse

from spctr.gating.core import reset_shared_state
from spctr.gating.core import _build_manifest, _parse_selection
from spctr.gating.skill_gate import SkillGateResolver
from spctr.gating.tool_gate import ToolGateProvider


# ---------------------------------------------------------------------------
# Fakes — the only external boundary replaced is the selector LLM.
# ---------------------------------------------------------------------------


class FakeSelectorLLM:
    """Counts selector calls and returns a fixed payload."""

    def __init__(self, payload: str | None = None, error: Exception | None = None):
        self.calls = 0
        self.payload = payload
        self.error = error
        self.requests: list = []

    async def complete(self, request):
        self.calls += 1
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return CompletionResponse(
            id="sel",
            content=[TextBlock(text=self.payload or "")],
            stop_reason="end_turn",
            usage=TokenUsage(),
        )

    async def stream(self, request):
        raise AssertionError("the selector must use complete()")


class FakeToolSource:
    def __init__(self, *defs: ToolDefinition) -> None:
        self._defs = list(defs)

    def to_sr2_definitions(self) -> list[ToolDefinition]:
        return list(self._defs)


def selection_payload(*entries: dict) -> str:
    return json.dumps({"selections": list(entries)})


def tool_def(name: str, description: str = "") -> ToolDefinition:
    return ToolDefinition(name=name, description=description, input_schema={"type": "object"})


_BUILTIN_CLASS_PATHS = (
    "spctr.tools.builtins.terminal.TerminalTool",
    "spctr.tools.builtins.file_read.FileReadTool",
    "spctr.tools.builtins.file_write.FileWriteTool",
    "spctr.tools.builtins.edit.EditTool",
    "spctr.tools.builtins.grep.GrepTool",
    "spctr.tools.builtins.glob.GlobTool",
    "spctr.tools.builtins.code_exec.CodeExecTool",
    "spctr.tools.builtins.web_search.WebSearchTool",
    "spctr.tools.builtins.read_symbol.ReadSymbolTool",
    "spctr.tools.builtins.complete_step.CompleteStepTool",
    "spctr.tools.builtins.handoff.HandoffTool",
    "spctr.tools.builtins.load_skill.LoadSkillTool",
    "spctr.tools.builtins.test_guard.GuardTool",
    "spctr.tools.builtins.generate_image.GenerateImageTool",
    "spctr.tools.builtins.glyph.GlyphSearchTool",
    "spctr.tools.builtins.beads.BeadsQueryTool",
    "spctr.tools.builtins.beads.BeadsCreateTool",
    "spctr.tools.builtins.beads.BeadsUpdateTool",
    "spctr.tools.builtins.beads.BeadsCommentTool",
    "spctr.tools.builtins.beads.BeadsDepTool",
    "spctr.tools.builtins.github.GitHubReadFileTool",
    "spctr.tools.builtins.github.GitHubListFilesTool",
    "spctr.tools.builtins.github.GitHubSearchCodeTool",
    "spctr.tools.builtins.github.GitHubListIssuesTool",
    "spctr.tools.builtins.github.GitHubReadIssueTool",
    "spctr.tools.builtins.github.GitHubWriteIssueTool",
    "spctr.tools.builtins.github.GitHubCommentTool",
    "spctr.tools.builtins.github.GitHubListPullRequestsTool",
    "spctr.tools.builtins.github.GitHubReadPullRequestTool",
    "spctr.tools.builtins.github.GitHubWriteFileTool",
    "spctr.tools.builtins.github.GitHubCreateBranchTool",
    "spctr.tools.builtins.github.GitHubCreatePullRequestTool",
)


def _real_builtin_registry(tmp_path):
    """Build the real registry with constructor-only local configuration."""
    from spctr.skills.core import SkillRegistry
    from spctr.tools.registry import ToolRegistry

    registry = ToolRegistry()
    for class_path in _BUILTIN_CLASS_PATHS:
        config = {}
        if class_path.startswith("spctr.tools.builtins.github."):
            config["repo"] = "owner/repo"
        if class_path.startswith("spctr.tools.builtins.beads."):
            config["base_url"] = "http://127.0.0.1:1"
        if class_path.endswith(("WebSearchTool", "GlyphSearchTool")):
            config["base_url"] = "http://127.0.0.1:1"
        if class_path.endswith("HandoffTool"):
            config["agents_root"] = str(tmp_path)
        if class_path.endswith("LoadSkillTool"):
            config["registry"] = SkillRegistry()
        if class_path.endswith("CompleteStepTool"):
            config["plans_root"] = str(tmp_path)
        if class_path.endswith("GenerateImageTool"):
            config["output_dir"] = str(tmp_path)
        registry.register_from_class_path(class_path, config)
    return registry


_PURPOSE_CLAUSES = {
    "terminal": "build, fix, test, or inspect the workspace",
    "file_read": "inspect source, config, or notes",
    "file_write": "create or update files",
    "edit": "fix code or make targeted changes",
    "grep": "find code or text",
    "glob": "locate files",
    "code_exec": "calculations or checks",
    "web_search": "research facts or documentation",
    "read_symbol": "building or fixing code",
    "complete_step": "planning task when its work is finished",
    "handoff": "delegate a work task",
    "test_guard": "verifying a test fix or build",
    "generate_image": "image-creation request",
    "glyph_search": "building or fixing Godot code",
    "beads_query": "find or assess work to claim, build, or report",
    "beads_create": "claimed, tracked, or reported",
    "beads_update": "claim, advance, or report on work",
    "beads_comment": "record progress, findings, or a report",
    "beads_dep": "organize or unblock planned work",
    "github_read_file": "inspect code or docs",
    "github_list_files": "explore the codebase",
    "github_search_code": "locate code",
    "github_list_issues": "find or assess work to claim, build, or report",
    "github_read_issue": "understand work to claim, build, or report",
    "github_write_issue": "track or report on work",
    "github_comment": "record progress, findings, or a report",
    "github_list_pull_requests": "find or review work in progress",
    "github_read_pull_request": "review or assess work in progress",
    "github_write_file": "building or fixing work",
    "github_create_branch": "start work on a fix, feature, or other change",
    "github_create_pull_request": "propose or report completed work",
}


def make_deps(
    llm,
    *,
    session_id: str = "sess-gating",
    tool_source=None,
    skill_catalog=None,
    skill_content=None,
) -> Dependencies:
    if llm is not None and not isinstance(llm, dict):
        llm = {"default": llm}
    return Dependencies(
        llm=llm,
        session_id=session_id,
        tool_source=tool_source,
        skill_catalog_provider=(lambda: skill_catalog) if skill_catalog is not None else None,
        skill_content_provider=skill_content,
    )


def make_tool_gate(deps: Dependencies, config: dict | None = None) -> ToolGateProvider:
    return ToolGateProvider.build(
        ToolProviderConfig(type="tool_gate", config=config or {}), deps
    )


def make_skill_gate(deps: Dependencies, config: dict | None = None) -> SkillGateResolver:
    from sr2.config.models import ResolverConfig

    return SkillGateResolver.build(ResolverConfig(type="skill_gate", config=config or {}), deps)


def user_input_event(text: str) -> Event:
    return Event(
        name="user_input", phase=EventPhase.COMPLETED, source_layer="engine", data=[TextBlock(text=text)]
    )


def turn_events(text: str = "fix the login bug") -> list[Event]:
    return [
        Event(name="turn_start", phase=EventPhase.COMPLETED, source_layer="engine"),
        user_input_event(text),
    ]


@pytest.fixture(autouse=True)
def _fresh_gating_state():
    reset_shared_state()
    yield
    reset_shared_state()


# ---------------------------------------------------------------------------
# Selection parsing and manifest
# ---------------------------------------------------------------------------


class TestParseSelection:
    def test_valid_payload(self):
        candidates = _parse_selection(selection_payload({"name": "t1", "kind": "tool", "confidence": 0.9}))
        assert [(c.name, c.kind, c.confidence) for c in candidates] == [("t1", "tool", 0.9)]

    def test_not_json_raises(self):
        with pytest.raises(ValueError):
            _parse_selection("not json")

    def test_missing_selections_raises(self):
        with pytest.raises(ValueError):
            _parse_selection(json.dumps({"nope": []}))

    def test_bad_kind_raises(self):
        with pytest.raises(ValueError):
            _parse_selection(json.dumps({"selections": [{"name": "x", "kind": "macro", "confidence": 0.5}]}))

    def test_manifest_sections(self):
        manifest = _build_manifest(
            [tool_def("t1", "Run things")],
            [("alpha", "Does alpha things")],
        )
        assert manifest == "tools:\n- t1: Run things\nskills:\n- alpha: Does alpha things"

    def test_real_builtin_descriptions_are_nonempty_and_purpose_shaped(self, tmp_path):
        """AC1-r1/r2: every production-registered definition has work purpose."""
        import yaml

        from spctr.config import load_config
        from spctr.runtime import Runtime
        from spctr.skills.core import SkillRegistry

        tools = []
        for class_path in _BUILTIN_CLASS_PATHS:
            config = {}
            if class_path.startswith("spctr.tools.builtins.github."):
                config["repo"] = "owner/repo"
            if class_path.startswith("spctr.tools.builtins.beads."):
                config["base_url"] = "http://127.0.0.1:1"
            if class_path.endswith(("WebSearchTool", "GlyphSearchTool")):
                config["base_url"] = "http://127.0.0.1:1"
            if class_path.endswith("HandoffTool"):
                config["agents_root"] = str(tmp_path)
            if class_path.endswith("CompleteStepTool"):
                config["plans_root"] = str(tmp_path)
            if class_path.endswith("GenerateImageTool"):
                config["output_dir"] = str(tmp_path)
            tools.append(
                {
                    "name": class_path.rsplit(".", 1)[-1],
                    "class_path": class_path,
                    "config": config,
                }
            )
        config_path = tmp_path / "builtins.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "agent": {"name": "gating-test", "tools": tools},
                    "models": {
                        "default": {
                            "model": "test/model",
                            "base_url": "http://127.0.0.1:1",
                        }
                    },
                    "pipeline": {
                        "layers": [
                            {
                                "name": "conversation",
                                "target": "messages",
                                "resolvers": [{"type": "input"}],
                            }
                        ]
                    },
                    "provenance_store_path": "",
                    "memory_store_dsn": "",
                }
            )
        )
        config = load_config(config_path)
        for tool in config.agent.tools:
            if tool.class_path.endswith("LoadSkillTool"):
                tool.config["registry"] = SkillRegistry()
        definitions = Runtime(config).registry.to_sr2_definitions()
        assert {definition.name for definition in definitions} == {
            "terminal",
            "bash",
            "file_read",
            "file_write",
            "edit",
            "grep",
            "glob",
            "code_exec",
            "web_search",
            "read_symbol",
            "complete_step",
            "handoff",
            "load_skill",
            "test_guard",
            "generate_image",
            "glyph_search",
            "beads_query",
            "beads_create",
            "beads_update",
            "beads_comment",
            "beads_dep",
            "github_read_file",
            "github_list_files",
            "github_search_code",
            "github_list_issues",
            "github_read_issue",
            "github_write_issue",
            "github_comment",
            "github_list_pull_requests",
            "github_read_pull_request",
            "github_write_file",
            "github_create_branch",
            "github_create_pull_request",
        }
        for definition in definitions:
            assert definition.description.strip(), definition.name

        by_name = {definition.name: definition for definition in definitions}
        for name, phrase in _PURPOSE_CLAUSES.items():
            assert phrase in by_name[name].description, name
        assert _PURPOSE_CLAUSES["terminal"] in by_name["bash"].description

        from spctr.tools.builtins.load_skill import LoadSkillTool

        assert by_name["load_skill"].description == LoadSkillTool.description
        assert "reference in your work" in by_name["load_skill"].description

    def test_real_registry_manifest_contains_execution_purpose_clauses(self, tmp_path):
        """AC2-r1: Runtime's registry feeds purpose clauses into the manifest."""
        import yaml

        from spctr.config import load_config
        from spctr.runtime import Runtime
        from spctr.skills.core import SkillRegistry

        tools = []
        for class_path in _BUILTIN_CLASS_PATHS:
            config = {}
            if class_path.startswith("spctr.tools.builtins.github."):
                config["repo"] = "owner/repo"
            if class_path.startswith("spctr.tools.builtins.beads."):
                config["base_url"] = "http://127.0.0.1:1"
            if class_path.endswith(("WebSearchTool", "GlyphSearchTool")):
                config["base_url"] = "http://127.0.0.1:1"
            if class_path.endswith("HandoffTool"):
                config["agents_root"] = str(tmp_path)
            if class_path.endswith("CompleteStepTool"):
                config["plans_root"] = str(tmp_path)
            if class_path.endswith("GenerateImageTool"):
                config["output_dir"] = str(tmp_path)
            tools.append(
                {
                    "name": class_path.rsplit(".", 1)[-1],
                    "class_path": class_path,
                    "config": config,
                }
            )
        config_path = tmp_path / "builtins.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "agent": {"name": "gating-test", "tools": tools},
                    "models": {
                        "default": {
                            "model": "test/model",
                            "base_url": "http://127.0.0.1:1",
                        }
                    },
                    "pipeline": {
                        "layers": [
                            {
                                "name": "conversation",
                                "target": "messages",
                                "resolvers": [{"type": "input"}],
                            }
                        ]
                    },
                    "provenance_store_path": "",
                    "memory_store_dsn": "",
                }
            )
        )
        config = load_config(config_path)
        for tool in config.agent.tools:
            if tool.class_path.endswith("LoadSkillTool"):
                tool.config["registry"] = SkillRegistry()
        registry = Runtime(config).registry
        manifest = _build_manifest(registry.to_sr2_definitions(), [])

        for name in ("terminal", "file_read", "edit", "beads_query"):
            line = next(
                line
                for line in manifest.splitlines()
                if line.startswith(f"- {name}: ")
            )
            assert _PURPOSE_CLAUSES[name] in line


# ---------------------------------------------------------------------------
# AC6 — selector model resolution (SummarizationTransformer pattern)
# ---------------------------------------------------------------------------


class TestModelResolution:
    async def test_explicit_model_key_is_used(self):
        """AC6-r1: model: fast → the selector calls the 'fast' entry only."""
        fast, default = FakeSelectorLLM(selection_payload()), FakeSelectorLLM()
        gate = make_skill_gate(
            make_deps(
                {"fast": fast, "default": default},
                session_id="m1",
                skill_catalog=[("alpha", "Does alpha things")],
                skill_content=lambda name: {"alpha": "CONTENT"}.get(name),
            ),
            config={"model": "fast"},
        )
        await gate.resolve(turn_events())
        assert fast.calls == 1
        assert default.calls == 0

    async def test_no_model_key_falls_back_to_default(self):
        """AC6-r2: no model key → the selector calls the 'default' entry."""
        fast, default = FakeSelectorLLM(), FakeSelectorLLM(selection_payload())
        gate = make_skill_gate(
            make_deps(
                {"fast": fast, "default": default},
                session_id="m2",
                skill_catalog=[("alpha", "Does alpha things")],
                skill_content=lambda name: {"alpha": "CONTENT"}.get(name),
            ),
        )
        await gate.resolve(turn_events())
        assert default.calls == 1
        assert fast.calls == 0

    def test_missing_default_names_available_keys(self):
        with pytest.raises(ConfigError) as excinfo:
            make_skill_gate(make_deps({"fast": FakeSelectorLLM()}, session_id="m3"))
        assert "fast" in str(excinfo.value)
        assert "available" in str(excinfo.value)

    def test_missing_explicit_key_names_available_keys(self):
        with pytest.raises(ConfigError) as excinfo:
            make_skill_gate(
                make_deps({"default": FakeSelectorLLM()}, session_id="m4"),
                config={"model": "absent"},
            )
        assert "absent" in str(excinfo.value)
        assert "available" in str(excinfo.value)

    def test_no_llm_at_all_is_a_config_error(self):
        with pytest.raises(ConfigError):
            make_skill_gate(make_deps(None, session_id="m5"))


# ---------------------------------------------------------------------------
# AC4 — one selector call per turn, shared across both gates
# ---------------------------------------------------------------------------


T1 = {"name": "t1", "kind": "tool", "confidence": 0.95}


def _both_gates(session_id: str):
    llm = FakeSelectorLLM(selection_payload(T1))
    deps = make_deps(
        llm,
        session_id=session_id,
        tool_source=FakeToolSource(tool_def("t1"), tool_def("t2")),
        skill_catalog=[("alpha", "Does alpha things")],
        skill_content=lambda name: {"alpha": "ALPHA CONTENT"}.get(name),
    )
    return llm, make_tool_gate(deps), make_skill_gate(deps)


class TestSharedSelection:
    async def test_one_call_across_resolve_provide_and_repeat(self):
        """AC4-r1: resolve + provide + repeated firings → exactly 1 LLM call."""
        llm, tool_gate, skill_gate = _both_gates("shared-1")
        events = turn_events()

        first_defs = await tool_gate.provide(events)
        first_content = await skill_gate.resolve(events)
        repeat_defs = await tool_gate.provide(events)
        repeat_content = await skill_gate.resolve(events)

        assert llm.calls == 1
        assert [d.name for d in first_defs] == ["t1"]
        assert [d.name for d in repeat_defs] == ["t1"]
        assert [b.text for b in first_content.content] == [
            b.text for b in repeat_content.content
        ]

    async def test_usage_event_firing_does_not_re_select(self):
        llm, tool_gate, _ = _both_gates("shared-2")
        await tool_gate.provide(turn_events())
        mid_turn = Event(
            name="tool_use_emitted",
            phase=EventPhase.COMPLETED,
            source_layer="orchestrator",
            data=[],
        )
        await tool_gate.provide([mid_turn])
        assert llm.calls == 1

    async def test_new_user_input_re_runs_selection(self):
        """AC4-r2: a new user_input event re-runs the selection (2nd call)."""
        llm, tool_gate, _ = _both_gates("shared-3")
        await tool_gate.provide(turn_events("first prompt"))
        await tool_gate.provide(turn_events("second prompt"))
        assert llm.calls == 2

    async def test_new_user_input_event_with_identical_text_still_re_runs(self):
        """A fresh user_input Event is a new turn even with the same text."""
        llm, tool_gate, _ = _both_gates("shared-4")
        await tool_gate.provide(turn_events("same words"))
        await tool_gate.provide(turn_events("same words"))
        assert llm.calls == 2

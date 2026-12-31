"""``agent.permissions`` — allow/deny rules checked before every tool call.

Configs go through the real tier/``extends:`` resolution and calls through the
real ``Session._execute_tool`` seam, so a rule that is lost while merging or
skipped while executing fails here.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from pydantic import ValidationError
from spctr.cli import build_spctr_config_source, resolve_config
from spctr.config import AgentConfig, SpctrConfig
from spctr.core import RunContext, RunMode
from spctr.runtime import Runtime
from sr2.models import ToolUseBlock
from sr2.protocols.llm import StreamEvent

BASE = {
    "models": {"default": {"model": "test-model", "base_url": "http://test:8000"}},
    "pipeline": {
        "layers": [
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
    "provenance_store_path": "",
    "memory_store_dsn": "",
}
DENY_RM = {"deny": [{"tool": "terminal", "args": {"command": "rm *"}}]}


def _allow_command(*globs: str) -> dict:
    return {
        "default": "deny",
        "allow": [{"tool": "terminal", "args": {"command": g}} for g in globs],
    }


class Harness:
    """A Runtime whose tools record the calls that really reach them."""

    def __init__(self, config: SpctrConfig, llm: object | None = None) -> None:
        with patch("spctr.live_llm.LiteLLMCallable", return_value=llm or object()):
            self.runtime = Runtime(config)
        self.calls: list[tuple[str, dict]] = []
        self.register("terminal", aliases=["bash"])
        self.register("file_read")
        self.session = self.runtime.new_session("frame")

    def register(self, name: str, aliases: list[str] | None = None) -> None:
        def _fn(**arguments):
            self.calls.append((name, arguments))
            return "ran"

        self.runtime.registry.register(
            name, name, {"type": "object"}, _fn, aliases=aliases
        )

    async def call(self, name: str, **arguments):
        return await self.session._execute_tool(
            ToolUseBlock(id="t1", name=name, input=arguments)
        )

    async def allowed(self, name: str, **arguments) -> bool:
        """Whether the call ran; the result and the tool itself must agree."""
        self.calls.clear()
        result = await self.call(name, **arguments)
        assert bool(result.is_error) is not bool(self.calls)
        return bool(self.calls)


def _config(permissions: object = None) -> SpctrConfig:
    agent = {} if permissions is None else {"permissions": permissions}
    return SpctrConfig(agent=agent, **BASE)


def _harness(permissions: object = None) -> Harness:
    return Harness(_config(permissions))


# --- Rules -----------------------------------------------------------------


@pytest.mark.parametrize("permissions", [None, {}, []])
async def test_no_rules_runs_every_call(permissions):
    h = _harness(permissions)
    assert await h.allowed("terminal", command="git status; rm x")
    assert await h.allowed("file_read", path="/etc/passwd")


async def test_deny_matches_tool_name_glob():
    h = _harness({"deny": [{"tool": "file_*"}]})
    assert not await h.allowed("file_read", path="a")
    assert await h.allowed("terminal", command="ls")


async def test_deny_matches_argument_glob():
    h = _harness({"deny": [{"tool": "file_read", "args": {"path": "/etc/*"}}]})
    assert not await h.allowed("file_read", path="/etc/passwd")
    assert await h.allowed("file_read", path="/srv/a")


async def test_every_listed_argument_must_match():
    h = _harness({"deny": [{"tool": "x", "args": {"a": "1", "b": "2"}}]})
    h.register("x")
    assert not await h.allowed("x", a="1", b="2")
    assert await h.allowed("x", a="1", b="3")
    assert await h.allowed("x", a="1")


async def test_deny_beats_allow():
    h = _harness(
        {
            "default": "deny",
            "allow": [{"tool": "*"}],
            "deny": [{"tool": "terminal"}],
        }
    )
    assert not await h.allowed("terminal", command="ls")
    assert await h.allowed("file_read", path="a")


async def test_default_deny_with_exceptions():
    h = _harness({"default": "deny", "allow": [{"tool": "file_read"}]})
    assert await h.allowed("file_read", path="a")
    assert not await h.allowed("terminal", command="ls")
    assert not (await h.call("not_a_tool")).content.startswith("ERROR")


async def test_structured_arguments():
    """A deny needs one matching item, an allow needs all of them."""
    denied = _harness({"deny": [{"tool": "x", "args": {"paths": "/etc/*"}}]})
    denied.register("x")
    assert not await denied.allowed("x", paths=["/srv/a", "/etc/b"])
    assert not await denied.allowed("x", paths={"nested": ["/etc/b"]})

    allowed = _harness(
        {"default": "deny", "allow": [{"tool": "x", "args": {"paths": "/srv/*"}}]}
    )
    allowed.register("x")
    assert await allowed.allowed("x", paths=["/srv/a", "/srv/b"])
    assert not await allowed.allowed("x", paths=["/srv/a", "/etc/b"])
    assert not await allowed.allowed("x", paths=[])
    assert not await allowed.allowed("x")


async def test_scalar_arguments_match_as_json():
    h = _harness({"deny": [{"tool": "x", "args": {"force": "true"}}]})
    h.register("x")
    assert not await h.allowed("x", force=True)
    assert await h.allowed("x", force=False)


# --- Aliases ---------------------------------------------------------------


@pytest.mark.parametrize("rule_name", ["terminal", "bash"])
@pytest.mark.parametrize("call_name", ["terminal", "bash"])
async def test_rules_cover_aliases_both_ways(rule_name, call_name):
    denied = _harness({"deny": [{"tool": rule_name}]})
    assert not await denied.allowed(call_name, command="ls")

    allowed = _harness({"default": "deny", "allow": [{"tool": rule_name}]})
    assert await allowed.allowed(call_name, command="ls")


async def test_separately_declared_bash_is_its_own_tool():
    h = _harness({"deny": [{"tool": "terminal"}]})
    h.register("bash")
    assert await h.allowed("bash", command="ls")
    assert not await h.allowed("terminal", command="ls")


# --- Shell commands --------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "git status; rm x",
        "git status && rm x",
        "git status & rm x",
        "git status || rm x",
        "git status | sh",
        "git status\nrm x",
        "git status\rrm x",
        "git status $(rm x)",
        'git status "$(rm x)"',
        "git status `rm x`",
        "git status > /etc/passwd",
        "git status >> f",
        "git status < f",
        "git status <(rm x)",
    ],
)
async def test_compound_command_does_not_pass_a_prefix_allow(command):
    h = _harness(_allow_command("git status*"))
    assert await h.allowed("terminal", command="git status --short")
    assert not await h.allowed("terminal", command=command)
    assert not await h.allowed("bash", command=command)


async def test_compound_command_passes_verbatim_or_unconstrained_allow():
    verbatim = _harness(_allow_command("git log | head"))
    assert await verbatim.allowed("terminal", command="git log | head")
    assert not await verbatim.allowed("terminal", command="git log | head; rm x")

    unconstrained = _harness({"default": "deny", "allow": [{"tool": "terminal"}]})
    assert await unconstrained.allowed("terminal", command="git log | head")


@pytest.mark.parametrize(
    "command",
    ["rm x", "  rm x", "true; rm x", "true&&rm x", "echo $(rm x)", "a\nrm x", "(rm x)"],
)
async def test_deny_reaches_each_part_of_a_compound_command(command):
    h = _harness(DENY_RM)
    assert not await h.allowed("terminal", command=command)
    assert await h.allowed("terminal", command="git status; ls")


async def test_shell_args_names_the_fields_holding_commands():
    rule = {"tool": "x", "args": {"script": "git *", "note": "*"}}
    h = _harness({"default": "deny", "allow": [rule], "shell_args": ["script"]})
    h.register("x")
    assert await h.allowed("x", script="git log", note="a; b")
    assert not await h.allowed("x", script="git log; rm x", note="a")


# --- Denied result ---------------------------------------------------------


async def test_denied_message_is_configurable():
    h = _harness({**DENY_RM, "denied_message": "no {tool} for you"})
    result = await h.call("bash", command="rm x")
    assert result.is_error
    assert result.content == "no bash for you"


async def test_default_message_names_the_tool():
    result = await _harness(DENY_RM).call("terminal", command="rm x")
    assert "terminal" in result.content


async def test_denial_reaches_the_model_and_the_session_log(tmp_path, monkeypatch):
    monkeypatch.setenv("SR2_HOME", str(tmp_path))
    requests = []

    class LLM:
        model = "test-model"

        async def stream(self, request):
            requests.append(request)
            if len(requests) == 1:
                yield StreamEvent(
                    type="tool_use",
                    tool_use_id="t1",
                    tool_name="terminal",
                    tool_input={"command": "rm x"},
                )
            else:
                yield StreamEvent(type="text", text="ok")
            yield StreamEvent(type="end")

    h = Harness(_config({**DENY_RM, "denied_message": "BLOCKED {tool}"}), LLM())
    h.session.set_run_context(
        RunContext(interface="single_shot", mode=RunMode.HEADLESS, source=None)
    )
    await h.session.handle_user_message("go")
    h.session.close()

    assert h.calls == []
    results = [
        block
        for message in requests[1].messages
        for block in message.content
        if block.type == "tool_result"
    ]
    assert [(r.content, r.is_error) for r in results] == [("BLOCKED terminal", True)]

    (log,) = (tmp_path / "logs" / "sessions").glob("*.jsonl")
    events = [json.loads(line) for line in log.read_text().splitlines()]
    (complete,) = [e["data"] for e in events if e["event"] == "tool.complete"]
    assert complete["is_error"] is True
    assert "BLOCKED terminal" in json.dumps(complete)


# --- Invalid config --------------------------------------------------------


@pytest.mark.parametrize(
    "permissions",
    [
        None,
        "deny",
        [None],
        {"deny": None},
        {"default": "ask"},
        {"denny": [{"tool": "*"}]},
        {"deny": [{"tools": "*"}]},
        {"deny": [{"tool": ""}]},
        {"deny": [{"args": {"command": "*"}}]},
        {"deny": [{"tool": "*", "args": None}]},
        {"deny": [{"tool": "*", "args": {"command": ["a"]}}]},
        {"denied_message": "no {nope}"},
        {"denied_message": "no {"},
        # Without default: deny an allow list restricts nothing.
        {"allow": [{"tool": "file_read"}]},
    ],
)
def test_invalid_permissions_are_rejected(permissions):
    with pytest.raises(ValidationError, match="permissions"):
        AgentConfig(permissions=permissions)


# --- Config resolution -----------------------------------------------------


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """Write config files under a home/project pair and resolve them."""
    home, project = tmp_path / "home", tmp_path / "project"
    (home / "agents").mkdir(parents=True)
    project.mkdir()
    monkeypatch.setenv("SR2_HOME", str(home))

    class Tree:
        cwd = project
        agent_file = home / "agents" / "a.yaml"

        def write(self, name: str, data: object) -> Path:
            path = tmp_path / name
            path.write_text(yaml.safe_dump(data))
            return path

        def agent(self, permissions: object = None, **extra) -> None:
            agent = {} if permissions is None else {"permissions": permissions}
            self.write("home/agents/a.yaml", {**BASE, "agent": agent, **extra})

        def resolve(self) -> SpctrConfig:
            return resolve_config(self.agent_file, cwd=project)

    return Tree()


ALLOW_ALL = {"default": "allow", "deny": [], "allow": []}
LOWER_TIERS = ["home/config.yaml", "home/spctr.yaml", "project/.spctr.yaml"]


@pytest.mark.parametrize("tier", LOWER_TIERS)
async def test_specific_config_cannot_drop_a_general_deny(tree, tier):
    tree.write(tier, {"agent": {"permissions": DENY_RM}})
    tree.agent(ALLOW_ALL)
    assert not await Harness(tree.resolve()).allowed("terminal", command="rm x")


async def test_specific_config_adds_denies(tree):
    tree.write("home/config.yaml", {"agent": {"permissions": DENY_RM}})
    tree.agent({"deny": [{"tool": "file_read"}]})
    h = Harness(tree.resolve())
    assert not await h.allowed("terminal", command="rm x")
    assert not await h.allowed("file_read", path="a")
    assert await h.allowed("terminal", command="ls")


async def test_specific_config_cannot_open_a_general_default_deny(tree):
    tree.write("home/config.yaml", {"agent": {"permissions": _allow_command("git *")}})
    tree.agent({"default": "deny", "allow": [{"tool": "*"}]})
    h = Harness(tree.resolve())
    assert await h.allowed("terminal", command="git log")
    assert not await h.allowed("terminal", command="ls")
    assert not await h.allowed("file_read", path="a")


async def test_deny_survives_an_extends_chain(tree):
    tree.write("home/agents/root.yaml", {"agent": {"permissions": DENY_RM}})
    tree.write(
        "home/agents/mid.yaml",
        {"extends": "root.yaml", "agent": {"permissions": ALLOW_ALL}},
    )
    tree.agent(ALLOW_ALL, extends="mid.yaml")
    assert not await Harness(tree.resolve()).allowed("terminal", command="rm x")


async def test_host_local_tier_cannot_drop_a_deny(tree):
    tree.agent(DENY_RM)
    tree.write("home/agents/a.local.yaml", {"agent": {"permissions": ALLOW_ALL}})
    assert not await Harness(tree.resolve()).allowed("terminal", command="rm x")


async def test_each_config_keeps_its_own_message(tree):
    tree.write(
        "home/config.yaml",
        {"agent": {"permissions": {**DENY_RM, "denied_message": "general"}}},
    )
    tree.agent({"deny": [{"tool": "file_read"}], "denied_message": "specific"})
    h = Harness(tree.resolve())
    assert (await h.call("terminal", command="rm x")).content == "general"
    assert (await h.call("file_read", path="a")).content == "specific"


@pytest.mark.parametrize("value", [None, [], "x"])
def test_nulling_permissions_is_an_error(tree, value):
    tree.write("home/config.yaml", {"agent": {"permissions": DENY_RM}})
    tree.write("project/.spctr.yaml", {"agent": {"permissions": value}})
    tree.agent()
    if value == []:
        assert len(tree.resolve().agent.permissions) == 1
    else:
        with pytest.raises(ValidationError, match="permissions"):
            tree.resolve()


def test_nulling_agent_between_tiers_is_an_error(tree):
    """An empty ``agent:`` key would otherwise wipe the denies below it."""
    tree.write("home/config.yaml", {"agent": {"permissions": DENY_RM}})
    tree.write("project/.spctr.yaml", {"agent": None})
    tree.agent()
    with pytest.raises(ValueError, match="agent.permissions"):
        tree.resolve()


# --- Live reload -----------------------------------------------------------


async def test_reload_reaches_an_open_session(tree):
    tree.agent()
    config = tree.resolve()
    source = build_spctr_config_source(tree.agent_file, tree.cwd, config)
    h = Harness(config)
    assert await h.allowed("terminal", command="rm x")

    tree.agent(DENY_RM)
    assert h.runtime.apply_config(source.reload()) == ["agent.permissions"]
    assert not await h.allowed("terminal", command="rm x")

    tree.agent({"deny": "everything"})
    h.runtime.apply_config(source.reload())
    assert not await h.allowed("terminal", command="rm x")

    tree.agent()
    h.runtime.apply_config(source.reload())
    assert await h.allowed("terminal", command="rm x")


async def test_new_deny_applies_even_if_a_later_reload_step_fails(tree):
    tree.agent()
    h = Harness(tree.resolve())
    tree.agent(DENY_RM)
    changed = tree.resolve()
    changed.pipeline.token_budget += 1
    with (
        patch.object(h.runtime, "_wire_plan_resolver", side_effect=RuntimeError),
        pytest.raises(RuntimeError),
    ):
        h.runtime.apply_config(changed)
    assert not await h.allowed("terminal", command="rm x")


# --- Handoff ---------------------------------------------------------------


async def test_handoff_target_uses_its_own_permissions(tree, tmp_path):
    """The caller's rules gate the handoff call, not what the target runs."""
    from spctr.tools.builtins import handoff

    tree.agent(DENY_RM)
    target_root = tmp_path / "roles"
    (target_root / "agents").mkdir(parents=True)
    (target_root / "agents" / "b.yaml").write_text(
        yaml.safe_dump({**BASE, "agent": {"name": "b"}})
    )
    h = Harness(tree.resolve())
    tool = handoff.HandoffTool(agents_root=str(target_root))
    h.runtime.registry.register("handoff", "", tool.input_schema, tool.__call__)

    seen = []

    def _capture(config, session_id):
        seen.append(config)
        raise RuntimeError("stop before running the target")

    with patch.object(handoff, "Agent", _capture):
        await h.call("handoff", agent="b", prompt="p")
    assert seen[0].agent.permissions == []

    denied = _harness({"deny": [{"tool": "handoff", "args": {"agent": "b"}}]})
    denied.register("handoff")
    assert not await denied.allowed("handoff", agent="b", prompt="p")

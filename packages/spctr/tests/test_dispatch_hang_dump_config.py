"""spc-1175: the hang-dump interval is a YAML field, not a module constant.

spc-1140 shipped the repeating hang-dump watchdog with the 600 s interval
as a module constant; spc-1175 lifts it into ``SpctrConfig`` as
``dispatch.hang_dump_interval_s`` (default 600.0, gt 0) per the spc-959
YAML-parameter mandate, keeping ``SPCTR_DISPATCH_HANG_DUMP_INTERVAL`` as
the env seam: env wins when set to a positive number, non-numeric or
non-positive env falls back to the CONFIG value.

Case-table rows:
  AC1-r1  config with no explicit hang_dump_interval_s -> arm path uses 600.0
  AC2-r1  SPCTR_DISPATCH_HANG_DUMP_INTERVAL=42        -> dump interval is 42
  AC3-r1  CONFIG-REFERENCE.md carries the field with default 600 and units
  AC4     the 600 s module constant is gone from dispatch.py

The arm-path pins drive the REAL ``run_dispatch`` (real arg parsing, real
precedence code, real config-load call site); only the turn body, logging
and the faulthandler arming itself are stubbed, and the interval the stub
records is asserted against values stated independently here (600.0, 42.0,
90.0) — never derived from the code under test.
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from spctr import dispatch
from spctr.config import SpctrConfig

REPO_ROOT = Path(__file__).resolve().parent.parent

HANG_DUMP_INTERVAL_ENV = "SPCTR_DISPATCH_HANG_DUMP_INTERVAL"


def _minimal_config_dict() -> dict:
    """Smallest dict that validates into SpctrConfig (no interface, no
    model call — this is a config-shape test)."""
    return {
        "agent": {"name": "hang-dump-config"},
        "models": {"default": {"model": "fake-model"}},
        "pipeline": {
            "token_budget": 8192,
            "max_tool_iterations": 2,
            "layers": [
                {
                    "name": "system",
                    "target": "system",
                    "resolvers": [{"type": "static", "config": {"text": "x"}}],
                }
            ],
        },
    }


# ---------------------------------------------------------------------------
# AC1 — the field, its default, and gt-0 validation
# ---------------------------------------------------------------------------


def test_dispatch_field_default_is_600(monkeypatch):
    """AC1-r1 (field half): a config with no explicit hang_dump_interval_s
    resolves to 600.0 (the spc-1140 behavior, now a YAML field)."""
    monkeypatch.delenv(HANG_DUMP_INTERVAL_ENV, raising=False)
    config = SpctrConfig(**_minimal_config_dict())
    assert config.dispatch.hang_dump_interval_s == 600.0


def test_dispatch_field_accepts_yaml_value():
    """AC1: a deployment can vary the interval from YAML."""
    config = SpctrConfig(
        **_minimal_config_dict(),
        dispatch={"hang_dump_interval_s": 90.0},
    )
    assert config.dispatch.hang_dump_interval_s == 90.0


@pytest.mark.parametrize("bad", [0, -1.0, "0"])
def test_dispatch_field_gt_zero(bad):
    """AC1: the field validates gt 0, mirroring the sibling timeout fields."""
    with pytest.raises(ValidationError):
        SpctrConfig(
            **_minimal_config_dict(),
            dispatch={"hang_dump_interval_s": bad},
        )


# ---------------------------------------------------------------------------
# The env seam on top of the config value (charter precedence)
# ---------------------------------------------------------------------------


def test_hang_dump_interval_config_default_flips_with_env(monkeypatch):
    """AC2-r1 (unit half): no env -> the config value; env set to a
    positive number -> the env value; a different config value flows."""
    monkeypatch.delenv(HANG_DUMP_INTERVAL_ENV, raising=False)
    assert dispatch._hang_dump_interval(600.0) == 600.0
    monkeypatch.setenv(HANG_DUMP_INTERVAL_ENV, "42")
    assert dispatch._hang_dump_interval(600.0) == 42.0
    monkeypatch.delenv(HANG_DUMP_INTERVAL_ENV, raising=False)
    assert dispatch._hang_dump_interval(12.5) == 12.5


def test_hang_dump_interval_bad_env_falls_back_to_config(monkeypatch):
    """Non-numeric or non-positive env falls back to the CONFIG value
    (not a module constant — AC4) rather than crash the dispatch."""
    for bad in ("not-a-number", "0", "-3"):
        monkeypatch.setenv(HANG_DUMP_INTERVAL_ENV, bad)
        assert dispatch._hang_dump_interval(33.0) == 33.0
        assert dispatch._hang_dump_interval(600.0) == 600.0


# ---------------------------------------------------------------------------
# AC1-r1 / AC2-r1 — the REAL arm path inside run_dispatch
# ---------------------------------------------------------------------------


def _stub_run_dispatch(monkeypatch, tmp_path, config, calls):
    """Patch run_dispatch's collaborators: the config load hands back
    ``config``, arm_hang_dump records the interval it receives, and the
    turn resolves at once. The precedence code and arg parsing stay real."""
    monkeypatch.setattr(
        dispatch,
        "_hang_dump_file",
        lambda: tmp_path / "spctr-dispatch.hang-dumps",
    )
    monkeypatch.setattr(dispatch, "_configure_logging", lambda *a, **k: None)
    monkeypatch.setattr(
        dispatch,
        "resolve_agent_config_path",
        lambda *a, **k: Path("fake-agent.yaml"),
    )
    monkeypatch.setattr(dispatch, "resolve_config", lambda *a, **k: config)
    monkeypatch.setattr(
        dispatch,
        "arm_hang_dump",
        lambda interval_s: calls.append(interval_s) or True,
    )
    monkeypatch.setattr(dispatch, "cancel_hang_dump", lambda: None)

    async def _fake_turn(*args, **kwargs):
        return dispatch.DispatchEnvelope(
            agent="fake",
            session_id="s",
            status="done",
            exit_code=0,
            duration_s=0.0,
            message="ok",
        )

    monkeypatch.setattr(dispatch, "_dispatch_async", _fake_turn)


def test_run_dispatch_arms_from_config_default(monkeypatch, tmp_path):
    """AC1-r1: with no env override, run_dispatch arms the watchdog with
    the config's (default) 600.0, exactly once."""
    calls: list[float] = []
    _stub_run_dispatch(
        monkeypatch, tmp_path, SpctrConfig(**_minimal_config_dict()), calls
    )
    monkeypatch.delenv(HANG_DUMP_INTERVAL_ENV, raising=False)

    exit_code = dispatch.run_dispatch(["--agent", "fake", "--prompt", "hi"])
    assert exit_code == 0
    assert calls == [600.0]


def test_run_dispatch_arms_from_config_value(monkeypatch, tmp_path):
    """AC1 (arm path, discriminating): a YAML value other than 600 must
    reach the arm call — a leftover hardcoded default could not pass."""
    calls: list[float] = []
    config = SpctrConfig(
        **_minimal_config_dict(),
        dispatch={"hang_dump_interval_s": 90.0},
    )
    _stub_run_dispatch(monkeypatch, tmp_path, config, calls)
    monkeypatch.delenv(HANG_DUMP_INTERVAL_ENV, raising=False)

    exit_code = dispatch.run_dispatch(["--agent", "fake", "--prompt", "hi"])
    assert exit_code == 0
    assert calls == [90.0]


def test_run_dispatch_arms_env_override(monkeypatch, tmp_path):
    """AC2-r1 (arm path): env 42 overrides the config default at the real
    call site in run_dispatch."""
    calls: list[float] = []
    _stub_run_dispatch(
        monkeypatch, tmp_path, SpctrConfig(**_minimal_config_dict()), calls
    )
    monkeypatch.setenv(HANG_DUMP_INTERVAL_ENV, "42")

    exit_code = dispatch.run_dispatch(["--agent", "fake", "--prompt", "hi"])
    assert exit_code == 0
    assert calls == [42.0]


def test_run_dispatch_env_falls_back_to_config(monkeypatch, tmp_path):
    """Charter precedence at the real call site: an invalid env value
    falls back to the loaded config value (90.0), not to any constant."""
    calls: list[float] = []
    config = SpctrConfig(
        **_minimal_config_dict(),
        dispatch={"hang_dump_interval_s": 90.0},
    )
    _stub_run_dispatch(monkeypatch, tmp_path, config, calls)
    monkeypatch.setenv(HANG_DUMP_INTERVAL_ENV, "not-a-number")

    exit_code = dispatch.run_dispatch(["--agent", "fake", "--prompt", "hi"])
    assert exit_code == 0
    assert calls == [90.0]


# ---------------------------------------------------------------------------
# AC3 / charter docs surfaces
# ---------------------------------------------------------------------------


def test_config_reference_documents_field_with_default_and_units():
    """AC3-r1: CONFIG-REFERENCE.md documents hang_dump_interval_s with its
    default (600) and its units (seconds), in a heading and body text."""
    reference = (
        REPO_ROOT / "docs" / "CONFIG-REFERENCE.md"
    ).read_text(encoding="utf-8")
    heading = re.search(
        r"^### `dispatch\.hang_dump_interval_s` \(float, default: `600(\.0)?`\)",
        reference,
        re.MULTILINE,
    )
    assert heading, (
        "no ### `dispatch.hang_dump_interval_s` heading with default 600"
    )
    body = reference[heading.end(): heading.end() + 600]
    assert "second" in body, "field entry does not state its units"


def test_config_example_yaml_documents_field():
    """Charter decision (spc-959 docs surface): config.example.yaml carries
    the commented field with default 600 and seconds units."""
    example = (REPO_ROOT / "config.example.yaml").read_text(
        encoding="utf-8"
    )
    lines = example.splitlines()
    entry = [
        line
        for line in lines
        if line.lstrip().startswith("#")
        and "hang_dump_interval_s" in line
    ]
    assert entry, "config.example.yaml has no hang_dump_interval_s entry"
    assert any("600" in line for line in entry), (
        "example entry does not show the 600 default"
    )
    assert any("second" in line.lower() for line in entry), (
        "example entry does not state the units"
    )
    # The dispatch section itself is named (commented) beside the entry.
    assert any(
        line.strip() in ("# dispatch:", "dispatch:") for line in lines
    ), "config.example.yaml does not name the dispatch section"


# ---------------------------------------------------------------------------
# AC4 — the module constant is gone
# ---------------------------------------------------------------------------


def test_hang_dump_interval_constant_gone():
    """AC4: no `_HANG_DUMP_INTERVAL_S` module constant remains in
    dispatch.py, and the arm-path helpers carry no bare interval literal
    (the only 600.0 left in the file is the --timeout CLI default, an
    explicitly out-of-scope knob)."""
    assert not hasattr(dispatch, "_HANG_DUMP_INTERVAL_S")
    source = Path(dispatch.__file__).read_text(encoding="utf-8")
    assert "_HANG_DUMP_INTERVAL_S" not in source
    helpers = (
        inspect.getsource(dispatch._hang_dump_interval)
        + inspect.getsource(dispatch.arm_hang_dump)
    )
    assert "600" not in helpers, "a bare default survived in the arm path"
    # The env seam constant survives.
    assert dispatch._HANG_DUMP_INTERVAL_ENV == (
        "SPCTR_DISPATCH_HANG_DUMP_INTERVAL"
    )
    # arm_hang_dump now takes the interval from its caller.
    params = inspect.signature(dispatch.arm_hang_dump).parameters
    assert list(params) == ["interval_s"]

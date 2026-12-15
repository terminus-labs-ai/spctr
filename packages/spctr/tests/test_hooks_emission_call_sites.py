"""Structural pin for the hook emission call sites (spc-1189).

Spec: ``topics/agents/spctr/specs/autohooks.md`` (FR 4–6); this file is a
regression guard for AC 4/5/6, whose verbatim trace stays in
``test_hooks_emission.py`` (untouched by design — that file's rows are
spc-1181's acceptance record).

Why this exists: every behavioural test in ``test_hooks_emission.py``
patches ``run_hooks`` at the module-bound seam (``spctr.runtime.run_hooks``,
``spctr.session.run_hooks``), so deleting an emission call site from
``runtime.py`` or ``session.py`` cannot fail them. This file is the
structural counterpart: an AST scan asserting each event's ``run_hooks(...)``
call still lives inside its emission function and stays guarded by that
event's ``config.hooks.get("<Event>")`` lookup (spc-1181/spc-1187 in-repo
scan idiom, FR 5 package-root resolution).

Case-table rows: AC7-r1/r2/r3, AC8-r1/r2/r3, AC9-r1/r2, AC10-r1 — all in
this file; AC11-r1 is the orchestrator's full-suite baseline/head leg.
Production code is never modified: the falsification rows mutate scratch
copies under ``tmp_path`` via AST surgery, re-run through the same scan
function, and assert the failure names the offending module and event.
The unmodified scratch copy must pass the same function first, so the
harness cannot pass vacuously.
"""
from __future__ import annotations

import ast
import copy
import inspect
import pathlib

import spctr
from spctr.config import SpctrConfig

SRC_ROOT = pathlib.Path(spctr.__file__).parent

PINNED_MODULES = ("runtime.py", "session.py")

# (module file name, enclosing function, event) — exactly the increment-1
# emission points of FR 5. An added fourth event is a table edit here plus
# the emission point itself; a deleted one fails its row.
EMISSION_SITES: tuple[tuple[str, str, str], ...] = (
    ("runtime.py", "new_session", "SessionStart"),
    ("session.py", "stream_message", "UserPromptSubmit"),
    ("session.py", "stream_message", "Stop"),
)

# Exact per-function call counts: a site moved out of its function or
# duplicated fails here even before the per-row checks below.
EXPECTED_COUNTS: dict[tuple[str, str], int] = {
    ("runtime.py", "new_session"): 1,
    ("session.py", "stream_message"): 2,
}

# Non-goal of the increment: reserved, accepted in config, never emitted.
RESERVED_EVENT = "AskUserQuestion"


# ---------------------------------------------------------------------------
# Scan primitives
# ---------------------------------------------------------------------------


def _collect_calls(tree: ast.AST) -> list[tuple[str | None, ast.Call]]:
    """Every ``run_hooks(...)`` call with its nearest enclosing function.

    Matching on ``ast.Call`` with ``func=ast.Name(id="run_hooks")`` is what
    keeps ``from spctr.hooks import run_hooks`` imports and ``# run_hooks``
    comments from counting as emission sites (AC8-r3): neither parses as a
    call node.
    """
    found: list[tuple[str | None, ast.Call]] = []

    def visit(node: ast.AST, fn: str | None) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            fn = node.name
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_hooks"
        ):
            found.append((fn, node))
        for child in ast.iter_child_nodes(node):
            visit(child, fn)

    visit(tree, None)
    return found


def _event_of(call: ast.Call) -> str | None:
    """Literal event string: second positional arg of run_hooks (hooks.py)."""
    if len(call.args) >= 2:
        arg = call.args[1]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value
    return None


def _parent_map(tree: ast.AST) -> dict[int, ast.AST]:
    return {id(child): parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}


def _is_hooks_get(node: ast.AST, event: str) -> bool:
    """True for ``....config.hooks.get("<event>")``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and ast.unparse(node.func.value).endswith("config.hooks")
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == event
    )


def _guard_matches(test: ast.expr, func: ast.FunctionDef | ast.AsyncFunctionDef, event: str) -> bool:
    """True if an ``if`` test is the event's lookup, directly or via a name
    bound in the emission function (e.g. ``prompt_hooks = self.config.
    hooks.get("UserPromptSubmit")``)."""
    if _is_hooks_get(test, event):
        return True
    if not isinstance(test, ast.Name):
        return False
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == test.id
            for target in node.targets
        ) and _is_hooks_get(node.value, event):
            return True
    return False


def _is_guarded(
    call: ast.Call,
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    parents: dict[int, ast.AST],
    event: str,
) -> bool:
    """Walking from the call up to its enclosing function passes through an
    ``if`` guarding on the event's ``config.hooks.get(...)`` lookup."""
    current = parents.get(id(call))
    while current is not None and current is not func:
        if isinstance(current, ast.If) and _guard_matches(current.test, func, event):
            return True
        current = parents.get(id(current))
    return False


def _functions(tree: ast.AST) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name not in funcs:
            funcs[node.name] = node
    return funcs


# ---------------------------------------------------------------------------
# The pin
# ---------------------------------------------------------------------------


def _scan_file(filename: str, source: str) -> list[str]:
    """Violations for one emission module; empty means the sites are pinned."""
    if filename not in PINNED_MODULES:
        return []
    tree = ast.parse(source)
    parents = _parent_map(tree)
    funcs = _functions(tree)
    calls = _collect_calls(tree)
    violations: list[str] = []
    for mod, fname, event in EMISSION_SITES:
        if mod != filename:
            continue
        in_func = [c for fn, c in calls if fn == fname]
        matching = [c for c in in_func if _event_of(c) == event]
        if len(matching) != 1:
            violations.append(
                f"{filename}: expected exactly one run_hooks call for event "
                f"{event!r} inside {fname}(), found {len(matching)}"
            )
            continue
        func = funcs[fname]
        if not _is_guarded(matching[0], func, parents, event):
            violations.append(
                f"{filename}: run_hooks({event!r}) inside {fname}() is not "
                f"guarded by a config.hooks.get({event!r}) check"
            )
    for (mod, fname), count in EXPECTED_COUNTS.items():
        if mod != filename:
            continue
        seen = sum(1 for fn, _ in calls if fn == fname)
        if seen != count:
            violations.append(
                f"{filename}: expected exactly {count} run_hooks call(s) "
                f"inside {fname}(), found {seen}"
            )
    return violations


def _reserved_violations(root: pathlib.Path) -> list[str]:
    """AC9's reserved leg: no emission call for the reserved event anywhere."""
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn, call in _collect_calls(tree):
            if _event_of(call) == RESERVED_EVENT:
                violations.append(
                    f"{path.name}: {fn}() emits the reserved event "
                    f"{RESERVED_EVENT!r}; it stays reserved this increment"
                )
    return violations


def _scan_src(root: pathlib.Path) -> list[str]:
    violations: list[str] = []
    for name in PINNED_MODULES:
        violations += _scan_file(name, (root / name).read_text(encoding="utf-8"))
    violations += _reserved_violations(root)
    return violations


# ---------------------------------------------------------------------------
# Scratch-copy falsification harness (AC7/AC8/AC9 mutations)
# ---------------------------------------------------------------------------


def _scratch_src(tmp_path: pathlib.Path) -> pathlib.Path:
    """Copy both emission modules into a scratch dir (kept coherent)."""
    src = tmp_path / "src"
    src.mkdir()
    for name in PINNED_MODULES:
        (src / name).write_text((SRC_ROOT / name).read_text(encoding="utf-8"), encoding="utf-8")
    return src


def _mutate(source: str, kind: str, event: str) -> str:
    """One named structural mutation of an emission module's source."""
    tree = ast.parse(source)
    parents = _parent_map(tree)
    call = next(
        c
        for _, c in _collect_calls(tree)
        if _event_of(c) == event
    )
    if kind == "drop_block":
        # Remove the nearest enclosing `if` statement (the guarded block)
        # from its parent's statement lists — the whole emission block.
        node: ast.AST = call
        while not isinstance(node, ast.If) and (node := parents.get(id(node))) is not None:
            continue
        assert isinstance(node, ast.If), f"no guard block around {event}"
        holder = parents[id(node)]
        attr_lists = [
            stmts
            for field in ("body", "orelse", "finalbody", "handlers")
            if isinstance(stmts := getattr(holder, field, None), list)
        ]
        for stmts in attr_lists:
            if any(item is node for item in stmts):
                stmts[:] = [item for item in stmts if item is not node]
    elif kind == "drop_guard":
        # Keep the emission, unwrap its guard: replace the `if` with its body.
        node = call
        while not isinstance(node, ast.If) and (node := parents.get(id(node))) is not None:
            continue
        assert isinstance(node, ast.If), f"no guard block around {event}"
        holder = parents[id(node)]
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(holder, field, None)
            if isinstance(stmts, list) and any(item is node for item in stmts):
                spliced: list = []
                for item in stmts:
                    if item is node:
                        spliced.extend(node.body)
                    else:
                        spliced.append(item)
                stmts[:] = spliced
    elif kind == "swap_event":
        call.args[1] = ast.Constant(value="__MutatedEvent__")
    else:  # pragma: no cover - guards the harness itself
        raise ValueError(f"unknown mutation {kind!r}")
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _strip_to_imports(source: str) -> str:
    """Leave only the module's import statements (AC8-r3 negative shape)."""
    tree = ast.parse(source)
    tree.body = [
        stmt for stmt in tree.body if isinstance(stmt, ast.Import | ast.ImportFrom)
    ]
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _apply(src: pathlib.Path, module: str, kind: str, event: str) -> None:
    path = src / module
    text = path.read_text(encoding="utf-8")
    path.write_text(_mutate(text, kind, event), encoding="utf-8")


def _named(violations: list[str], module: str, event: str) -> int:
    return sum(1 for v in violations if module in v and event in v)


# ---------------------------------------------------------------------------
# AC7 — deletion of a call site fails the pin, naming module and event
# ---------------------------------------------------------------------------


def test_ac7_r1_pin_passes_against_base_source():
    """AC7-r1: the pin passes, violation-free, against the untouched base."""
    assert _scan_src(SRC_ROOT) == []


def test_ac7_r2_deleted_sessionstart_block_fails_naming_module_and_event(tmp_path):
    """AC7-r2: dropping runtime.py's SessionStart emission block fails the
    pin and the failure names runtime.py and SessionStart."""
    src = _scratch_src(tmp_path)
    assert _scan_src(src) == []  # unmodified copy passes: no vacuous harness
    _apply(src, "runtime.py", "drop_block", "SessionStart")
    violations = _scan_src(src)
    assert violations
    assert _named(violations, "runtime.py", "SessionStart") == 1, violations


def test_ac7_r3_both_session_blocks_deleted_fails_once_per_site(tmp_path):
    """AC7-r3: deleting both session.py emission blocks fails once per
    missing site — UserPromptSubmit and Stop each named exactly once."""
    src = _scratch_src(tmp_path)
    assert _scan_src(src) == []
    _apply(src, "session.py", "drop_block", "UserPromptSubmit")
    _apply(src, "session.py", "drop_block", "Stop")
    violations = _scan_src(src)
    assert _named(violations, "session.py", "UserPromptSubmit") == 1, violations
    assert _named(violations, "session.py", "Stop") == 1, violations


# ---------------------------------------------------------------------------
# AC8 — event-specific and call-specific
# ---------------------------------------------------------------------------


def test_ac8_r1_swapped_event_string_fails_for_that_event(tmp_path):
    """AC8-r1: keeping the call but changing its run_hooks event string
    fails the pin for that event."""
    src = _scratch_src(tmp_path)
    assert _scan_src(src) == []
    _apply(src, "session.py", "swap_event", "UserPromptSubmit")
    violations = _scan_src(src)
    assert _named(violations, "session.py", "UserPromptSubmit") == 1, violations
    # The other sites keep passing on their own rows.
    assert _named(violations, "session.py", "Stop") == 0, violations
    assert _named(violations, "runtime.py", "SessionStart") == 0, violations


def test_ac8_r2_removed_hook_guard_fails_for_that_event(tmp_path):
    """AC8-r2: keeping the call but unwrapping its config.hooks.get guard
    fails the pin for that event."""
    src = _scratch_src(tmp_path)
    assert _scan_src(src) == []
    _apply(src, "session.py", "drop_guard", "Stop")
    violations = _scan_src(src)
    assert _named(violations, "session.py", "Stop") == 1, violations
    assert "guard" in violations[0]


def test_ac8_r3_imports_and_comments_only_is_not_a_call_site(tmp_path):
    """AC8-r3: a module left with only the run_hooks import (and its
    comments) has zero call sites: the pin fails, one violation per pinned
    event — the import line or comment can never satisfy a row."""
    src = _scratch_src(tmp_path)
    assert _scan_src(src) == []
    for module in PINNED_MODULES:
        path = src / module
        path.write_text(_strip_to_imports(path.read_text(encoding="utf-8")), encoding="utf-8")
    violations = _scan_src(src)
    for module, _, event in EMISSION_SITES:
        assert _named(violations, module, event) == 1, violations
    # Sanity: the stripped copies genuinely still carry the import, which
    # a text grep for "run_hooks" would wrongly accept.
    for module in PINNED_MODULES:
        assert "run_hooks" in (src / module).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# AC9 — exactly the three increment-1 sites; reserved stays reserved
# ---------------------------------------------------------------------------


def test_ac9_r1_exactly_the_three_increment_1_sites():
    """AC9-r1: exactly three run_hooks call sites exist across the pinned
    modules, matching the (module, function, event) table exactly."""
    triples: list[tuple[str, str, str | None]] = []
    for name in PINNED_MODULES:
        tree = ast.parse((SRC_ROOT / name).read_text(encoding="utf-8"))
        for fn, call in _collect_calls(tree):
            triples.append((name, str(fn), _event_of(call)))
    assert sorted(triples) == sorted(
        (module, func, event) for module, func, event in EMISSION_SITES
    )


def test_ac9_r2_reserved_event_never_gains_an_emission(tmp_path):
    """AC9-r2: nothing in src emits AskUserQuestion, and adding such a call
    site to a scratch copy makes the pin fail naming it."""
    assert _reserved_violations(SRC_ROOT) == []
    src = _scratch_src(tmp_path)
    assert _scan_src(src) == []
    path = src / "session.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body.append(
        ast.Expr(
            value=ast.Call(
                func=ast.Name(id="run_hooks"),
                args=[
                    ast.List(elts=[]),
                    ast.Constant(value=RESERVED_EVENT),
                    ast.Dict(keys=[], values=[]),
                    ast.Constant(value=None),
                ],
                keywords=[],
            )
        )
    )
    ast.fix_missing_locations(tree)
    path.write_text(ast.unparse(tree), encoding="utf-8")
    violations = _reserved_violations(src)
    assert any(RESERVED_EVENT in v and "session.py" in v for v in violations), violations


# ---------------------------------------------------------------------------
# AC10 — the pin asserts structure, it executes nothing
# ---------------------------------------------------------------------------


def test_ac10_r1_pin_executes_no_hook_commands(tmp_path):
    """AC10-r1: building a configured-hooks config and a default config runs
    no hook command and monkeypatches nothing; the emission modules keep
    their real run_hooks binding throughout the pin."""
    marker = tmp_path / "hook-ran.marker"

    def _config(hooks: dict | None = None) -> SpctrConfig:
        # Built the way test_hooks_emission.py:_config does.
        base: dict = {
            "agent": {"name": "call-site-pin"},
            "models": {"default": {"model": "test-model", "base_url": "http://test:1"}},
            "pipeline": {
                "layers": [
                    {
                        "name": "conversation",
                        "target": "messages",
                        "resolvers": [{"type": "session"}, {"type": "input"}],
                    }
                ]
            },
        }
        if hooks is not None:
            base["hooks"] = hooks
        return SpctrConfig(**base)

    configured = _config(
        {event: [{"command": f"touch {marker}"}] for _, _, event in EMISSION_SITES}
    )
    default = _config()
    assert configured.hooks and not default.hooks  # configs built, never emitted
    assert not marker.exists(), "the pin must never execute a hook command"
    # No monkeypatching: both emission modules still bind the real
    # coroutine function from spctr.hooks.
    import spctr.runtime as runtime_module
    import spctr.session as session_module
    from spctr.hooks import run_hooks as real_run_hooks

    for module in (runtime_module, session_module):
        assert module.run_hooks is real_run_hooks
    assert inspect.iscoroutinefunction(real_run_hooks)
    # And no hook process could have been left behind: none was ever
    # started, which the absent marker proves.

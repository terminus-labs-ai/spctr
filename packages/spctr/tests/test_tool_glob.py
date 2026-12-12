"""Tests for GlobTool."""
import os

import pytest

from spctr.tools.registry import ToolRegistry


def _write_file(path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


# ---------------------------------------------------------------------------
# Schema / class-attribute contract
# ---------------------------------------------------------------------------

def test_glob_class_attributes() -> None:
    from spctr.tools.builtins.glob import GlobTool

    assert isinstance(GlobTool.name, str) and GlobTool.name
    assert isinstance(GlobTool.description, str) and GlobTool.description
    assert isinstance(GlobTool.input_schema, dict)


def test_glob_name_is_glob() -> None:
    from spctr.tools.builtins.glob import GlobTool

    assert GlobTool.name == "glob"


def test_glob_input_schema_properties() -> None:
    from spctr.tools.builtins.glob import GlobTool

    props = GlobTool.input_schema.get("properties", {})
    assert "pattern" in props
    assert "path" in props


def test_glob_input_schema_required() -> None:
    from spctr.tools.builtins.glob import GlobTool

    required = GlobTool.input_schema.get("required", [])
    # pattern is the only required input; path is optional.
    assert "pattern" in required
    assert "path" not in required
    assert required == ["pattern"]


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------

def test_glob_registers_via_class_path() -> None:
    reg = ToolRegistry()
    reg.register_from_class_path("spctr.tools.builtins.glob.GlobTool")
    assert "glob" in reg


# ---------------------------------------------------------------------------
# Single-level "*" match (relative, sorted, filtered by extension)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_glob_single_level_star_match(tmp_path) -> None:
    from spctr.tools.builtins.glob import GlobTool

    (tmp_path / "a.py").write_text("", encoding="utf-8")
    (tmp_path / "b.py").write_text("", encoding="utf-8")
    (tmp_path / "c.txt").write_text("", encoding="utf-8")

    tool = GlobTool()
    result = await tool(pattern="*.py", path=str(tmp_path))

    assert isinstance(result, str)
    lines = result.splitlines()
    # Exact relative names, sorted ascending; c.txt absent.
    assert lines == ["a.py", "b.py"]


# ---------------------------------------------------------------------------
# "*" does NOT recurse
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_glob_single_star_does_not_recurse(tmp_path) -> None:
    from spctr.tools.builtins.glob import GlobTool

    (tmp_path / "top.py").write_text("", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.py").write_text("", encoding="utf-8")

    tool = GlobTool()
    result = await tool(pattern="*.py", path=str(tmp_path))

    assert isinstance(result, str)
    lines = result.splitlines()
    assert "top.py" in lines
    # Single star is non-recursive: the nested file must not appear.
    assert "nested.py" not in lines
    assert os.path.join("sub", "nested.py") not in lines


# ---------------------------------------------------------------------------
# "**" recurses across nested directories
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_glob_double_star_recurses(tmp_path) -> None:
    from spctr.tools.builtins.glob import GlobTool

    (tmp_path / "top.py").write_text("", encoding="utf-8")
    nested_dir = tmp_path / "sub" / "deep"
    nested_dir.mkdir(parents=True)
    (nested_dir / "nested.py").write_text("", encoding="utf-8")

    tool = GlobTool()
    result = await tool(pattern="**/*.py", path=str(tmp_path))

    assert isinstance(result, str)
    lines = result.splitlines()
    # Recursive "**/*.py" matches both the top-level and the nested .py file.
    assert "top.py" in lines
    assert os.path.join("sub", "deep", "nested.py") in lines


# ---------------------------------------------------------------------------
# Subdirectory literal pattern
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_glob_subdirectory_literal_pattern(tmp_path) -> None:
    from spctr.tools.builtins.glob import GlobTool

    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "x.md").write_text("", encoding="utf-8")

    tool = GlobTool()
    result = await tool(pattern="sub/*.md", path=str(tmp_path))

    assert isinstance(result, str)
    lines = result.splitlines()
    assert os.path.join("sub", "x.md") in lines


# ---------------------------------------------------------------------------
# Results are sorted ascending
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_glob_results_are_sorted(tmp_path) -> None:
    from spctr.tools.builtins.glob import GlobTool

    names = ["zebra.txt", "alpha.txt", "mango.txt"]
    for name in names:
        (tmp_path / name).write_text("", encoding="utf-8")

    tool = GlobTool()
    result = await tool(pattern="*.txt", path=str(tmp_path))

    assert isinstance(result, str)
    lines = result.splitlines()
    assert lines == sorted(names)


# ---------------------------------------------------------------------------
# Results are relative, not absolute
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_glob_results_are_relative_not_absolute(tmp_path) -> None:
    from spctr.tools.builtins.glob import GlobTool

    (tmp_path / "a.py").write_text("", encoding="utf-8")

    tool = GlobTool()
    result = await tool(pattern="*.py", path=str(tmp_path))

    assert isinstance(result, str)
    lines = result.splitlines()
    assert lines == ["a.py"]
    for line in lines:
        # Each returned path is relative to the root, not absolute.
        assert not line.startswith(str(tmp_path))
        assert not os.path.isabs(line)


# ---------------------------------------------------------------------------
# Empty result returns a non-error string, does not raise
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_glob_empty_result_returns_string_not_raise(tmp_path) -> None:
    from spctr.tools.builtins.glob import GlobTool

    tool = GlobTool()
    # Should not raise on zero matches.
    result = await tool(pattern="*.nonexistent", path=str(tmp_path))

    assert isinstance(result, str)
    # Non-error string signalling that nothing was found.
    assert "no file" in result.lower()

# ---------------------------------------------------------------------------
# Symlink safety in recursive "**" walks (bead spc-1163)
#
# Python's glob.glob(..., recursive=True) descends into symlinked directories,
# so a symlink cycle (a dir containing "up -> ..") made the walk loop until
# OS path-length limits: 41+ duplicate paths for one real file. The tool runs
# in an executor thread a turn timeout cannot cancel, so the walk itself must
# be safe: never follow symlinked directories, never visit a directory twice.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_glob_recursive_does_not_follow_symlink_cycle(tmp_path) -> None:
    """a/ with up -> .. plus a real file: each match appears exactly once."""
    from spctr.tools.builtins.glob import GlobTool

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "target.py").write_text("", encoding="utf-8")
    os.symlink("..", str(tmp_path / "a" / "up"))

    tool = GlobTool()
    result = await tool(pattern="**/target.py", path=str(tmp_path))

    assert result.splitlines() == ["a/target.py"]


@pytest.mark.asyncio
async def test_glob_recursive_does_not_follow_self_pointing_symlink(tmp_path) -> None:
    """a/ with a symlink to itself: terminates, real file once."""
    from spctr.tools.builtins.glob import GlobTool

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "target.py").write_text("", encoding="utf-8")
    os.symlink(".", str(tmp_path / "a" / "self"))

    tool = GlobTool()
    result = await tool(pattern="**/target.py", path=str(tmp_path))

    assert result.splitlines() == ["a/target.py"]


@pytest.mark.asyncio
async def test_glob_recursive_does_not_descend_symlink_outside_root(tmp_path) -> None:
    """A symlinked dir pointing outside the search root is not descended.

    Documented semantics: recursive '**' never follows symlinked directories.
    """
    from spctr.tools.builtins.glob import GlobTool

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "target.py").write_text("", encoding="utf-8")

    inside = tmp_path / "root"
    inside.mkdir()
    (inside / "real.py").write_text("", encoding="utf-8")
    os.symlink(str(outside), str(inside / "link"))

    tool = GlobTool()
    result = await tool(pattern="**/target.py", path=str(inside))
    assert "no file" in result.lower()

    result2 = await tool(pattern="**/*.py", path=str(inside))
    assert result2.splitlines() == ["real.py"]


@pytest.mark.asyncio
async def test_glob_recursive_counts_each_dir_once_with_mutual_symlinks(tmp_path) -> None:
    """a/ -> b and b/ -> a: real files under both, each exactly once."""
    from spctr.tools.builtins.glob import GlobTool

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "a.py").write_text("", encoding="utf-8")
    (tmp_path / "b" / "b.py").write_text("", encoding="utf-8")
    os.symlink("../b", str(tmp_path / "a" / "link_b"))
    os.symlink("../a", str(tmp_path / "b" / "link_a"))

    tool = GlobTool()
    result = await tool(pattern="**/*.py", path=str(tmp_path))

    assert result.splitlines() == ["a/a.py", "b/b.py"]


# ---------------------------------------------------------------------------
# Bounded result count (bead spc-1163, AC2)
#
# Mirrors GrepTool's max_matches constructor default: a cap on emitted
# matches with an early stop and a suppression notice, so a broad pattern
# cannot flood the turn.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_glob_stops_early_at_max_results(tmp_path) -> None:
    """At the cap, the walk stops early and the notice says how many more."""
    from spctr.tools.builtins.glob import GlobTool

    for i in range(250):
        _write_file(tmp_path / f"d{i:03d}" / f"f{i:03d}.txt")

    tool = GlobTool(max_results=100)
    result = await tool(pattern="**/*.txt", path=str(tmp_path))

    lines = result.splitlines()
    # Exactly the cap of matches, then the notice — nothing beyond.
    assert len(lines) == 101
    assert lines[0] == "d000/f000.txt"
    assert lines[99] == "d099/f099.txt"
    notice = lines[100].lower()
    assert "100" in notice
    assert "150" in notice
    assert "omitted" in notice


@pytest.mark.asyncio
async def test_glob_no_notice_under_max_results(tmp_path) -> None:
    """Under the cap every match appears and no notice is appended."""
    from spctr.tools.builtins.glob import GlobTool

    for i in range(5):
        _write_file(tmp_path / f"d{i}" / f"f{i}.txt")

    tool = GlobTool(max_results=1000)
    result = await tool(pattern="**/*.txt", path=str(tmp_path))

    lines = result.splitlines()
    assert len(lines) == 5
    assert all("omitted" not in line for line in lines)


@pytest.mark.asyncio
async def test_glob_default_max_results_is_positive_and_constructor_default(tmp_path) -> None:
    """The constructor default bounds output: 5000 matches, default tool."""
    from spctr.tools.builtins.glob import GlobTool

    for i in range(5000):
        _write_file(tmp_path / f"d{i:04d}" / f"f{i:04d}.txt")

    tool = GlobTool()
    result = await tool(pattern="**/*.txt", path=str(tmp_path))

    lines = result.splitlines()
    assert len(lines) < 5000
    notice = lines[-1].lower()
    assert "omitted" in notice


# ---------------------------------------------------------------------------
# Recursive "**" semantics pinned at head (bead spc-1169, option (a))
#
# The hand-rolled ** walk (spc-1163) diverges from stdlib glob in three
# documented ways; this bead pins the CURRENT head behaviour and requires
# GlobTool.description to state each divergence in prose.
#
# Fixture tree (AC1-r1 through AC5-r1 rows), built per-test under tmp_path:
#   a/f.py  a/b/g.py  a/b/c/h.py  d.txt  dot/.hidden/i.py
# ---------------------------------------------------------------------------

def _build_five_path_tree(base) -> None:
    for rel in ("a/f.py", "a/b/g.py", "a/b/c/h.py", "d.txt", "dot/.hidden/i.py"):
        _write_file(base / rel)


@pytest.mark.asyncio
async def test_bare_double_star_returns_directories_only_head_semantics(tmp_path) -> None:
    """AC1-r1: bare '**' pins the HEAD semantics — directories only.

    Option (a) was chosen: the hand-rolled walk emits every directory below
    the search root (including hidden ones) and no files; stdlib glob
    would also return files at the root (d.txt, a/f.py). The docstring
    names the chosen semantics; GlobTool.description must state this
    divergence (AC4-r1).
    """
    from spctr.tools.builtins.glob import GlobTool

    _build_five_path_tree(tmp_path)

    tool = GlobTool()
    result = await tool(pattern="**", path=str(tmp_path))

    assert result.splitlines() == ["a", "a/b", "a/b/c", "dot", "dot/.hidden"]


@pytest.mark.asyncio
async def test_bare_double_star_on_empty_dir_returns_no_files_found(tmp_path) -> None:
    """AC1-r2: bare '**' against an empty directory returns "No files found."."""
    from spctr.tools.builtins.glob import GlobTool

    tool = GlobTool()
    result = await tool(pattern="**", path=str(tmp_path))

    assert result == "No files found."


@pytest.mark.asyncio
async def test_trailing_slash_double_star_returns_no_files_found(tmp_path) -> None:
    """AC2-r1: '**/' (head) matches nothing — "No files found.".

    Stdlib glob returns the slash-terminated directory set; the head walk
    emits nothing for the directory-slash form.
    """
    from spctr.tools.builtins.glob import GlobTool

    _build_five_path_tree(tmp_path)

    tool = GlobTool()
    result = await tool(pattern="**/", path=str(tmp_path))

    assert result == "No files found."


@pytest.mark.asyncio
async def test_trailing_slash_double_star_star_returns_no_files_found(tmp_path) -> None:
    """AC2-r2: '**/*/' (head) matches nothing — "No files found."."""
    from spctr.tools.builtins.glob import GlobTool

    _build_five_path_tree(tmp_path)

    tool = GlobTool()
    result = await tool(pattern="**/*/", path=str(tmp_path))

    assert result == "No files found."


@pytest.mark.asyncio
async def test_double_star_star_includes_hidden_dirs_head_semantics(tmp_path) -> None:
    """AC3-r1: '**/*' matches hidden directories (head), unlike stdlib.

    Stdlib excludes dot-prefixed names from *; the head walk includes
    dot/.hidden and dot/.hidden/i.py in the result.
    """
    from spctr.tools.builtins.glob import GlobTool

    _build_five_path_tree(tmp_path)

    tool = GlobTool()
    result = await tool(pattern="**/*", path=str(tmp_path))

    assert result.splitlines() == [
        "a",
        "a/b",
        "a/b/c",
        "a/b/c/h.py",
        "a/b/g.py",
        "a/f.py",
        "d.txt",
        "dot",
        "dot/.hidden",
        "dot/.hidden/i.py",
    ]


@pytest.mark.asyncio
async def test_dot_double_star_py_matches_hidden_dir_head_semantics(tmp_path) -> None:
    """AC3-r2: 'dot/**/*.py' matches dot/.hidden/i.py (head); stdlib matches nothing."""
    from spctr.tools.builtins.glob import GlobTool

    _build_five_path_tree(tmp_path)

    tool = GlobTool()
    result = await tool(pattern="dot/**/*.py", path=str(tmp_path))

    assert result.splitlines() == ["dot/.hidden/i.py"]


def test_description_states_every_stdlib_glob_divergence() -> None:
    """AC4-r1: GlobTool.description states each remaining divergence in prose.

    Option (a) keeps the head behaviour, so the description must let a model
    read, in plain prose, all four divergences from stdlib glob on this
    Python:
      (i)   a trailing '**' yields directories only and excludes files at
            the search root;
      (ii)  the directory-slash forms '**/' and '**/*/' match nothing;
      (iii) '**' matches hidden (dot-prefixed) directories;
      (iv)  a mid-pattern '**' also matches at the root, so patterns like
            '**/<literal>' (e.g. '**/d.txt' or '**/c') return root-level /
            literal hits where stdlib recursive glob returns none.
    Each divergence is checked by key terms (case-insensitive) so C is free
    to phrase the prose. This test is expected RED until the description is
    amended; it is the bead's discriminator.
    """
    from spctr.tools.builtins.glob import GlobTool

    d = GlobTool.description.lower()

    # (i) trailing '**' yields directories only; files at the search root
    #     (d.txt, a/f.py) are excluded — stdlib would include them.
    assert "trailing" in d, "description must call out the trailing '**' form"
    assert "directories only" in d, (
        "description must state trailing '**' yields directories only"
    )
    assert "root" in d, "description must name the search root"
    assert "file" in d, (
        "description must state files at the search root are excluded"
    )

    # (ii) the directory-slash forms match nothing.
    assert "**/" in d, "description must name the '**/' form"
    assert "**/*/" in d, "description must name the '**/*/' form"
    no_words = ("no match", "no files", "nothing", "none")
    assert any(w in d for w in no_words), (
        "description must say the directory-slash forms match nothing"
    )

    # (iii) '**' matches hidden directories.
    assert "hidden" in d, "description must state '**' matches hidden dirs"

    # (iv) mid-pattern '**' matches at the root: '**/<literal>' returns
    #     root-level hits (e.g. d.txt, c) where stdlib does not.
    assert "literal" in d, (
        "description must state '**/<literal>' patterns behave unlike "
        "stdlib (mid-pattern '**' matches at the root)"
    )
    assert ("d.txt" in d or "root-level" in d), (
        "description must illustrate the '**/<literal>' root-level "
        "behaviour (e.g. '**/d.txt' -> d.txt)"
    )
    assert "stdlib" in d or "python's glob" in d or "python glob" in d, (
        "description must name the reference it diverges from (stdlib glob)"
    )


def test_max_results_literal_single_source() -> None:
    """AC1-r3: ``_DEFAULT_MAX_RESULTS`` is the only 1000 literal in glob.py.

    The ``__init__`` default must read the constant verbatim, and no
    ``max_results: int = <digit>`` signature may survive — so a future
    literal re-introduction fails this test.
    """
    import re

    from spctr.tools.builtins import glob as glob_mod

    source = open(glob_mod.__file__, encoding="utf-8").read()
    lines = [line.strip() for line in source.splitlines()]

    # The signature line ends with a comma (multi-line signature), so
    # compare after stripping it.
    assert any(
        line.rstrip(",").strip() == "max_results: int = _DEFAULT_MAX_RESULTS"
        for line in lines
    ), "__init__ default must derive from the _DEFAULT_MAX_RESULTS constant"
    assert not any(re.match(r"max_results: int = \d+", line) for line in lines), (
        "no max_results signature may keep an independent literal default"
    )


def test_description_states_the_configured_cap() -> None:
    """spctr-20 AC1: the cap sentence interpolates the configured limit.

    A deployment setting ``max_results: 100`` must not be shown a
    description claiming a 1000-match cap. The description is built per
    instance from the constructor value (the registry reads
    ``tool_instance.description``), so:
      - the default instance still states 1000;
      - an overridden instance states its own limit, not 1000.
    """
    from spctr.tools.builtins.glob import GlobTool

    default = GlobTool().description
    assert "capped at 1000 matches" in default, (
        "default instance must state the default 1000-match cap"
    )

    capped = GlobTool(max_results=100).description
    assert "capped at 100 matches" in capped, (
        "description must interpolate the configured max_results"
    )
    assert "1000" not in capped, (
        "description must not keep the default figure when overridden"
    )
    # The divergence prose spc-1169 requires survives template formatting.
    assert "stdlib" in capped and "trailing" in capped


@pytest.mark.asyncio
async def test_parity_patterns_pin_head_outputs(tmp_path) -> None:
    """AC5-r1: pin head outputs for the six parity-class patterns.

    NOTE: the contract's premise "output identical to base stdlib glob"
    is FALSE for two of the six: at base (plain glob.glob) '**/*.txt'
    returned [] and '**/c' returned []; under option (a) the head values
    (['d.txt'], ['a/b/c']) are pinned here instead, and both join AC4's
    list of divergences the description must state.
    """
    from spctr.tools.builtins.glob import GlobTool

    _build_five_path_tree(tmp_path)

    tool = GlobTool()
    expectations = {
        "**/f.py": ["a/f.py"],
        "**/*.txt": ["d.txt"],
        "a/**/g.py": ["a/b/g.py"],
        "**/b/*": ["a/b/c", "a/b/g.py"],
        "**/c": ["a/b/c"],
        "**/.hidden/*.py": ["dot/.hidden/i.py"],
    }
    for pattern, expected in expectations.items():
        result = await tool(pattern=pattern, path=str(tmp_path))
        assert result.splitlines() == expected, f"pattern {pattern!r}"

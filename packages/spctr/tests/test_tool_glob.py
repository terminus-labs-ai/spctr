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

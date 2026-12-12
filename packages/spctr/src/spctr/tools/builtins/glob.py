"""Glob tool — find files matching a shell-style pattern."""
from __future__ import annotations

import asyncio
import fnmatch
import glob as _glob
import os
import posixpath
import stat

from spctr.tools.workspace_floor import WorkspaceFloor


class GlobTool:
    """Find files matching a glob pattern, relative to a root directory.

    Returns matching paths relative to ``path``, sorted ascending and
    newline-joined. Supports recursive ``**`` matching.

    Recursive ``**`` never follows symlinked directories, so a symlink
    cycle cannot loop or multiply the walk. The walk also stops emitting
    after ``max_results`` matches (the same constructor-default shape as
    GrepTool's ``max_matches``) and appends a notice stating the limit and
    how many more matches existed.
    """

    name = "glob"
    # Template for the model-facing description. __init__ formats it with
    # the configured ``max_results`` and stores the result on the instance,
    # so the cap statement stays true when a deployment overrides the
    # limit via tool config. The registry reads ``description`` off the
    # instance (``tool_instance.description`` in
    # registry.register_from_class_path). The class attribute below formats
    # the default constant so class-level readers see the default cap.
    # ``_DEFAULT_MAX_RESULTS`` is the single source of truth for the cap:
    # the class attribute, the ``__init__`` default and the helper call
    # all derive from it, so the model-facing cap prose and the runtime
    # cap cannot drift.
    _DESCRIPTION_TEMPLATE = (
        "Find files matching a shell-style glob pattern. Returns paths "
        "relative to the search directory, sorted ascending. Use '**' for "
        "recursive matching across nested directories; '**' never follows "
        "symlinked directories. Results are capped at {max_results} "
        "matches, with a notice when the cap is reached. Unlike Python "
        "stdlib glob, "
        "'**' diverges in four ways: a trailing '**' yields directories "
        "only, so files at the root are excluded; the directory-slash "
        "forms '**/' and '**/*/' match nothing; '**' matches hidden "
        "directories; and a mid-pattern '**' also matches at the root, "
        "so patterns like '**/<literal>' return root-level hits where "
        "stdlib returns none (e.g. '**/*.txt' returns d.txt, '**/c' "
        "returns a/b/c)."
    )
    _DEFAULT_MAX_RESULTS = 1000
    description = _DESCRIPTION_TEMPLATE.format(max_results=_DEFAULT_MAX_RESULTS)
    input_schema = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern to match (e.g. '*.py' or '**/*.md').",
            },
            "path": {
                "type": "string",
                "description": "Root directory to search. Returned paths are relative to it.",
                "default": ".",
            },
        },
        "required": ["pattern"],
    }

    def __init__(
        self,
        workspace_root: str | None = None,
        max_results: int = _DEFAULT_MAX_RESULTS,
    ) -> None:
        self.floor = WorkspaceFloor(workspace_root)
        self.max_results = max_results
        self.description = self._DESCRIPTION_TEMPLATE.format(max_results=max_results)

    async def __call__(self, pattern: str, path: str = ".") -> str:
        # "." means the workspace root under a floor, not the process cwd.
        search_root = self.floor.default_dir(path)
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            _glob_search,
            pattern,
            search_root,
            self.floor,
            self.max_results,
        )


def _glob_search(
    pattern: str,
    path: str,
    floor: WorkspaceFloor | None,
    max_results: int,
) -> str:
    matches, total = _glob_matches(pattern, path, max_results)
    if floor is not None and floor.enforced:
        # A pattern like '../../etc/*' escapes root_dir, so filter the results
        # rather than trusting the search root alone.
        matches = [
            m for m in matches if floor.contains(os.path.join(path, m))
        ]
        # The cap counts matches found, not emitted: a floor filter can only
        # reduce the emitted set, so the notice holds only when the filter
        # removed nothing.
        if len(matches) < max_results:
            total = len(matches)
    if not matches:
        return "No files found."
    output = "\n".join(sorted(matches))
    if total > max_results:
        output += (
            f"\n[output limited to {max_results} matches; "
            f"{total - max_results} more match(es) omitted]"
        )
    return output


def _glob_matches(
    pattern: str, path: str, max_results: int
) -> tuple[list[str], int]:
    """Match *pattern* under *path*, bounded to *max_results* matches.

    Returns (matches, total): the first *max_results* matches (sorted) and
    the total number of matches found. Patterns with no ``**`` keep the
    fast path through ``glob.glob``; a pattern containing ``**`` uses a
    single bounded, symlink-safe walk instead, because Python's recursive
    glob descends into symlinked directories and a cycle would multiply or
    infinite-loop the walk. The walk stops emitting after the cap is hit
    but keeps counting, so the notice can state how many more matches
    existed (same shape as GrepTool's ``max_matches`` cap).
    """
    if "**" not in pattern:
        matches = _glob.glob(pattern, root_dir=path, recursive=True)
        return sorted(matches[:max_results]), len(matches)

    segments = pattern.split("/")
    state = _WalkState(max_results)
    _walk_match(path, "", segments, 0, state)
    return sorted(state.matches), state.total


class _WalkState:
    """Single-pass walk state: emitted matches plus the total found.

    After the cap is hit, matches are counted (``total``) but not stored,
    so the walk stays bounded by the tree size and the notice can state
    exactly how many more matches existed.
    """

    __slots__ = ("matches", "total", "max_results")

    def __init__(self, max_results: int) -> None:
        self.matches: list[str] = []
        self.total = 0
        self.max_results = max_results

    def add(self, rel: str) -> None:
        self.total += 1
        if len(self.matches) < self.max_results:
            self.matches.append(rel)


def _walk_match(
    root: str,
    rel: str,
    segments: list[str],
    i: int,
    state: _WalkState,
) -> None:
    """Match *segments* under *root* with a symlink-safe descent.

    *segments[i]* consumes the current directory level; ``**`` consumes
    zero or more directory levels (matching any and all components,
    including empty, per glob's documented semantics). Every other segment
    matches exactly one component via fnmatch (standard fnmatch
    semantics: ``*`` does not match a leading dot, ``?`` and ``[seq]``
    classes work). Symlinked directories are never entered, so a cycle
    cannot repeat the walk.
    """
    if i == len(segments):
        # Every segment consumed: the current directory itself is a match
        # (a trailing '**' matches any directory, including the root).
        if rel:
            state.add(rel)
        return

    segment = segments[i]
    last = i == len(segments) - 1

    if segment == "**":
        # Zero levels: the next segment is tried here.
        _walk_match(root, rel, segments, i + 1, state)
        # One or more levels: descend into subdirectories (never symlinks).
        for name in _dirnames(root):
            sub = os.path.join(root, name)
            subrel = posixpath.join(rel, name) if rel else name
            _walk_match(sub, subrel, segments, i, state)
        return

    if last:
        # Final segment: match files and directories in this directory.
        for name in _entries(root):
            candidate = os.path.join(root, name)
            if not fnmatch.fnmatch(name, segment):
                continue
            if os.path.isdir(candidate) or os.path.isfile(candidate):
                relname = posixpath.join(rel, name) if rel else name
                state.add(relname)
        return

    # Middle segment: must consume a directory, then continue.
    for name in _dirnames(root):
        if not fnmatch.fnmatch(name, segment):
            continue
        sub = os.path.join(root, name)
        subrel = posixpath.join(rel, name) if rel else name
        _walk_match(sub, subrel, segments, i + 1, state)


def _dirnames(directory: str) -> list[str]:
    """Sorted subdirectory names of *directory*, symlinks excluded.

    Symlinks are excluded by lstat (never following the link): a symlink
    to a directory would still be ``isdir``-true and could form a cycle.
    """
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    result = []
    for name in names:
        try:
            st = os.lstat(os.path.join(directory, name))
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode):
            result.append(name)
    return sorted(result)


def _entries(directory: str) -> list[str]:
    """Sorted names of files and directories in *directory*."""
    try:
        return sorted(os.listdir(directory))
    except OSError:
        return []

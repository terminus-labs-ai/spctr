"""Grep tool — search file contents for a pattern, line by line."""
from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import stat
import time
from collections.abc import Callable, Iterator

from spctr.tools.workspace_floor import WorkspaceFloor

# Directories that are pruned from recursive walks by default. These are
# never useful to grep and (e.g. a 221MB .venv) can blow up output.
_DEFAULT_IGNORE_DIRS = {
    ".venv",
    ".git",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
}

# Default bounds on the work of one search.
_MAX_FILE_BYTES = 20_000_000
_MAX_SECONDS = 120.0

# How many over-size files the skip notice names before it only counts them.
_NAMED_SKIPS = 3


class GrepTool:
    """Search files for lines matching a pattern.

    Searches a single file or recursively walks a directory, emitting each
    matching line as ``{filepath}:{lineno}:{linetext}`` (1-based line numbers).
    Supports regex or literal matching and an optional basename glob filter.
    Binary files (undecodable or containing a NUL byte) are skipped silently.

    Output is bounded to keep an agent from being flooded:

    * recursive walks prune ``ignore_dirs`` (merged with the built-in defaults);
    * any matching line longer than ``max_line_length`` is truncated;
    * at most ``max_matches`` matching lines are emitted, with a suppression
      notice appended when there are more.

    So is the work, because a file is read whole (spc-1221: a 3.9 GB database
    in the searched tree took a build down with it):

    * a file over ``max_file_bytes`` is skipped, and the result says which;
    * a search over ``max_seconds`` stops with what it has, and says so;
    * anything that is not a regular file (pipe, socket, device) is skipped.
    """

    name = "grep"
    description = (
        "Search file contents for a pattern (regex or literal) in one file "
        "or a directory tree, optionally scoped by a filename glob. Finds "
        "where a name, string or error appears. Use to find code or text."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Pattern to search for in each line.",
            },
            "path": {
                "type": "string",
                "description": "File or directory to search. Directories are searched recursively.",
                "default": ".",
            },
            "glob": {
                "type": "string",
                "description": "Only search files whose basename matches this glob (e.g. '*.py').",
            },
            "regex": {
                "type": "boolean",
                "description": "Treat pattern as a regular expression (default true). If false, match literally.",
                "default": True,
            },
        },
        "required": ["pattern"],
    }

    def __init__(
        self,
        max_line_length: int = 500,
        max_matches: int = 100,
        ignore_dirs: set[str] | None = None,
        workspace_root: str | None = None,
        max_file_bytes: int = _MAX_FILE_BYTES,
        max_seconds: float = _MAX_SECONDS,
    ) -> None:
        self.max_line_length = max_line_length
        self.max_matches = max_matches
        self.max_file_bytes = max_file_bytes
        self.max_seconds = max_seconds
        # Merge with defaults — never replace. Defaults always apply.
        self.ignore_dirs = _DEFAULT_IGNORE_DIRS | (ignore_dirs or set())
        self.floor = WorkspaceFloor(workspace_root)

    async def __call__(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        regex: bool = True,
        ignore_dirs: set[str] | None = None,
    ) -> str:
        # A per-call ignore set merges on top of the instance set (which itself
        # already includes the defaults). Merge, never replace.
        effective_ignore = self.ignore_dirs | (ignore_dirs or set())
        # "." means the workspace root under a floor, not the process cwd.
        search_root = self.floor.default_dir(path)
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            _grep,
            pattern,
            search_root,
            glob,
            regex,
            self.max_line_length,
            self.max_matches,
            effective_ignore,
            self.floor,
            self.max_file_bytes,
            self.max_seconds,
        )


def _grep(
    pattern: str,
    path: str,
    glob: str | None,
    regex: bool,
    max_line_length: int,
    max_matches: int,
    ignore_dirs: set[str],
    floor: WorkspaceFloor | None = None,
    max_file_bytes: int = _MAX_FILE_BYTES,
    max_seconds: float = _MAX_SECONDS,
) -> str:
    if regex:
        compiled = re.compile(pattern)
    else:
        compiled = re.compile(re.escape(pattern))

    deadline = time.monotonic() + max_seconds

    def expired() -> bool:
        return time.monotonic() >= deadline

    matches: list[str] = []
    total_found = 0
    capped = False
    oversized: list[str] = []
    for filepath in _files(path, glob, ignore_dirs, floor, expired):
        try:
            if not stat.S_ISREG(os.stat(filepath).st_mode):
                continue
            with open(filepath, "rb") as fb:
                # One byte past the limit tells "at" from "over", also for a
                # file that grows or reports no size.
                raw = fb.read(max_file_bytes + 1)
        except OSError:
            continue
        if len(raw) > max_file_bytes:
            oversized.append(filepath)
            continue

        # Robust binary skip: a NUL byte means binary even if UTF-8-decodable.
        if b"\x00" in raw:
            continue
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue

        for lineno, line in enumerate(content.splitlines(), start=1):
            if compiled.search(line):
                total_found += 1
                if len(matches) < max_matches:
                    text = _truncate_line(line, max_line_length)
                    matches.append(f"{filepath}:{lineno}:{text}")
                else:
                    capped = True

    output = "\n".join(matches) if matches else "No matches found."
    if capped:
        omitted = total_found - len(matches)
        output += (
            f"\n[output limited to {len(matches)} matches; "
            f"{omitted} more match(es) omitted]"
        )
    if oversized:
        named = ", ".join(oversized[:_NAMED_SKIPS])
        more = ", ..." if len(oversized) > _NAMED_SKIPS else ""
        output += (
            f"\n[skipped {len(oversized)} file(s) larger than "
            f"{max_file_bytes} bytes: {named}{more}]"
        )
    if expired():
        output += (
            f"\n[search stopped after {max_seconds:g} s; results are partial, "
            f"narrow the path or the glob]"
        )
    return output


def _files(
    path: str,
    glob: str | None,
    ignore_dirs: set[str],
    floor: WorkspaceFloor | None,
    expired: Callable[[], bool],
) -> Iterator[str]:
    """The files to search, one at a time, until `expired` says stop."""
    if not os.path.isdir(path):
        if glob is None or fnmatch.fnmatch(os.path.basename(path), glob):
            yield path
        return
    for dirpath, dirnames, filenames in os.walk(path):
        # Prune ignored directories in place so os.walk won't descend.
        dirnames[:] = [d for d in dirnames if d not in ignore_dirs]
        for filename in filenames:
            if expired():
                return
            if glob is not None and not fnmatch.fnmatch(filename, glob):
                continue
            candidate = os.path.join(dirpath, filename)
            # A symlinked file inside the tree can still point outside it.
            if floor is not None and not floor.contains(candidate):
                continue
            yield candidate


def _truncate_line(line: str, max_line_length: int) -> str:
    if len(line) <= max_line_length:
        return line
    return line[:max_line_length] + "... [truncated]"

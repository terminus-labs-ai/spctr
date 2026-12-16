"""Workspace floor — shared path confinement for tools that touch the disk.

``SR2_WORKSPACE`` is meant to be a floor under everything a tool can reach, but
until now only the writing tools enforced it (FR3/FR4). Reads were unconfined,
so an agent with ``file_read`` could reach anything the process could, workspace
or not — which matters the moment an agent runs somewhere its operator does not
fully trust it, as the Grindforge Discord bot does.

The contract, matching the one file_write.py established:

* relative paths resolve against the first workspace root, not the process
  cwd;
* any path resolving outside every root is rejected with ValueError;
* ``workspace_root=None`` disables enforcement, preserving standalone
  behaviour for callers that never set SR2_WORKSPACE.

Multi-root (spc-1200): ``SR2_WORKSPACE`` may be colon-separated — e.g. a
guest that works in ``/workspace`` but owns its deployed ``~/.sr2`` home.
Relative paths anchor to the first root; a path inside *any* root passes
the floor.
"""
from __future__ import annotations

from pathlib import Path


def parse_workspace_roots(raw: str) -> list[Path]:
    """Parse a (possibly colon-separated) SR2_WORKSPACE value into roots.

    Single-root values behave exactly as before. Each root is expanded
    (``~``) and resolved; empty segments (a trailing colon) are ignored.
    """
    return [Path(part).expanduser().resolve() for part in raw.split(":") if part]


class WorkspaceFloor:
    """Resolves and validates paths against optional workspace roots."""

    def __init__(self, workspace_root: str | None = None) -> None:
        if workspace_root is not None:
            self.workspace_roots: list[Path] = parse_workspace_roots(workspace_root)
            # Back-compat: the first root anchors relative paths and error
            # messages name it first.
            self.workspace_root: Path | None = self.workspace_roots[0]
        else:
            self.workspace_roots = []
            self.workspace_root = None

    @property
    def enforced(self) -> bool:
        return self.workspace_root is not None

    def resolve(self, path: str) -> str:
        """Resolve *path* for use, anchoring relative paths to the first root."""
        if self.workspace_root is None:
            return path
        p = Path(path).expanduser()
        if not p.is_absolute():
            return str(self.workspace_root / p)
        return str(p)

    def _roots(self) -> list[Path]:
        return self.workspace_roots

    def check(self, path: str) -> None:
        """Raise ValueError if *path* resolves outside every workspace root.

        Resolution follows symlinks, so a link planted inside a workspace
        cannot be used to step outside it.
        """
        if self.workspace_root is None:
            return
        resolved = Path(self.resolve(path)).resolve()
        if any(resolved.is_relative_to(root) for root in self._roots()):
            return
        named = ", ".join(str(root) for root in self._roots())
        raise ValueError(
            f"Path {resolved} is outside workspace {named}. "
            f"This tool may only reach paths within the workspace root."
        )

    def checked(self, path: str) -> str:
        """Resolve *path* and confirm it is inside the root. Returns the path."""
        self.check(path)
        return self.resolve(path)

    def contains(self, path: str) -> bool:
        """Return True if *path* is within any root (always True when off)."""
        if self.workspace_root is None:
            return True
        resolved = Path(path).resolve()
        return any(resolved.is_relative_to(root) for root in self._roots())

    def default_dir(self, path: str) -> str:
        """Resolve a directory argument whose default is the cwd (``.``).

        Under a floor, "." means the workspace root rather than wherever the
        process happens to be.
        """
        if self.workspace_root is not None and path == ".":
            return str(self.workspace_root)
        return self.checked(path)

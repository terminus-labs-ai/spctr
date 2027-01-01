"""Evaluate ``agent.permissions`` for one tool call.

A guard rail against unwanted calls, not a sandbox: it compares text and never
interprets what a command does. See docs/CONFIG-REFERENCE.md.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spctr.config import PermissionPolicy, PermissionRule

# Shell syntax that can run, or write, more than the command a glob matched.
_SHELL_COMPOUND = re.compile(r"[;&|<>\n\r`]|\$\(")
_SHELL_SEPARATORS = re.compile(r"[;&|<>\n\r`(){}]+")


def denying_policy(
    policies: Iterable[PermissionPolicy],
    names: set[str],
    arguments: dict[str, Any],
) -> PermissionPolicy | None:
    """Return the first policy that refuses the call, or None to let it run.

    ``names`` holds every name the tool answers to, so a rule on one alias
    covers the others. Every policy has to let the call through, which is why
    a more specific config can only restrict further.
    """
    for policy in policies:
        if any(_matches(r, names, arguments, policy, _denies) for r in policy.deny):
            return policy
        if policy.default == "deny" and not any(
            _matches(r, names, arguments, policy, _allows) for r in policy.allow
        ):
            return policy
    return None


def _matches(
    rule: PermissionRule,
    names: set[str],
    arguments: dict[str, Any],
    policy: PermissionPolicy,
    value_matches: Callable[[list[str], str, bool], bool],
) -> bool:
    return any(fnmatchcase(name, rule.tool) for name in names) and all(
        field in arguments
        and value_matches(_texts(arguments[field]), glob, field in policy.shell_args)
        for field, glob in rule.args.items()
    )


def _denies(texts: list[str], glob: str, is_shell: bool) -> bool:
    """One matching text, or one matching part of a command, is enough."""
    if is_shell:
        texts = texts + [
            part.strip() for text in texts for part in _SHELL_SEPARATORS.split(text)
        ]
    return any(fnmatchcase(text, glob) for text in texts)


def _allows(texts: list[str], glob: str, is_shell: bool) -> bool:
    """Every text must match; a compound command only matches verbatim."""
    return bool(texts) and all(
        text == glob
        or (
            fnmatchcase(text, glob)
            and not (is_shell and _SHELL_COMPOUND.search(text))
        )
        for text in texts
    )


def _texts(value: Any) -> list[str]:
    """Flatten an argument into the texts a glob is compared with."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for pair in value.items() for item in pair for t in _texts(item)]
    if isinstance(value, list):
        return [t for item in value for t in _texts(item)]
    return [json.dumps(value)]

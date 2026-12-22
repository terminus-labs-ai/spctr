"""Per-interface guidance sections and registration hooks.

Leaf module: imports nothing from ``spctr`` so interface modules can
register into it at import time without cycles.

Each interface owns the operating conventions its agents need (spctr-38,
spec agent-self-knowledge FR 5): the section is static text in the
interface's own module, registered here under the interface's name. The
``self_identity`` resolver selects and renders ONLY the section matching
the current interface — other interfaces' sections are never rendered,
so guidance and the active interface can never disagree.

This slice registers guidance sections only. Interface tool registration
(``discord_send_file``, ``zulip_upload_file`` — spec FR 6) arrives in the
next slice and will live beside these hooks.
"""
from __future__ import annotations

# Interface name -> guidance section text. Interfaces register at import
# time via register_guidance_section; unregistered names (repl, tui,
# single_shot, unknown) simply have no section.
_GUIDANCE_SECTIONS: dict[str, str] = {}


def register_guidance_section(interface: str, section: str) -> None:
    """Register an interface's static guidance section.

    Overwrites any earlier registration for the same interface (a module
    importing twice must not stack sections). Empty sections are
    accepted — an interface whose section is empty renders nothing.
    """
    _GUIDANCE_SECTIONS[interface] = section


def get_guidance_section(interface: str | None) -> str | None:
    """Return the registered section for *interface*, or None.

    None when no section is registered for the name (repl/tui/
    single_shot, unknown interfaces) or for a missing interface —
    the resolver renders nothing in either case, no error.
    """
    if interface is None:
        return None
    return _GUIDANCE_SECTIONS.get(interface)


__all__ = ["get_guidance_section", "register_guidance_section"]

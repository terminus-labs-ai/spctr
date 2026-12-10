"""Reminder feature (spc-138 epic, slice spc-139).

Per-agent one-shot reminders: a single ``reminders`` config block enables
both the ``reminder`` tool and the delivery loop (FR6). Reminders persist
as ``reminders/<agent>/<id>.md`` files under ``$SR2_HOME`` (FR 39, D6 —
the schedule store's frontmatter shape with the reminder text as body),
deliver at due time through the owning interface's send callable, and are
at-least-once durable (FR17).

spc-139 ships create and delivery; spc-140 adds list, cancel, named
channels and the FR18 retry policy; Discord delivery arrives in spc-141.
"""
from __future__ import annotations

from spctr.reminders.loop import DeliveryLoop
from spctr.reminders.store import Reminder, ReminderStore, reminder_store_for
from spctr.reminders.tool import (
    ChannelMatch,
    ReminderOrigin,
    ReminderTool,
)

__all__ = [
    "ChannelMatch",
    "DeliveryLoop",
    "Reminder",
    "ReminderOrigin",
    "ReminderStore",
    "ReminderTool",
    "reminder_store_for",
]

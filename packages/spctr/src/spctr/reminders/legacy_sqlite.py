"""Legacy-facing names of the sqlite reminder store (spc-139).

The implementation lives in ``spctr.reminders.base_sqlite`` (shared
with the FR 39 markdown store); this module keeps the historical import
paths — the public store class and the sqlite column single source
(spc-144, spc-145) — importable as they were before the file move of
spc-1138, because legacy fixtures and the column-dedup tests import
them from here.
"""
from __future__ import annotations

from spctr.reminders.base_sqlite import (  # noqa: F401
    _COLUMN_DEFS,
    _COLUMNS,
    _EXCLUDED_FROM_INSERT,
    _INSERT_COLUMNS,
    _RETRY_COLUMN,
    _RETRY_DECL,
    _SCHEMA,
    _TS_BINDINGS,
    Column,
    LEGACY_SQLITE_FALLBACK,
    Reminder,
    SqliteReminderStore,
)

# The sqlite implementation, under the name the pre-spc-1138 world used.
ReminderStore = SqliteReminderStore

__all__ = [
    "Column",
    "Reminder",
    "ReminderStore",
    "SqliteReminderStore",
    "_COLUMN_DEFS",
    "_COLUMNS",
    "_RETRY_COLUMN",
]

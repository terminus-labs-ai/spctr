"""Tests for spc-50: Persistent SQLiteProvenanceStore wiring.

Covers:
  A. SpctrConfig.provenance_store_path field
  B. Runtime._resolve_provenance_path() — default, custom, disabled
  C. Runtime.initialize() connects SQLiteProvenanceStore
  D. Runtime.aclose() closes the store
  E. Runtime → Session → SR2 threading
  F. Persistence across reconnect (simulated restart)
"""

from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sr2.models import TextBlock
from sr2.pipeline.provenance import Entry, EntryOrigin
from spctr.config import AgentConfig, ModelConfig, SpctrConfig


def _make_config(**kwargs) -> SpctrConfig:
    """Build a minimal SpctrConfig, allowing overrides."""
    overrides = dict(
        agent=AgentConfig(name="test"),
        models={"default": ModelConfig(model="test-model", base_url="http://test:8000")},
        pipeline={"layers": [
            {"name": "system", "target": "system", "resolvers": [
                {"type": "static", "config": {"text": "You are helpful."}}
            ]},
        ]},
    )
    overrides.update(kwargs)
    return SpctrConfig(**overrides)


# ---------------------------------------------------------------------------
# A. Config field
# ---------------------------------------------------------------------------

class TestConfigProvenanceStorePath:
    def test_defaults_to_none(self):
        config = _make_config()
        assert config.provenance_store_path is None

    def test_accepts_custom_path(self):
        config = _make_config(provenance_store_path="/custom/path.db")
        assert config.provenance_store_path == "/custom/path.db"

    def test_accepts_empty_string_to_disable(self):
        config = _make_config(provenance_store_path="")
        assert config.provenance_store_path == ""

    def test_accepts_tilde_path(self):
        config = _make_config(provenance_store_path="~/.my-spctr/provenance.db")
        assert config.provenance_store_path == "~/.my-spctr/provenance.db"


# ---------------------------------------------------------------------------
# B. Runtime._resolve_provenance_path()
# ---------------------------------------------------------------------------

class TestResolveProvenancePath:
    def test_default_returns_sr2_spctr_path(self):
        from spctr.runtime import Runtime

        config = _make_config()
        path = Runtime._resolve_provenance_path(config)
        assert path is not None
        assert "provenance.db" in path
        assert ".spctr" in path

    def test_custom_path_is_resolved(self):
        from spctr.runtime import Runtime

        config = _make_config(provenance_store_path="/tmp/test-provenance.db")
        path = Runtime._resolve_provenance_path(config)
        assert path == "/tmp/test-provenance.db"

    def test_empty_string_returns_none(self):
        from spctr.runtime import Runtime

        config = _make_config(provenance_store_path="")
        path = Runtime._resolve_provenance_path(config)
        assert path is None

    def test_tilde_expanded(self):
        from spctr.runtime import Runtime

        config = _make_config(provenance_store_path="~/custom.db")
        path = Runtime._resolve_provenance_path(config)
        assert not path.startswith("~")
        assert str(Path.home()) in path


# ---------------------------------------------------------------------------
# C. Runtime.initialize() connects store
# ---------------------------------------------------------------------------

class TestRuntimeInitializeProvenance:
    @pytest.mark.asyncio
    async def test_initialize_connects_store(self):
        from spctr.runtime import Runtime

        config = _make_config()
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=config)

        assert runtime._provenance_store is None
        assert runtime._provenance_store_path is not None

        # Patch where the import resolves — the sqlite module
        with patch(
            "sr2.pipeline.stores.sqlite.SQLiteProvenanceStore"
        ) as MockStore:
            mock_instance = AsyncMock()
            MockStore.return_value = mock_instance
            await runtime.initialize()

        MockStore.assert_called_once_with(
            db_path=runtime._provenance_store_path,
            # sr2-198: default config value threaded from PipelineConfig.
            busy_timeout_ms=5000,
        )
        mock_instance.connect.assert_awaited_once()
        assert runtime._provenance_store is mock_instance

    @pytest.mark.asyncio
    async def test_ac2_r2_configured_timeout_reaches_persistent_store(
        self, tmp_path
    ):
        """AC2-r2: a pipeline YAML value of 1234 lands on the persistent
        store's OWN connection after Runtime.initialize()."""
        from spctr.runtime import Runtime

        config = _make_config(
            provenance_store_path=str(tmp_path / "prov.db"),
            pipeline={
                "layers": [
                    {"name": "system", "target": "system", "resolvers": [
                        {"type": "static", "config": {"text": "You are helpful."}}
                    ]},
                ],
                "provenance_busy_timeout_ms": 1234,
            },
        )
        assert config.pipeline.provenance_busy_timeout_ms == 1234
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=config)

        await runtime.initialize()
        try:
            store = runtime._provenance_store
            cursor = await store._db.execute("PRAGMA busy_timeout")
            row = await cursor.fetchone()
            assert row[0] == 1234, (
                "the persistent store must carry the configured timeout; "
                "reading 5000 means the wiring never passed it"
            )
        finally:
            await runtime.aclose()

    @pytest.mark.asyncio
    async def test_initialize_skips_when_disabled(self):
        from spctr.runtime import Runtime

        config = _make_config(provenance_store_path="")
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=config)

        assert runtime._provenance_store_path is None

        with patch(
            "sr2.pipeline.stores.sqlite.SQLiteProvenanceStore"
        ) as MockStore:
            await runtime.initialize()

        MockStore.assert_not_called()
        # spctr-47: "" selects the shared in-memory store (a working store),
        # not "no store" — sessions still write their archive in-process.
        from sr2.pipeline.provenance import InMemoryProvenanceStore
        assert isinstance(runtime._provenance_store, InMemoryProvenanceStore)


# ---------------------------------------------------------------------------
# D. Runtime.aclose() closes store
# ---------------------------------------------------------------------------

class TestRuntimeACloseProvenance:
    @pytest.mark.asyncio
    async def test_aclose_closes_store(self):
        from spctr.runtime import Runtime

        config = _make_config()
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=config)

        mock_store = AsyncMock()
        runtime._provenance_store = mock_store

        await runtime.aclose()

        mock_store.close.assert_awaited_once()
        assert runtime._provenance_store is None

    @pytest.mark.asyncio
    async def test_aclose_noop_when_no_store(self):
        from spctr.runtime import Runtime

        config = _make_config(provenance_store_path="")
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=config)

        await runtime.aclose()  # must not raise


# ---------------------------------------------------------------------------
# E. Runtime → Session → SR2 threading
# ---------------------------------------------------------------------------

class TestProvenanceStoreThreading:
    def test_new_session_passes_store_to_session(self):
        from spctr.runtime import Runtime

        mock_store = MagicMock()

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.session.SR2") as MockSR2:
                MockSR2.return_value = MagicMock()
                runtime = Runtime(config=_make_config())
                runtime._provenance_store = mock_store
                runtime.new_session(frame_id="test-frame")

        call_kwargs = MockSR2.call_args.kwargs
        assert call_kwargs["provenance_store"] is mock_store

    def test_new_session_passes_none_when_not_initialized(self):
        from spctr.runtime import Runtime

        with patch("spctr.live_llm.LiteLLMCallable"):
            with patch("spctr.session.SR2") as MockSR2:
                MockSR2.return_value = MagicMock()
                runtime = Runtime(config=_make_config())
                # _provenance_store is None before initialize()
                runtime.new_session(frame_id="test-frame")

        call_kwargs = MockSR2.call_args.kwargs
        assert call_kwargs["provenance_store"] is None

    def test_session_accepts_provenance_store_param(self):
        """Session.__init__ accepts provenance_store and passes it to SR2."""
        from spctr.session import Session

        mock_store = MagicMock()
        mock_llm = MagicMock()

        with patch("spctr.session.SR2") as MockSR2:
            MockSR2.return_value = MagicMock()
            Session(
                frame_id="f1",
                config=_make_config(),
                llm=mock_llm,
                registry=MagicMock(),
                provenance_store=mock_store,
            )

        call_kwargs = MockSR2.call_args.kwargs
        assert call_kwargs["provenance_store"] is mock_store


# ---------------------------------------------------------------------------
# F. Persistence across reconnect (simulated restart)
# ---------------------------------------------------------------------------

class TestPersistenceAcrossRestart:
    @pytest.mark.asyncio
    async def test_entries_survive_reconnect(self):
        """Write an entry, close store, reopen, verify entry persists.

        Simulates a process restart: close() → new instance → connect() → get().
        """
        from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            # First "process": write entry
            store1 = SQLiteProvenanceStore(db_path=db_path)
            await store1.connect()

            entry = Entry(
                id="test-entry-1",
                session_id="test-session",
                layer="system",
                origin=EntryOrigin(kind="resolver", name="static"),
                content=TextBlock(text="Hello, persistent provenance"),
                sources=(),
                created_at=datetime.now(timezone.utc),
            )
            await store1.write(entry)
            await store1.close()

            # Second "process": read entry
            store2 = SQLiteProvenanceStore(db_path=db_path)
            await store2.connect()

            retrieved = await store2.get("test-entry-1")
            assert retrieved is not None
            assert retrieved.id == "test-entry-1"
            assert retrieved.session_id == "test-session"
            assert isinstance(retrieved.content, TextBlock)
            assert retrieved.content.text == "Hello, persistent provenance"

            await store2.close()
        finally:
            Path(db_path).unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_multiple_sessions_share_store(self):
        """Two sessions writing to the same store can read each other's entries."""
        from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            store = SQLiteProvenanceStore(db_path=db_path)
            await store.connect()

            # Session A writes
            entry_a = Entry(
                id="entry-a",
                session_id="session-a",
                layer="system",
                origin=EntryOrigin(kind="resolver", name="static"),
                content=TextBlock(text="From session A"),
                sources=(),
                created_at=datetime.now(timezone.utc),
            )
            await store.write(entry_a)

            # Session B writes
            entry_b = Entry(
                id="entry-b",
                session_id="session-b",
                layer="system",
                origin=EntryOrigin(kind="resolver", name="static"),
                content=TextBlock(text="From session B"),
                sources=(),
                created_at=datetime.now(timezone.utc),
            )
            await store.write(entry_b)

            # Both entries are queryable
            sessions_a = await store.get_session("session-a")
            assert len(sessions_a) == 1
            assert sessions_a[0].id == "entry-a"

            sessions_b = await store.get_session("session-b")
            assert len(sessions_b) == 1
            assert sessions_b[0].id == "entry-b"

            await store.close()
        finally:
            Path(db_path).unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_runtime_full_lifecycle(self):
        """End-to-end: Runtime constructs store, initialize connects, aclose closes."""
        from spctr.runtime import Runtime

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            config = _make_config(provenance_store_path=db_path)

            with patch("spctr.live_llm.LiteLLMCallable"):
                runtime = Runtime(config=config)

            # Before initialize: store not connected
            assert runtime._provenance_store is None
            assert runtime._provenance_store_path == db_path

            # After initialize: store connected
            await runtime.initialize()
            assert runtime._provenance_store is not None

            # DB file should exist after connect
            assert Path(db_path).exists()

            # After aclose: store disconnected
            await runtime.aclose()
            assert runtime._provenance_store is None
        finally:
            Path(db_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# G. Regression (spc-130): store connected but never written after N turns
# ---------------------------------------------------------------------------


class TestProvenanceWritesLandOnTurns:
    """Regression for spc-130: the store was connected but raw-content resolvers
    never wrote entries because add_content skipped the store for the 'old path'.

    These tests run a real SR2 pipeline (not mocked) with a mock LLM and assert
    that the provenance store grows after turns complete.
    """

    @pytest.mark.asyncio
    async def test_store_grows_after_single_turn(self, tmp_path):
        """A single turn through the real pipeline writes entries to the store."""
        from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore
        from sr2.protocols.llm import StreamEvent
        from spctr.session import Session
        from spctr.tools.registry import ToolRegistry

        db_path = str(tmp_path / "prov.db")
        store = SQLiteProvenanceStore(db_path=db_path)
        await store.connect()

        class _MockLLM:
            async def stream(self, request):
                yield StreamEvent(type="text", text="Hello!")

            async def complete(self, request):
                from sr2.protocols.llm import CompletionResponse
                from sr2.models import TextBlock as TB
                return CompletionResponse(
                    id="r", content=[TB(text="Hello!")], stop_reason="end_turn"
                )

        config = _make_config()
        registry = ToolRegistry()
        session = Session(
            frame_id="test-frame",
            config=config,
            llm=_MockLLM(),
            registry=registry,
            provenance_store=store,
        )

        # Run a turn
        events = [ev async for ev in session.stream_message("Hi there")]
        assert any(hasattr(ev, "text") for ev in events)

        # The store must have entries — this is the regression assertion.
        entries = await store.get_session("test-frame")
        assert len(entries) > 0, (
            "Provenance store is connected but was never written after a turn. "
            "This is the spc-130 bug: raw-content resolvers must produce entries."
        )

        await store.close()

    @pytest.mark.asyncio
    async def test_store_grows_after_multiple_turns(self, tmp_path):
        """Multiple turns each add entries to the store (row count grows)."""
        from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore
        from sr2.protocols.llm import StreamEvent
        from spctr.session import Session
        from spctr.tools.registry import ToolRegistry

        db_path = str(tmp_path / "prov.db")
        store = SQLiteProvenanceStore(db_path=db_path)
        await store.connect()

        call_count = 0

        class _MockLLM:
            async def stream(self, request):
                nonlocal call_count
                call_count += 1
                yield StreamEvent(type="text", text=f"Response {call_count}")

            async def complete(self, request):
                from sr2.protocols.llm import CompletionResponse
                from sr2.models import TextBlock as TB
                return CompletionResponse(
                    id="r", content=[TB(text="ok")], stop_reason="end_turn"
                )

        config = _make_config()
        registry = ToolRegistry()
        session = Session(
            frame_id="multi-frame",
            config=config,
            llm=_MockLLM(),
            registry=registry,
            provenance_store=store,
        )

        # Turn 1
        [ev async for ev in session.stream_message("First")]
        count_after_1 = len(await store.get_session("multi-frame"))
        assert count_after_1 > 0, "No entries after first turn"

        # Turn 2
        [ev async for ev in session.stream_message("Second")]
        count_after_2 = len(await store.get_session("multi-frame"))
        assert count_after_2 > count_after_1, (
            f"Store did not grow between turns: {count_after_1} → {count_after_2}"
        )

        await store.close()


# ---------------------------------------------------------------------------
# G. Docs pin (sr2-198 AC3-r1)
# ---------------------------------------------------------------------------

_DOCS_ROOT = Path(__file__).resolve().parent.parent


class TestBusyTimeoutDocs:
    """AC3-r1: the example config and configuration reference both name the
    key, its unit (milliseconds), default (5000), validation (nonnegative)
    and restart requirement."""

    def test_config_example_yaml_documents_field(self):
        example = (_DOCS_ROOT / "config.example.yaml").read_text(encoding="utf-8")
        entry = [
            line
            for line in example.splitlines()
            if "provenance_busy_timeout_ms" in line
        ]
        assert entry, "config.example.yaml has no provenance_busy_timeout_ms entry"
        line = entry[0]
        assert "5000" in line, "example entry does not show the 5000 default"
        assert "ms" in line.lower() or "millisecond" in line.lower(), (
            "example entry does not state the units"
        )

    def test_reference_documents_field_completely(self):
        reference = (_DOCS_ROOT / "docs" / "CONFIG-REFERENCE.md").read_text(
            encoding="utf-8"
        )
        import re

        heading = re.search(
            r"^### `pipeline\.provenance_busy_timeout_ms`.*$",
            reference,
            re.MULTILINE,
        )
        assert heading, "no ### `pipeline.provenance_busy_timeout_ms` heading"
        body = reference[heading.start(): heading.start() + 1200]
        assert "millisecond" in body.lower(), "field entry does not state the units"
        assert "5000" in body, "field entry does not state the default"
        assert "nonnegative" in body.lower() or "negative" in body.lower(), (
            "field entry does not state the validation"
        )
        assert "restart" in body.lower(), (
            "field entry does not state the restart requirement"
        )

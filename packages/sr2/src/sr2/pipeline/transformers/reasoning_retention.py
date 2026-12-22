"""ReasoningRetentionTransformer: strip or summarise thinking after a turn.

spctr-57: with ``replay_reasoning: true`` (the default) each assistant
message keeps its ``ThinkingBlock`` entries in the next turn's request —
expensive on long builds. This transformer fires on the ``turn_end``
lifecycle event (engine emission, ``EventPhase.COMPLETED``, before the
end-of-turn compile) and rewrites the session resolvers' in-memory
history in place: ``mode: strip`` drops every ``ThinkingBlock`` from
assistant messages; ``mode: summarize`` replaces each assistant message's
thinking with one user message carrying ``summary_header`` plus an LLM
summary. The next turn's request is rebuilt from the session resolvers,
so the rewrite is what persists — the layer's own content is cleared at
the start of every turn.

Only ``ThinkingBlock`` entries in assistant messages are ever touched:
tool calls, tool results, assistant text and user content pass through
unchanged (FR 5). Already-summarised messages (recognised by the
``summary_header`` prefix on the preceding user message) are skipped, so
a summary is computed once per turn and never re-summarised (FR 4); on
a restart the rebuilt history already carries the summaries. A summary
failure (call raised, empty text, or a summary not smaller than its
input) logs a WARNING naming the cause and leaves the content unchanged;
nothing is retried within the same turn.
"""

from __future__ import annotations

import logging

from sr2.config.models import ConfigError, TransformerConfig
from sr2.models import ContentBlock, Message, TextBlock, ThinkingBlock
from sr2.pipeline.dependencies import Dependencies
from sr2.pipeline.events import Event, EventPhase, EventSubscription
from sr2.pipeline.models import TransformationResult
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.pipeline.utils import PHASE_MAP, build_subscriptions
from sr2.protocols.llm import CompletionRequest, LLMCallable

logger = logging.getLogger(__name__)

_DEFAULT_MODE = "strip"
_DEFAULT_SUMMARY_HEADER = "[Reasoning summary]"
_DEFAULT_SUMMARIZATION_PROMPT = (
    "Summarise this reasoning concisely in one or two sentences."
)


class ReasoningRetentionTransformer:
    """Strip or summarise thinking content after a turn completes.

    Subscribes to ``turn_end`` by default. The rewrite targets the session
    resolvers wired in by the orchestrator (``_history_sink``); without a
    sink it falls back to the layer content it is handed.
    """

    name: str = "reasoning_retention"

    def __init__(
        self,
        config: TransformerConfig,
        llm: LLMCallable | None = None,
        token_counter=None,
    ) -> None:
        self._config = config
        self._llm = llm
        self._token_counter = token_counter or CharacterTokenCounter()
        self.execution_count: int = 0
        # Set by the orchestrator on session-layer instances: a callable
        # returning the list[SessionResolver] this layer draws history
        # from. The transformer rewrites their in-memory history in place
        # after the turn (the next turn's request is rebuilt from it).
        self._history_sink = None

        if config.subscriptions:
            self.subscriptions: list[EventSubscription] = build_subscriptions(
                config.subscriptions, PHASE_MAP, []
            )
        else:
            self.subscriptions = [
                EventSubscription(
                    event_name="turn_end", phase=EventPhase.COMPLETED
                )
            ]
        self.max_executions = config.max_executions

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls, config: TransformerConfig, deps: Dependencies
    ) -> "ReasoningRetentionTransformer":
        """Construct from a TransformerConfig and a Dependencies container."""
        if config.config.get("mode", _DEFAULT_MODE) == "summarize":
            if deps.llm is None:
                raise ConfigError(
                    "transformer 'reasoning_retention' in summarize mode "
                    "requires an LLM but none was provided"
                )
            cfg = config.config or {}
            key = cfg.get("model") if cfg.get("model") else None

            if key is not None:
                # Explicit model key: must be present — no silent fallback.
                if key not in deps.llm:
                    raise ConfigError(
                        f"transformer 'reasoning_retention' configured model={key!r} "
                        f"but that key is absent from deps.llm (available: {list(deps.llm.keys())!r})"
                    )
                llm = deps.llm[key]
            else:
                # No model key in config: use "default" if present, else raise.
                if "default" not in deps.llm:
                    raise ConfigError(
                        "transformer 'reasoning_retention' in summarize mode has "
                        "no 'model' config key and deps.llm has no 'default' entry "
                        f"(available: {list(deps.llm.keys())!r})"
                    )
                llm = deps.llm["default"]
        else:
            llm = None
        return cls(config, llm)

    # ------------------------------------------------------------------
    # Transformer protocol
    # ------------------------------------------------------------------

    async def transform(
        self, content: list[ContentBlock], events: list[Event]
    ) -> TransformationResult:
        cfg = self._config.config or {}
        mode = cfg.get("mode", _DEFAULT_MODE)

        if self._history_sink is not None:
            # The layer's own content is rebuilt every turn from the session
            # resolvers, so the transform that persists is the history
            # itself. Rewrite it in place (seed() semantics: independent
            # copies), then return the transformed messages as the layer
            # content so the end-of-turn compile sees the same thing.
            resolvers = self._history_sink()
            if not resolvers:
                return self._noop()
            messages = [m.model_copy(deep=True) for m in resolvers[0].history]
        else:
            messages = [item for item in content if isinstance(item, Message)]

        if mode == "strip":
            new_messages = self._strip_all(messages)
        else:
            new_messages = await self._summarise_all(messages, cfg)

        for resolver in self._history_sink() if self._history_sink is not None else []:
            resolver.seed(new_messages)

        return TransformationResult(
            transformer_name=self.name,
            source_layer=self.name,
            content=new_messages,
            events=[],
            entries=[],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _noop(self) -> TransformationResult:
        return TransformationResult(
            transformer_name=self.name,
            source_layer=self.name,
            content=None,
            events=[],
            entries=[],
        )

    @staticmethod
    def _is_summary_user_message(item: object, header: str) -> bool:
        """FR 4: recognise this transformer's own output.

        A user message whose first text block starts with the configured
        ``summary_header`` was written by a previous transform, so the
        assistant message that follows it is already summarised.
        """
        if not isinstance(item, Message) or item.role != "user":
            return False
        for block in item.content:
            if isinstance(block, TextBlock):
                return block.text.startswith(header)
        return False

    def _assistant_has_thinking(self, item: object) -> bool:
        return (
            isinstance(item, Message)
            and item.role == "assistant"
            and any(isinstance(b, ThinkingBlock) for b in item.content)
        )

    def _strip_message(self, message: Message) -> Message:
        """Drop every ThinkingBlock; text, tool calls and all else survive."""
        return message.model_copy(
            deep=True,
            update={
                "content": [
                    b for b in message.content if not isinstance(b, ThinkingBlock)
                ]
            },
        )

    def _strip_all(self, messages: list[Message]) -> list[Message]:
        return [
            self._strip_message(m) if self._assistant_has_thinking(m) else m
            for m in messages
        ]

    async def _summarise_all(
        self, messages: list[Message], cfg: dict
    ) -> list[Message]:
        """Replace each unsummarised assistant message's thinking with one
        user message placed immediately after it (FR 3)."""
        header = cfg.get("summary_header") or _DEFAULT_SUMMARY_HEADER
        out: list[Message] = []
        for index, message in enumerate(messages):
            out.append(message)
            if not self._assistant_has_thinking(message):
                continue
            # FR 4: already summarised by a previous run — the summary
            # message was placed immediately after the assistant message, so
            # a summary_header user message anywhere after it means the
            # thinking it replaced is already condensed (never re-summarise).
            if any(
                self._is_summary_user_message(m, header) for m in messages[index + 1 :]
            ):
                continue
            thinking = "".join(
                b.text for b in message.content if isinstance(b, ThinkingBlock)
            )
            thinking_tokens = self._token_counter.count(
                [ThinkingBlock(text=thinking)]
            )
            try:
                summary_text = await self._summarise(thinking, cfg)
            except Exception as exc:  # noqa: BLE001 - NFR: never escape the pipeline
                logger.warning(
                    "reasoning_retention: summary call failed: %s; content left unchanged",
                    exc,
                )
                continue
            if not summary_text.strip():
                logger.warning(
                    "reasoning_retention: summary call returned empty text; "
                    "content left unchanged"
                )
                continue
            summary_msg = Message(
                role="user",
                content=[TextBlock(text=header + "\n\n" + summary_text)],
            )
            summary_tokens = self._token_counter.count([summary_msg])
            if thinking_tokens <= 0 or summary_tokens >= thinking_tokens:
                logger.warning(
                    "reasoning_retention: summary (%d tokens) does not shrink "
                    "thinking (%d tokens); content left unchanged",
                    summary_tokens,
                    thinking_tokens,
                )
                continue
            # Success: the summary message replaces the thinking — the
            # assistant message keeps its text and tool calls, drops the
            # ThinkingBlocks (FR 3).
            out[-1] = self._strip_message(message)
            out.append(summary_msg)
        return out

    async def _summarise(self, thinking_text: str, cfg: dict) -> str:
        """One LLM call for the turn's reasoning; returns the summary text."""
        prompt = cfg.get("summarization_prompt") or _DEFAULT_SUMMARIZATION_PROMPT
        request = CompletionRequest(
            system=[TextBlock(text=prompt)],
            messages=[Message(role="user", content=[TextBlock(text=thinking_text)])],
        )
        response = await self._llm.complete(request)
        for block in response.content:
            if isinstance(block, TextBlock):
                return block.text
        return ""

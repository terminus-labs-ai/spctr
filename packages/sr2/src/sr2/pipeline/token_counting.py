"""Token counting implementations."""

from __future__ import annotations

import json

from sr2.models import (
    ContentBlock,
    ImageBlock,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)

CHARS_PER_TOKEN = 4


class CharacterTokenCounter:
    """Estimates tokens as chars // 4. Zero-dependency fallback.

    A ``Message`` counts as the sum of its content blocks (FR 8).
    """

    def count(self, content: list[ContentBlock | Message]) -> int:
        return self._chars(content) // CHARS_PER_TOKEN

    def _chars(self, content: list[ContentBlock | Message]) -> int:
        total_chars = 0
        for block in content:
            if isinstance(block, Message):
                total_chars += self._chars(block.content)
            elif isinstance(block, (TextBlock, ThinkingBlock)):
                total_chars += len(block.text)
            elif isinstance(block, ImageBlock):
                # spc-1149: base64 data dominates the wire payload; count the
                # encoded length (the hub's chars/4 estimate sees the same
                # bytes via json.dumps).
                total_chars += len(block.media_type) + len(block.data)
            elif isinstance(block, ToolUseBlock):
                total_chars += len(block.name) + len(json.dumps(block.input))
            elif isinstance(block, ToolResultBlock):
                if isinstance(block.content, str):
                    total_chars += len(block.content)
                else:
                    # list[TextBlock]
                    for tb in block.content:
                        total_chars += len(tb.text)
        return total_chars

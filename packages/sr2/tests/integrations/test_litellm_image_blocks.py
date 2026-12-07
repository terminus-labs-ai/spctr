"""spc-1149: ImageBlock rides user turns as OpenAI-style image_url parts.

A user message carrying image content parts serializes to a parts list
(``text`` + ``image_url`` with a ``data:`` URL), preserving block order;
text-only messages keep the plain string form; assistant messages never
emit image parts. The character token counter estimates from the encoded
payload, so the context guard sees the base64 bytes.
"""
from __future__ import annotations

from sr2.models import ImageBlock, Message, TextBlock
from sr2.integrations.litellm import LiteLLMCallable
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.protocols.llm import CompletionRequest

_PNG_B64 = "aGVsbG8="  # "hello" — payload content is irrelevant to the shape


def _image(media_type: str = "image/png", data: str = _PNG_B64) -> ImageBlock:
    return ImageBlock(media_type=media_type, data=data)


def _one_message_request(msg: Message) -> CompletionRequest:
    return CompletionRequest(messages=[msg], system=None, tools=None)


class TestBuildMessagesImageParts:
    def test_user_image_message_becomes_parts_list(self) -> None:
        client = LiteLLMCallable(model="openai/m")
        request_text = "what is this?"
        msg = Message(
            role="user",
            content=[TextBlock(text=request_text), _image()],
        )
        out = client._build_messages(_one_message_request(msg))

        assert len(out) == 1
        assert out[0]["role"] == "user"
        parts = out[0]["content"]
        assert isinstance(parts, list)
        assert parts[0] == {"type": "text", "text": request_text}
        assert parts[1]["type"] == "image_url"
        assert parts[1]["image_url"]["url"] == f"data:image/png;base64,{_PNG_B64}"

    def test_block_order_is_preserved(self) -> None:
        client = LiteLLMCallable(model="openai/m")
        msg = Message(
            role="user",
            content=[_image(), TextBlock(text="and this?"), _image(media_type="image/jpeg")],
        )
        out = client._build_messages(_one_message_request(msg))

        parts = out[0]["content"]
        assert [p["type"] for p in parts] == ["image_url", "text", "image_url"]
        assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert parts[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    def test_text_only_message_stays_a_string(self) -> None:
        client = LiteLLMCallable(model="openai/m")
        msg = Message(role="user", content=[TextBlock(text="plain")])
        out = client._build_messages(_one_message_request(msg))

        assert out[0]["content"] == "plain"

    def test_multiple_text_blocks_keep_separate_parts(self) -> None:
        client = LiteLLMCallable(model="openai/m")
        msg = Message(
            role="user",
            content=[TextBlock(text="a"), TextBlock(text="b"), _image()],
        )
        out = client._build_messages(_one_message_request(msg))

        parts = out[0]["content"]
        # Consecutive text blocks keep their positions as separate parts; no
        # text is dropped.
        assert [p["type"] for p in parts] == ["text", "text", "image_url"]
        assert parts[0]["text"] == "a" and parts[1]["text"] == "b"

    def test_assistant_message_never_emits_image_parts(self) -> None:
        client = LiteLLMCallable(model="openai/m")
        msg = Message(role="assistant", content=[TextBlock(text="reply"), _image()])
        out = client._build_messages(_one_message_request(msg))

        # Falls to the string branch — images are an inbound (user) concept.
        assert isinstance(out[0]["content"], str)


class TestImageTokenCounting:
    def test_image_block_counts_encoded_payload(self) -> None:
        counter = CharacterTokenCounter()
        assert counter.count([_image()]) == (len("image/png") + len(_PNG_B64)) // 4
        assert counter.count([_image()]) > counter.count([TextBlock(text="")])

    def test_empty_image_still_counts_media_type(self) -> None:
        counter = CharacterTokenCounter()
        assert counter.count([_image(data="")]) == len("image/png") // 4

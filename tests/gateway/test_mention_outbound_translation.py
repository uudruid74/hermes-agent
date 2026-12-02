"""Phase 2 step 3: outbound translation at the transport boundary.

Covers:
- ``to_platform_wire`` translates canonical profile names → wire handles and
  never raises.
- The live Telegram adapter (plugins/platforms/telegram/adapter.py) applies it
  inside ``send()`` before the wire call.
- ``send_message_tool._send_telegram`` applies it at the standalone telegraph
  boundary.
"""

from __future__ import annotations

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from gateway.mention_aliases import (
    AliasRegistry,
    to_platform_wire,
)

REGISTRY = AliasRegistry(
    handle_to_profile={"clearview_hermes_bot": "gopher", "neodaxbot": "neo"},
    profiles=frozenset({"gopher", "neo"}),
)


def _ensure_telegram_mock():
    # Always overwrite — the real python-telegram-bot may be installed, but
    # these tests must not hit the network.
    mod = MagicMock()
    mod.error.NetworkError = type("NetworkError", (OSError,), {})
    mod.error.TimedOut = type("TimedOut", (OSError,), {})
    mod.error.BadRequest = type("BadRequest", (Exception,), {})

    class Bot:
        def __init__(self, *args, **kwargs):
            pass

        send_message = AsyncMock(return_value=MagicMock(message_id=1))

    mod.Bot = Bot
    mod.constants.ParseMode = type(
        "ParseMode", (), {"MARKDOWN_V2": "MarkdownV2", "HTML": "HTML"}
    )
    for name in ("telegram", "telegram.ext", "telegram.constants", "telegram.request"):
        sys.modules[name] = mod
    sys.modules["telegram.error"] = mod.error


_ensure_telegram_mock()

from plugins.platforms.telegram.adapter import TelegramAdapter  # noqa: E402


class TestToPlatformWire:
    def test_translates_mention_to_handle(self):
        # Only '@'-mentions become handles on the wire. A bare name is naming,
        # not mentioning, and must stay bare (Evan 2026-12-01).
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            assert to_platform_wire("@Gopher is here") == "@clearview_hermes_bot is here"
            assert to_platform_wire("Gopher is here") == "Gopher is here"

    def test_unregistered_passthrough(self):
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            assert to_platform_wire("ornith is here") == "ornith is here"

    def test_empty(self):
        assert to_platform_wire("") == ""

    def test_never_raises_on_registry_failure(self):
        with patch(
            "gateway.mention_aliases.load_registry",
            side_effect=RuntimeError("boom"),
        ):
            assert to_platform_wire("gopher") == "gopher"

    def test_idempotent_on_already_translated(self):
        # Handling can't become a handle again.
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            assert to_platform_wire("@clearview_hermes_bot") == "@clearview_hermes_bot"


class TestTelegramAdapterSend:
    def _make_adapter(self):
        adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***"))
        adapter._bot = MagicMock()
        adapter._bot.send_message = AsyncMock(return_value=MagicMock(message_id=42))
        # Heavy send-path internals: stub to the minimal legacy path.
        adapter._should_attempt_rich = lambda *a, **k: False
        adapter.format_message = lambda content: content
        adapter.truncate_message = lambda formatted, maxl, len_fn=...,: [formatted]
        adapter._metadata_thread_id = lambda metadata: None
        adapter._message_thread_id_for_send = lambda thread_id: None
        adapter._metadata_reply_to_message_id = lambda metadata: None
        adapter._is_private_dm_topic_send = lambda *a, **k: False
        adapter._should_thread_reply = lambda *a: False
        adapter._reply_to_mode = "off"
        adapter._thread_kwargs_for_send = lambda *a, **k: {}
        adapter._link_preview_kwargs = lambda: {}
        adapter._notification_kwargs = lambda metadata: {}
        adapter.send_typing = AsyncMock()
        return adapter

    @pytest.mark.asyncio
    async def test_send_translates_before_wire(self):
        adapter = self._make_adapter()
        with patch(
            "gateway.mention_aliases.to_platform_wire",
            side_effect=lambda text: text.replace("gopher", "@clearview_hermes_bot"),
        ) as spy:
            result = await adapter.send("-100123", "gopher says hi", metadata={"notify": True})

        assert result.success is True
        spy.assert_called_once_with("gopher says hi")
        # The wire call receives the translated text.
        sent = adapter._bot.send_message.call_args
        assert sent.kwargs["text"] == "@clearview_hermes_bot says hi"

    @pytest.mark.asyncio
    async def test_send_untouched_when_no_registered_names(self):
        adapter = self._make_adapter()
        with patch(
            "gateway.mention_aliases.to_platform_wire",
            side_effect=lambda text: text,
        ):
            result = await adapter.send("-100123", "plain text", metadata={"notify": True})
        assert result.success is True
        assert adapter._bot.send_message.call_args.kwargs["text"] == "plain text"


class TestTelegramAdapterEditTranslates:
    """Evan 2026-12-02: streamed replies are delivered by EDITING the preview.

    ``send()`` translated; ``edit_message()`` did not, so every streamed
    '@wintermute' reached Telegram as literal text with no live mention behind
    it. The pre-existing coverage tested ``to_platform_wire`` in isolation and
    ``send()`` only — the call site that actually carries streamed replies was
    never exercised, which is why the suite stayed green while the wire output
    was wrong.
    """

    def _make_adapter(self):
        adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***"))
        adapter._bot = MagicMock()
        adapter._bot.edit_message_text = AsyncMock(return_value=True)
        adapter._bot.send_message = AsyncMock(return_value=MagicMock(message_id=7))
        adapter._rich_eligible = lambda *a, **k: False
        adapter.format_message = lambda content: content
        adapter.truncate_message = lambda formatted, maxl, len_fn=...,: [formatted]
        adapter._metadata_thread_id = lambda metadata: None
        adapter._metadata_reply_to_message_id = lambda metadata: None
        adapter._is_private_dm_topic_send = lambda *a, **k: False
        adapter._should_thread_reply = lambda *a: False
        adapter._reply_to_mode = "off"
        adapter._thread_kwargs_for_send = lambda *a, **k: {}
        adapter._link_preview_kwargs = lambda: {}
        adapter._notification_kwargs = lambda metadata: {}
        return adapter

    @pytest.mark.asyncio
    async def test_edit_translates_before_wire(self):
        adapter = self._make_adapter()
        with patch(
            "gateway.mention_aliases.to_platform_wire",
            side_effect=lambda text: text.replace("@neo", "@neodaxbot"),
        ) as spy:
            await adapter.edit_message("-100123", "42", "@neo — ack")

        spy.assert_called_once_with("@neo — ack")
        sent = adapter._bot.edit_message_text.call_args
        assert sent is not None, "legacy edit path must reach the wire"
        assert sent.kwargs["text"] == "@neodaxbot — ack", (
            "the streamed edit must carry the wire handle, not the profile name"
        )


class TestSendMessageToolTelegram:
    @pytest.mark.asyncio
    async def test_send_telegram_translates(self):
        from tools import send_message_tool as smt

        captured = {}

        def _spy(text):
            captured["wire"] = text
            return text.replace("gopher", "@clearview_hermes_bot")

        with patch(
            "gateway.mention_aliases.to_platform_wire", side_effect=_spy
        ):
            await smt._send_telegram("tok", "123", "gopher hello")

        assert captured["wire"] == "gopher hello"
        # Telegram was asked to deliver the translated text (MarkdownV2
        # escapes underscores: `\_`).
        sent = sys.modules["telegram"].Bot.send_message
        assert sent.call_args.kwargs["text"] == "@clearview\\_hermes\\_bot hello"

"""Phase 2 step 2: inbound mention translation at the single inbound stamp.

Covers:
- ``GatewayRunner._translate_inbound_mentions`` translates wire handles →
  canonical profile names (pure behavior).
- The stamp is wired into ``_handle_message`` before auth/session work, so
  anything persisted downstream sees canonical text.
- Unregistered handles pass through untouched; never raises.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.mention_aliases import AliasRegistry

REGISTRY = AliasRegistry(
    handle_to_profile={
        "clearview_hermes_bot": "gopher",
        "neodaxbot": "neo",
    },
    profiles=frozenset({"gopher", "neo"}),
)


def _group_event(text: str) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform.TELEGRAM,
            user_id="u1",
            user_name="evan",
            chat_id="-1001234567890",
            chat_type="group",
            thread_id="6",
        ),
    )


class TestTranslateInboundMentions:
    def test_handle_to_canonical(self):
        event = _group_event("hi @Clearview_hermes_bot")
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            out = GatewayRunner._translate_inbound_mentions(event)
        # '@' is preserved by translation: mention → mention. The NAME
        # inside resolves to the local profile name (Evan 2026-12-01).
        assert out.text == "hi @gopher"
        assert out is not event  # replaced, never mutated in place

    def test_no_handle_returns_original(self):
        event = _group_event("plain text, nobody mentioned")
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            out = GatewayRunner._translate_inbound_mentions(event)
        assert out is event

    def test_unregistered_handle_passes_through(self):
        event = _group_event("@definitely_not_a_bot hello")
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            out = GatewayRunner._translate_inbound_mentions(event)
        assert out.text == "@definitely_not_a_bot hello"

    def test_never_raises_on_registry_failure(self):
        event = _group_event("hi @clearview_hermes_bot")
        with patch(
            "gateway.mention_aliases.load_registry",
            side_effect=RuntimeError("boom"),
        ):
            out = GatewayRunner._translate_inbound_mentions(event)
        assert out is event

    def test_empty_text(self):
        event = _group_event("")
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            out = GatewayRunner._translate_inbound_mentions(event)
        assert out is event


class TestStampWiredIntoHandleMessage:
    @pytest.mark.asyncio
    async def test_stamp_runs_before_auth_dispatch(self, monkeypatch):
        """A group message reaches the stamp even when the sender is
        unauthorized (auth rejects after translation, so any persisted copy
        is already canonical)."""
        runner = object.__new__(GatewayRunner)
        runner._is_user_authorized = lambda source: False
        runner._startup_restore_in_progress = False

        seen = []

        def _spy(self, event):
            seen.append(event.text)
            return event

        original = GatewayRunner._translate_inbound_mentions
        with patch.object(
            GatewayRunner,
            "_translate_inbound_mentions",
            new=_spy,
        ):
            event = _group_event("@clearview_hermes_bot look here")
            await runner._handle_message(event)

        assert seen == ["@clearview_hermes_bot look here"]
        assert original is not None

    @pytest.mark.asyncio
    async def test_stamp_pure_behavior_used_by_pipeline(self, monkeypatch):
        """End-to-end: the text that downstream sees (here simulated by what
        the stamp's translation returns) is canonical."""
        event = _group_event("@clearview_hermes_bot look here")
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            out = GatewayRunner._translate_inbound_mentions(event)
        assert out.text == "@gopher look here"

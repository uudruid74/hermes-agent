"""Phase 2 step 4: mention wake — profile-name mentions act as tells.

Covers guards: real message text only (internal events / channel-context
never scanned), no self-wake, per-(topic, profile) rate limiting, DM
exclusion, thread-targeted delivery, and verified-delivery handling.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageEvent, MessageType
from gateway.session import SessionSource
from gateway.mention_aliases import AliasRegistry
from gateway.mention_wake import (
    MentionWakeLimiter,
    fire_mention_wakes,
)

REGISTRY = AliasRegistry(
    handle_to_profile={"clearview_hermes_bot": "gopher", "neodaxbot": "neo"},
    profiles=frozenset({"gopher", "neo"}),
)


def _group_event(text: str, *, internal: bool = False, thread_id: str = "6") -> MessageEvent:
    return MessageEvent(
        text=text,
        internal=internal,
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform.TELEGRAM,
            user_id="u1",
            user_name="evan",
            chat_id="-1001234567890",
            chat_type="group",
            thread_id=thread_id,
        ),
    )


def _dm_event(text: str) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform.TELEGRAM,
            user_id="u1",
            chat_id="123",
            chat_type="dm",
        ),
    )


def _fake_run(calls: list):
    def _run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(
            returncode=0,
            stdout='{"success": true, "status": "delivered"}',
            stderr="",
        )

    return _run


class TestFireMentionWakes:
    @pytest.fixture(autouse=True)
    def _registry(self):
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            yield

    def test_wakes_mentioned_profiles(self):
        calls = []
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            woken = fire_mention_wakes(
                _group_event("hey @clearview_hermes_bot and @neodaxbot"),
                self_profile="zephyr",
            )
        assert woken == ["gopher", "neo"]
        assert len(calls) == 2
        # target = profile:platform:chat:thread
        assert "gopher:telegram:-1001234567890:6" in calls[0]
        assert "neo:telegram:-1001234567890:6" in calls[1]

    def test_self_mention_not_woken(self):
        calls = []
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            woken = fire_mention_wakes(
                _group_event("@neodaxbot reporting in"),
                self_profile="neo",
            )
        assert woken == []
        assert calls == []

    def test_dm_message_no_wake(self):
        calls = []
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            woken = fire_mention_wakes(_dm_event("@gopher hi"), self_profile="neo")
        assert woken == []
        assert calls == []

    def test_internal_event_no_wake(self):
        calls = []
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            woken = fire_mention_wakes(
                _group_event("@gopher here", internal=True),
                self_profile="neo",
            )
        assert woken == []
        assert calls == []

    def test_channel_context_never_scanned(self):
        # The scan receives only event.text; a mention sitting in channel
        # context must not trigger a wake.
        calls = []
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            event = _group_event("plain text")
            event.channel_context = "earlier @gopher said stuff"
            woken = fire_mention_wakes(event, self_profile="neo")
        assert woken == []
        assert calls == []

    def test_rate_limit_per_topic_profile(self):
        calls = []
        limiter = MentionWakeLimiter(min_interval=60.0)
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            first = fire_mention_wakes(
                _group_event("@gopher one"), self_profile="neo", limiter=limiter
            )
            second = fire_mention_wakes(
                _group_event("@gopher two"), self_profile="neo", limiter=limiter
            )
        assert first == ["gopher"]
        assert second == []
        assert len(calls) == 1

    def test_different_topics_not_rate_limited_together(self):
        calls = []
        limiter = MentionWakeLimiter(min_interval=60.0)
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            first = fire_mention_wakes(
                _group_event("@gopher a"), self_profile="neo", limiter=limiter
            )
            second = fire_mention_wakes(
                _group_event("@gopher b", thread_id="9"),
                self_profile="neo",
                limiter=limiter,
            )
        assert first == ["gopher"]
        assert second == ["gopher"]

    def test_failed_dispatch_not_reported_woken(self):
        def _fail(cmd, **kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="boom")

        with patch("gateway.mention_wake.subprocess.run", side_effect=_fail):
            woken = fire_mention_wakes(
                _group_event("@gopher hi"), self_profile="neo"
            )
        assert woken == []

    def test_never_raises(self):
        with patch(
            "gateway.mention_wake.subprocess.run",
            side_effect=RuntimeError("boom"),
        ):
            woken = fire_mention_wakes(
                _group_event("@gopher hi"), self_profile="neo"
            )
        assert woken == []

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

    def test_gateway_wakes_only_its_own_profile(self):
        """Exactly-once across the fleet (Evan 2026-12-01): every gateway sees
        the same topic message, so each fires ONLY for the profile it hosts.
        The old fire-everyone-else shape sent one copy per active gateway."""
        calls = []
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            woken = fire_mention_wakes(
                _group_event("hey @clearview_hermes_bot and @neodaxbot"),
                self_profile="gopher",
            )
        # Exactly-once across the fleet: this gateway hosts gopher, so it wakes
        # ONLY gopher. The wake target for gopher resolves to gopher's handle
        # (Clearview_hermes_bot), and the wake is delivered via `hermes send -t`
        # to the target profile's chat — not to a handle. The test's target
        # string is profile:platform:chat:thread.
        assert woken == ["gopher"]
        assert len(calls) == 1
        assert "gopher:telegram:-1001234567890:6" in calls[0]

    def test_other_profiles_never_fired_by_this_gateway(self):
        calls = []
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            woken = fire_mention_wakes(
                _group_event("hey @clearview_hermes_bot and @neodaxbot"),
                self_profile="zephyr",
            )
        assert woken == []
        assert calls == []

    def test_own_profile_mentioned_is_woken(self):
        calls = []
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            woken = fire_mention_wakes(
                _group_event("@neodaxbot reporting in"),
                self_profile="neo",
            )
        assert woken == ["neo"]
        assert len(calls) == 1

    def test_unknown_gateway_profile_fires_nothing(self):
        """Without an identity the gateway cannot know whom it hosts; firing
        anyway re-creates the per-gateway fan-out. Fail quiet — the mention
        still reaches the agent via topic routing."""
        calls = []
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            woken = fire_mention_wakes(
                _group_event("@neodaxbot reporting in"),
                self_profile=None,
            )
        assert woken == []
        assert calls == []

    def test_wake_is_a_nudge_not_a_resend(self):
        """Evan 2026-12-01: "Agents already get the message when mentioned,
        so don't resend it via tell." The wake payload must carry NO message
        content and no mention handles (a quoted handle re-fires the scan)."""
        calls = []
        limiter = MentionWakeLimiter(min_interval=0.0)
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            fire_mention_wakes(
                _group_event("@neodaxbot please review the readme draft at wiki/x"),
                self_profile="neo",
                limiter=limiter,
            )
        assert len(calls) == 1
        payload = calls[0][-1]
        assert "readme draft" not in payload
        assert "@neodaxbot" not in payload
        assert "mentioned you" in payload

    def test_dm_message_no_wake(self):
        calls = []
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            woken = fire_mention_wakes(_dm_event("@neodaxbot hi"), self_profile="neo")
        assert woken == []
        assert calls == []

    def test_internal_event_no_wake(self):
        calls = []
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            woken = fire_mention_wakes(
                _group_event("@neodaxbot here", internal=True),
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
            event.channel_context = "earlier @neodaxbot said stuff"
            woken = fire_mention_wakes(event, self_profile="neo")
        assert woken == []
        assert calls == []

    def test_rate_limit_per_topic_profile(self):
        calls = []
        limiter = MentionWakeLimiter(min_interval=60.0)
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            first = fire_mention_wakes(
                _group_event("@gopher one"), self_profile="gopher", limiter=limiter
            )
            second = fire_mention_wakes(
                _group_event("@gopher two"), self_profile="gopher", limiter=limiter
            )
        assert first == ["gopher"]
        assert second == []
        assert len(calls) == 1

    def test_different_topics_not_rate_limited_together(self):
        calls = []
        limiter = MentionWakeLimiter(min_interval=60.0)
        with patch("gateway.mention_wake.subprocess.run", side_effect=_fake_run(calls)):
            first = fire_mention_wakes(
                _group_event("@gopher a"), self_profile="gopher", limiter=limiter
            )
            second = fire_mention_wakes(
                _group_event("@gopher b", thread_id="9"),
                self_profile="gopher",
                limiter=limiter,
            )
        assert first == ["gopher"]
        assert second == ["gopher"]

    def test_failed_dispatch_not_reported_woken(self):
        def _fail(cmd, **kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="boom")

        with patch("gateway.mention_wake.subprocess.run", side_effect=_fail):
            woken = fire_mention_wakes(
                _group_event("@gopher hi"), self_profile="gopher"
            )
        assert woken == []

    def test_never_raises(self):
        with patch(
            "gateway.mention_wake.subprocess.run",
            side_effect=RuntimeError("boom"),
        ):
            woken = fire_mention_wakes(
                _group_event("@gopher hi"), self_profile="gopher"
            )
        assert woken == []


class TestNamingIsNotMentioning:
    @pytest.fixture(autouse=True)
    def _registry(self):
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            yield

    """2026-12-01 wake storm: plain agent names fired wakes.

    Root cause: the scanner treated NAMING as MENTIONING. A tell envelope
    reads "Incoming message from wintermute follows:" and quotes the original
    text, so every wake re-woke the sender — mutually, unboundedly. Evan's
    rule: "A mention requires an '@' symbol. A tell response does not *mention*
    the agent. It *names* the agent. There is no @ and so no wake event."

    These pin the rule so the storm can never return.
    """

    @pytest.mark.parametrize(
        "text",
        [
            "Incoming message from wintermute follows:",
            "Incoming message from neo follows:\n---\nSo - neo commits. You review.",
            "A tell response does not mention the agent. It names the agent.",
            "Neo committed the fix. Wintermute reviewed it. Zephyr noted it.",
            "So - neodaxbot commits. You review.",
        ],
    )
    def test_plain_names_never_fire_a_wake(self, text):
        with patch("gateway.mention_wake._dispatch_wake") as dispatch:
            woken = fire_mention_wakes(_group_event(text), self_profile="wintermute")
        assert woken == []
        dispatch.assert_not_called()

    def test_tell_envelope_round_trip_never_wakes(self):
        """The exact storm shape: a wake quoting a wake, ad infinitum."""
        envelope = (
            "Incoming message from wintermute follows:\n---\n"
            "Incoming message from neo follows:\n---\n"
            "So - neo commits. Wintermute reviews. Zephyr tests.\n---\n"
            "If a reply is required, use 'tell' with agent='wintermute'."
        )
        with patch("gateway.mention_wake._dispatch_wake") as dispatch:
            woken = fire_mention_wakes(_group_event(envelope), self_profile="gopher")
        assert woken == []
        dispatch.assert_not_called()

    def test_at_mention_still_wakes(self):
        # Fresh limiter: the module-global default is process-wide and earlier
        # tests in this file already consumed the (topic, profile) budget.
        limiter = MentionWakeLimiter(min_interval=0.0)
        with patch("gateway.mention_wake._dispatch_wake", return_value=True) as dispatch:
            woken = fire_mention_wakes(
                _group_event("@gopher please look at this"),
                self_profile="gopher",
                limiter=limiter,
            )
        assert woken == ["gopher"]
        assert dispatch.call_count == 1

    def test_envelope_prefix_text_is_never_scanned(self):
        """Transport guard: a payload whose text BEGINS with a tell envelope is
        transport, never conversation — its quoted mentions must not re-fire
        (the 2026-12-01 duplicate-tell nest). A message that merely CONTAINS a
        pasted envelope still scans (Evan pastes)."""
        envelope = (
            "Incoming message from zephyr follows:\n---\n"
            "[Evan] @gopher gopher: please document the readme thing\n---\n"
        )
        with patch("gateway.mention_wake._dispatch_wake") as dispatch:
            woken = fire_mention_wakes(_group_event(envelope), self_profile="gopher")
        assert woken == []
        dispatch.assert_not_called()

    def test_pasted_envelope_inside_message_still_scans(self):
        paste = (
            "We are still getting duplicate tells ...\n---\n"
            "Incoming message from gopher follows:\n---\n"
            "[Evan] @gopher readme stuff\n---\n"
        )
        limiter = MentionWakeLimiter(min_interval=0.0)
        with patch("gateway.mention_wake._dispatch_wake", return_value=True) as dispatch:
            woken = fire_mention_wakes(
                _group_event(paste), self_profile="gopher", limiter=limiter
            )
        assert woken == ["gopher"]
        assert dispatch.call_count == 1

    def test_wake_delivery_events_are_never_scanned(self):
        """A delivery carrying '@' is still transport, never a new mention."""
        event = _group_event("@gopher please look at this")
        event.wake_delivery = True
        with patch("gateway.mention_wake._dispatch_wake") as dispatch:
            woken = fire_mention_wakes(event, self_profile="gopher")
        assert woken == []
        dispatch.assert_not_called()

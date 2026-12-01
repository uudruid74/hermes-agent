"""Phase 2 step 7: H7 visible-copy suppression for same-topic non-DM wakes."""

from __future__ import annotations

import pytest

from hermes_cli.send_cmd import _same_topic_wake


@pytest.fixture
def topic_env(monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "-1001234567890")
    monkeypatch.setenv("HERMES_SESSION_THREAD_ID", "6")


class TestSameTopicWake:
    def test_same_topic_group_returns_true(self, topic_env):
        assert _same_topic_wake("gopher:telegram:-1001234567890:6") is True

    def test_different_thread_returns_false(self, topic_env):
        assert _same_topic_wake("gopher:telegram:-1001234567890:9") is False

    def test_different_chat_returns_false(self, topic_env):
        assert _same_topic_wake("gopher:telegram:-1009999999999:6") is False

    def test_dm_target_returns_false(self, topic_env):
        # Tell to a DM (no leading '-') must keep its visible copy.
        assert _same_topic_wake("gopher:telegram:8900123006") is False

    def test_no_origin_env_returns_false(self, monkeypatch):
        monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
        monkeypatch.delenv("HERMES_SESSION_CHAT_ID", raising=False)
        monkeypatch.delenv("HERMES_SESSION_THREAD_ID", raising=False)
        assert _same_topic_wake("gopher:telegram:-1001234567890:6") is False

    def test_no_thread_origin_and_target_returns_true(self, monkeypatch):
        monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
        monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "-1001234567890")
        monkeypatch.delenv("HERMES_SESSION_THREAD_ID", raising=False)
        assert _same_topic_wake("gopher:telegram:-1001234567890") is True

    def test_bare_profile_target_returns_false(self, topic_env):
        assert _same_topic_wake("gopher") is False

    def test_channel_wide_same_chat(self, monkeypatch):
        monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
        monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "-1001234567890")
        monkeypatch.delenv("HERMES_SESSION_THREAD_ID", raising=False)
        assert _same_topic_wake("gopher:telegram:-1001234567890") is True

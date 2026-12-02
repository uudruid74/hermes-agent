"""Phase 2 step 6: listen completion on on_processing_complete + deadline."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageEvent, MessageType
from gateway.session import SessionSource
from gateway.listen import LISTEN_QUIET_SECONDS, ListenStore, maybe_process_complete


@pytest.fixture
def store(tmp_path):
    return ListenStore(db_path=str(tmp_path / "listen.db"))


def _source(profile="neo", chat_type="group", thread_id="6"):
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        user_name="evan",
        chat_id="-1001234567890",
        chat_type=chat_type,
        thread_id=thread_id,
        profile=profile,
    )


def _event(profile="neo", internal=False, chat_type="group"):
    return MessageEvent(
        text="reply",
        internal=internal,
        message_type=MessageType.TEXT,
        source=_source(profile=profile, chat_type=chat_type),
    )


def _start(store, *, expected=("gopher", "zephyr"), deadline=10**12):
    return store.start(
        board_slug="default",
        topic_key="telegram:-1001234567890:6",
        aic="neo",
        expected=list(expected),
        deadline=deadline,
    )


class TestListenStore:
    def test_start_creates_active_row(self, store):
        lid = _start(store)
        rows = store.active_for_topic("telegram:-1001234567890:6")
        assert len(rows) == 1
        assert rows[0]["listen_id"] == lid
        assert rows[0]["status"] == "active"
        assert rows[0]["aic"] == "neo"

    def test_mark_reply_partial(self, store):
        _start(store)
        assert store.mark_reply("telegram:-1001234567890:6", "gopher") is None
        rows = store.active_for_topic("telegram:-1001234567890:6")
        assert len(rows) == 1  # still active

    def test_mark_reply_completes_and_finalizes(self, store):
        """Quiescence law (Evan 2026-12-02): all replies + silence finalizes.

        The last mark opens the quiet window instead of closing the listen
        inline, because an agent mid-turn can end one message and keep
        working. The sweeper finalizes once the window elapses undisturbed.
        """
        _start(store)
        with patch("gateway.listen._wake_aic_for_completion") as wake:
            completed = store.mark_reply("telegram:-1001234567890:6", "gopher")
            assert completed is None
            completed = store.mark_reply("telegram:-1001234567890:6", "zephyr")
            assert completed is None, "all-replied must still wait for silence"
            assert len(store.active_for_topic("telegram:-1001234567890:6")) == 1
            assert store.finalize_quiet(now=int(time.time())) == [], "window open"
            done = store.finalize_quiet(now=int(time.time()) + LISTEN_QUIET_SECONDS + 5)
        assert done, "sweeper must finalize once the quiet window elapses"
        assert store.active_for_topic("telegram:-1001234567890:6") == []
        wake.assert_called_once()
        assert wake.call_args.kwargs["expired"] is False

    def test_unexpected_profile_not_counted(self, store):
        _start(store)
        store.mark_reply("telegram:-1001234567890:6", "wintermute")
        rows = store.active_for_topic("telegram:-1001234567890:6")
        assert len(rows) == 1

    def test_finalize_expired(self, store):
        lid = _start(store, deadline=1)
        with patch("gateway.listen._wake_aic_for_completion") as wake:
            done = store.finalize_expired(now=2)
        assert done == [lid]
        assert store.active_for_topic("telegram:-1001234567890:6") == []
        assert wake.call_args.kwargs["expired"] is True

    def test_no_expired_noop(self, store):
        _start(store, deadline=10**12)
        assert store.finalize_expired(now=5) == []


class TestMaybeProcessComplete:
    def test_noop_on_internal(self, store):
        with patch("gateway.listen.ListenStore", return_value=store) as cls_:
            assert maybe_process_complete(_event(internal=True), profile="gopher") is None
        cls_.assert_not_called()

    def test_noop_on_dm(self, store):
        with patch("gateway.listen.ListenStore", return_value=store):
            assert maybe_process_complete(_event(chat_type="dm"), profile="gopher") is None

    def test_marks_reply_for_completing_profile(self, store):
        _start(store)
        with patch("gateway.listen.ListenStore", return_value=store):
            got = maybe_process_complete(_event(profile="gopher"), profile="gopher")
        assert got is None  # still waiting on zephyr
        with patch("gateway.listen.ListenStore", return_value=store):
            got = maybe_process_complete(_event(profile="zephyr"), profile="zephyr")
        # All expected replied — but the listen holds for the quiet window so a
        # still-processing agent can never be cut off (Evan 2026-12-02).
        assert got is None
        row = store.active_for_topic("telegram:-1001234567890:6")[0]
        assert json.loads(row["replies"]) == {"gopher": 1, "zephyr": 1}

    def test_single_agent_listen_completes_inline(self, store):
        """A one-agent listen has no one left to wait for: the mark is silence."""
        _start(store, expected=("gopher",))
        with patch("gateway.listen._wake_aic_for_completion"):
            got = store.mark_reply("telegram:-1001234567890:6", "gopher")
        assert got is not None

    def test_straggler_activity_restarts_quiet_window(self, store):
        """A second message from an expected agent must reopen the window."""
        _start(store)
        with patch("gateway.listen._wake_aic_for_completion"):
            store.mark_reply("telegram:-1001234567890:6", "gopher")
            store.mark_reply("telegram:-1001234567890:6", "zephyr")
            first = int(store.active_for_topic("telegram:-1001234567890:6")[0]["quiet_until"])
        # 10s later the straggler speaks again — a deterministic clock, since
        # a same-second mark cannot show the extension.
        with patch("gateway.listen.time.time", return_value=float(first - LISTEN_QUIET_SECONDS + 10)):
            with patch("gateway.listen._wake_aic_for_completion"):
                store.mark_reply("telegram:-1001234567890:6", "gopher")  # straggler
        second = int(store.active_for_topic("telegram:-1001234567890:6")[0]["quiet_until"])
        assert second == first + 10, "activity must push the window forward"
        assert store.finalize_quiet(now=first + 1) == [], "window restarted"

    def test_never_raises(self, store):
        event = _event()
        with patch("gateway.listen.ListenStore", side_effect=RuntimeError("boom")):
            assert maybe_process_complete(event, profile="gopher") is None


class TestProductionCallShape:
    """t_0d75958f: production calls `maybe_process_complete` with the
    adapter's own `_served_profile`, not the event source's profile
    (which is None on single-profile gateways)."""

    def test_hook_no_profile_kwarg_source_profile_none_marks_reply(self, store):
        """The production path (no profile kwarg, source.profile=None) must
        still mark the reply — the profile comes from the adapter identity."""
        lid = store.start(
            board_slug="default",
            topic_key="telegram:-1001234567890:6",
            aic="neo",
            expected=["gopher", "zephyr"],
            deadline=10**12,
        )
        assert lid
        # Build a source with profile=None — single-profile gateway shape.
        event = _event(profile=None)
        with patch("gateway.listen.ListenStore", return_value=store), patch(
            "gateway.listen._wake_aic_for_completion"
        ):
            # Production shape: adapter self-identity passes the profile.
            got = maybe_process_complete(event, profile="gopher")
        assert got is None  # still waiting on zephyr
        rows = store.active_for_topic("telegram:-1001234567890:6")
        assert json.loads(rows[0]["replies"]) == {"gopher": 1, "zephyr": 0}

    def test_source_profile_none_without_adapter_identity_does_not_mark(self, store):
        """The masked defect: if no profile is passed AND source.profile is
        None, no reply is marked (this is the pre-fix production shape)."""
        _start(store)
        event = _event(profile=None)
        with patch("gateway.listen.ListenStore", return_value=store):
            got = maybe_process_complete(event)
        assert got is None
        rows = store.active_for_topic("telegram:-1001234567890:6")
        assert json.loads(rows[0]["replies"]) == {"gopher": 0, "zephyr": 0}


class TestAdapterHookProfileInjection:
    """t_0d75958f: the adapter hook must pass _served_profile, so the
    production call shape (no kwarg, source.profile=None) marks replies."""

    @pytest.mark.asyncio
    async def test_run_processing_hook_passes_served_profile(self, store, tmp_path):
        from gateway.config import PlatformConfig
        from gateway.platforms.base import BasePlatformAdapter, Platform

        class StubAdapter(BasePlatformAdapter):
            async def connect(self): ...
            async def disconnect(self): ...
            async def send(self, *a, **k): ...
            async def get_chat_info(self, *a, **k): ...

        adapter = StubAdapter(
            PlatformConfig(enabled=True, token="x"), Platform.TELEGRAM
        )
        adapter._served_profile = "gopher"
        adapter._reactions_enabled = False
        adapter._OK_EMOJI = None

        _start(store)
        event = _event(profile=None)
        with patch("gateway.listen.ListenStore", return_value=store), patch(
            "gateway.listen._wake_aic_for_completion"
        ):
            await adapter._run_processing_hook(
                "on_processing_complete", event, "outcome"
            )
        rows = store.active_for_topic("telegram:-1001234567890:6")
        assert json.loads(rows[0]["replies"]) == {"gopher": 1, "zephyr": 0}


class TestStaleTurnFreshness:
    """Evan 2026-12-02: "It saw his previous turn end and triggered."

    on_processing_complete fires for any turn ending in the topic. A turn that
    was already running when the listen started cannot be a reply to it.
    """

    def test_stale_latest_message_is_not_a_reply(self, store, monkeypatch):
        from gateway import listen as ls

        _start(store)
        lid_rows = store.active_for_topic("telegram:-1001234567890:6")
        created = int(lid_rows[0]["created_at"])
        # ornith's last assistant message predates the listen by 60s
        monkeypatch.setattr(ls, "_latest_reply",
                            lambda prof, key: ("earlier work", float(created - 60)))
        with patch("gateway.listen.ListenStore", return_value=store):
            with patch("gateway.listen._wake_aic_for_reply") as wake:
                got = ls.maybe_process_complete(_event(profile="gopher"), profile="gopher")
        assert got is None
        wake.assert_not_called()
        row = store.active_for_topic("telegram:-1001234567890:6")[0]
        assert json.loads(row["replies"]) == {"gopher": 0, "zephyr": 0}

    def test_fresh_latest_message_counts(self, store, monkeypatch):
        from gateway import listen as ls

        _start(store, expected=("gopher",))
        created = int(store.active_for_topic("telegram:-1001234567890:6")[0]["created_at"])
        monkeypatch.setattr(ls, "_latest_reply",
                            lambda prof, key: ("fresh reply", float(created + 5)))
        with patch("gateway.listen.ListenStore", return_value=store):
            with patch("gateway.listen._wake_aic_for_reply") as wake:
                got = ls.maybe_process_complete(_event(profile="gopher"), profile="gopher")
        assert got is not None
        wake.assert_called_once()

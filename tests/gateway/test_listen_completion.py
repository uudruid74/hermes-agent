"""Phase 2 step 6: listen completion on on_processing_complete + deadline."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageEvent, MessageType
from gateway.session import SessionSource
from gateway.listen import ListenStore, maybe_process_complete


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
        _start(store)
        with patch("gateway.listen._wake_aic_for_completion") as wake:
            completed = store.mark_reply("telegram:-1001234567890:6", "gopher")
            assert completed is None
            completed = store.mark_reply("telegram:-1001234567890:6", "zephyr")
        assert completed is not None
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
        assert got is not None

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

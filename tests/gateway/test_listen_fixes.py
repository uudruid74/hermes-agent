"""Phase 2 review-fix coverage (commit 6f0d9fe544, Zephyr findings 2–3).

Finding 1 (listen row creation) lives in tests/tools/test_listen_command.py.
This file covers:
- finding 2: the deadline sweeper ``finalize_expired_forever()`` — an expired
  listen finalizes exactly once with its "Listen complete" AIC wake; several
  listens expiring at different times are all handled;
- finding 3: per-message AIC wakes (Evan H6) from ``maybe_process_complete()``
  — an expected agent gets exactly one small wake per message, the AIC's own
  turns never wake, and non-expected profiles never wake.
"""

from __future__ import annotations

import asyncio
import time
import time as _real_time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import Platform
from gateway.listen import (
    ListenStore,
    _wake_aic_for_completion,
    finalize_expired_forever,
    maybe_process_complete,
)
from gateway.platforms.base import MessageEvent, MessageType
from gateway.session import SessionSource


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


def _run_sweeper(store, *, ticks, clock):
    """Drive ``finalize_expired_forever`` for ``ticks`` sleep iterations.

    A fake clock controls ``time.time()`` (advancing 60s per iteration to
    match the sweep interval); after ``ticks`` iterations the fake sleep
    raises CancelledError (which the sweeper re-raises) to end the loop.
    """
    sleeps = {"n": 0}

    async def fake_sleep(_s):
        sleeps["n"] += 1
        clock["t"] += 60
        if sleeps["n"] >= ticks:
            raise asyncio.CancelledError()

    async def main():
        await finalize_expired_forever(interval_s=60.0)

    original_time = _real_time.time
    try:
        _real_time.time = lambda: clock["t"]
        # ``finalize_expired_forever`` imports asyncio inside the function, so
        # the module-level patch target is the global asyncio.sleep.
        with patch("asyncio.sleep", fake_sleep), patch(
            "gateway.listen.ListenStore", return_value=store
        ):
            try:
                asyncio.run(main())
            except asyncio.CancelledError:
                pass
    finally:
        _real_time.time = original_time


class TestSweeperDeadlineExpiry:
    def test_expired_finalizes_exactly_once_with_wake(self, store):
        lid = _start(store, deadline=100)
        future = _start(store, deadline=10**12)  # future listen must survive
        with patch("gateway.listen._wake_aic_for_completion") as wake:
            _run_sweeper(store, ticks=3, clock={"t": 200})
        # Exactly one completion wake, expired=True, and only for the expired row.
        assert wake.call_count == 1
        assert wake.call_args.kwargs["expired"] is True
        assert wake.call_args.args[0]["listen_id"] == lid
        active = store.active_for_topic("telegram:-1001234567890:6")
        assert [r["listen_id"] for r in active] == [future]

    def test_multiple_expiring_at_different_times_all_finalized(self, store):
        l1 = _start(store, deadline=100)  # expires at first sweep (t=120)
        l2 = _start(store, deadline=300)  # expires at t=300 sweep
        l3 = _start(store, deadline=10**12)  # never expires in window
        with patch("gateway.listen._wake_aic_for_completion") as wake:
            _run_sweeper(store, ticks=6, clock={"t": 60})
        woken = [c.args[0]["listen_id"] for c in wake.call_args_list]
        assert sorted(woken) == sorted([l1, l2])
        assert all(c.kwargs["expired"] for c in wake.call_args_list)
        assert l3 not in woken
        active = store.active_for_topic("telegram:-1001234567890:6")
        assert [r["listen_id"] for r in active] == [l3]

    def test_no_expired_no_op(self, store):
        _start(store, deadline=10**12)
        with patch("gateway.listen._wake_aic_for_completion") as wake:
            _run_sweeper(store, ticks=2, clock={"t": 1000})
        wake.assert_not_called()
        assert len(store.active_for_topic("telegram:-1001234567890:6")) == 1

    def test_completion_wake_message_shape(self, store):
        _start(store)
        row = store.active_for_topic("telegram:-1001234567890:6")[0]
        captured = {}

        class _Result:
            returncode = 0
            stdout = "{}"
            stderr = ""

        def fake_run(*args, **kwargs):
            captured["cmd"] = args[0]
            return _Result()

        with patch("gateway.listen.subprocess.run", side_effect=fake_run):
            _wake_aic_for_completion(row, expired=False)
        cmd = captured["cmd"]
        assert cmd[0] == "hermes"
        assert cmd[1:3] == ["send", "-t"]
        assert cmd[3].startswith("neo:telegram:-1001234567890:6")
        msg = cmd[-1]
        assert "Listen complete." in msg
        assert "All mentioned agents replied." in msg
        assert "Participants: gopher, zephyr" in msg


class TestPerMessageWake:
    def test_expected_agent_wakes_aic_once_per_message(self, store):
        _start(store)  # aic=neo, expected=[gopher, zephyr]
        wakes = []
        with patch("gateway.listen.ListenStore", return_value=store), patch(
            "gateway.listen._latest_reply",
            return_value=("hello world", time.time() + 10),
        ), patch(
            "gateway.listen._send_wake",
            side_effect=lambda tk, aic, msg: wakes.append((tk, aic, msg)) or True,
        ):
            got = maybe_process_complete(_event(profile="gopher"), profile="gopher")
        assert got is None  # still waiting on zephyr
        assert len(wakes) == 1
        tk, aic, msg = wakes[0]
        assert tk == "telegram:-1001234567890:6"
        assert aic == "neo"
        assert msg.startswith("gopher replied to topic:")
        assert "hello world" in msg
        assert "No action required" in msg

    def test_one_small_wake_per_message(self, store):
        _start(store)
        with patch("gateway.listen.ListenStore", return_value=store), patch(
            "gateway.listen._latest_reply", return_value=("hi", time.time() + 10)
        ), patch("gateway.listen._send_wake", return_value=True) as wake:
            maybe_process_complete(_event(profile="gopher"), profile="gopher")
            maybe_process_complete(_event(profile="gopher"), profile="gopher")
        assert wake.call_count == 2
        for _, _, msg in [c.args for c in wake.call_args_list]:
            assert len(msg) < 500  # small per-message wake, not a digest

    def test_aic_own_turn_never_wakes(self, store):
        _start(store)  # aic=neo
        with patch("gateway.listen.ListenStore", return_value=store), patch(
            "gateway.listen._latest_reply", return_value=("x", time.time() + 10)
        ), patch("gateway.listen._send_wake") as wake:
            maybe_process_complete(_event(profile="neo"), profile="neo")
        wake.assert_not_called()

    def test_unexpected_profile_never_wakes(self, store):
        _start(store)
        with patch("gateway.listen.ListenStore", return_value=store), patch(
            "gateway.listen._latest_reply", return_value=("x", time.time() + 10)
        ), patch("gateway.listen._send_wake") as wake:
            maybe_process_complete(_event(profile="wintermute"), profile="wintermute")
        wake.assert_not_called()

    def test_reply_wake_falls_back_when_no_text(self, store):
        _start(store)
        wakes = []
        with patch("gateway.listen.ListenStore", return_value=store), patch(
            "gateway.listen._latest_reply", return_value=("", time.time() + 10)
        ), patch(
            "gateway.listen._send_wake",
            side_effect=lambda tk, aic, msg: wakes.append(msg) or True,
        ):
            maybe_process_complete(_event(profile="gopher"), profile="gopher")
        assert "(reply posted in the topic)" in wakes[0]


class TestNoVisibleCopy:
    """Evan 2026-12-02: the listen reply wake must not post a copy to the topic.

    The wake body IS the agent's reply, already visible in the thread — the
    copy was the "[wintermute] neo replied to topic: …" duplicate. Same law as
    mention wakes (commit 0bf5bbd26); tells keep their copy because their body
    is a tool call the user cannot see anywhere.
    """

    def test_send_wake_declares_skip_copy(self, monkeypatch):
        import subprocess

        from gateway import listen as ls

        seen = {}

        def fake_run(cmd, **kwargs):
            seen["cmd"] = cmd
            seen["env"] = kwargs.get("env") or {}
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        monkeypatch.setattr(ls, "_wake_target", lambda aic, source: "neo:telegram:1:6")
        ok = ls._send_wake("telegram:1:6", "neo", "neo replied to topic:\n---\nhi\n---\nprompt")
        assert ok is True
        assert seen["env"].get("HERMES_SEND_SKIP_COPY") == "1"
        assert seen["cmd"][:3] == ["hermes", "send", "-t"]

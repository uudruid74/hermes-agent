"""Kanban worker-session wake binding — t_6a22e29b.

Notifications target the worker's real CLI session (cli:<session_id>) when
the task has a live bound session, instead of the chat-DM bridge wake. With
no bound session the configured notification routing is unchanged.
"""

import json
from types import SimpleNamespace

import pytest

from hermes_cli import kanban
from hermes_state import SessionDB


def _identity(session_id=""):
    """A full _acting_session_identity() result with the given session."""
    return {
        "HERMES_SESSION_ID": session_id,
        "HERMES_SESSION_PLATFORM": "",
        "HERMES_SESSION_CHAT_ID": "",
        "HERMES_SESSION_THREAD_ID": "",
        "HERMES_SESSION_PROFILE": "",
    }


@pytest.fixture()
def worker_home(tmp_path, monkeypatch):
    home = tmp_path / "neo"
    home.mkdir()

    import hermes_cli.profiles

    monkeypatch.setattr(hermes_cli.profiles, "get_profile_dir", lambda _name: home)
    monkeypatch.setattr(kanban, "_acting_session_identity", lambda: _identity(""))
    return home


def _bind_session(home, session_id, task_id):
    db = SessionDB(db_path=home / "state.db")
    db.create_session(session_id, source="kanban")
    db.set_session_task_id(session_id, task_id)
    db.close()


def _drain(home, session_id):
    db = SessionDB(db_path=home / "state.db")
    notices = db.drain_session_notices(session_id)
    db.close()
    return notices


def test_worker_wake_targets_bound_session(worker_home, monkeypatch):
    _bind_session(worker_home, "worker-sess-1", "t_task")
    monkeypatch.setattr(kanban, "_signal_cli_wake", lambda _db, _sid: True)
    task = SimpleNamespace(id="t_task", assignee="neo")

    woken = kanban._wake_task_worker_session(
        task, json.dumps({"source": "kanban", "task_id": "t_task"}), "commented"
    )

    assert woken == "worker-sess-1"
    notices = _drain(worker_home, "worker-sess-1")
    assert len(notices) == 1
    assert "t_task" in notices[0]["text"]


def test_worker_wake_without_binding_falls_back(worker_home):
    task = SimpleNamespace(id="t_task", assignee="neo")
    assert kanban._wake_task_worker_session(task, "{}", "commented") is None


def test_worker_wake_suppresses_self_echo(worker_home, monkeypatch):
    _bind_session(worker_home, "worker-sess-1", "t_task")
    monkeypatch.setattr(
        kanban, "_acting_session_identity", lambda: _identity("worker-sess-1")
    )
    task = SimpleNamespace(id="t_task", assignee="neo")

    assert kanban._wake_task_worker_session(task, "{}", "commented") is None
    assert _drain(worker_home, "worker-sess-1") == []


def test_worker_wake_queued_but_unsignalled_is_not_a_wake(worker_home, monkeypatch):
    """Acceptance (bug 2026-12-02): queued=True + woken=False is NOT a wake —
    the function must return None so the caller continues to the creator wake."""
    _bind_session(worker_home, "worker-sess-1", "t_task")
    monkeypatch.setattr(kanban, "_signal_cli_wake", lambda _db, _sid: False)
    task = SimpleNamespace(id="t_task", assignee="neo")

    assert kanban._wake_task_worker_session(task, "{}", "done") is None


def test_worker_wake_never_queued_into_acting_session_bg_lane(
    worker_home, monkeypatch
):
    """Acceptance: ContextVar UNSET (bg lane) + the task's session binding (with
    a :sub-lane suffix) points at the worker session -> self-echo suppressed,
    nothing queued, no wake."""
    _bind_session(worker_home, "worker-sess-1", "t_task")
    monkeypatch.setattr(kanban, "_acting_session_identity", lambda: _identity(""))
    task = SimpleNamespace(
        id="t_task", assignee="neo", session_id="worker-sess-1:bg-review"
    )

    assert kanban._wake_task_worker_session(task, "{}", "done") is None
    assert _drain(worker_home, "worker-sess-1") == []


def test_notify_live_worker_session_distinct_creator_still_wakes_creator(
    worker_home, monkeypatch
):
    """Acceptance: completion where a live unended worker session is bound AND
    the creator is a different identity -> creator bridge wake FIRES (asserted
    via the real notify path's adapter/result, not a mock returning True)."""
    _bind_session(worker_home, "worker-sess-1", "t_task")
    monkeypatch.setattr(kanban, "_signal_cli_wake", lambda _db, _sid: True)
    task = SimpleNamespace(
        id="t_task",
        assignee="neo",
        created_by="gopher",
        session_id="creator-sess",
        title="Demo task",
    )
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(kanban.kb, "connect", lambda: conn)
    monkeypatch.setattr(
        kanban.kb,
        "get_origin_routing",
        lambda _c, _tid: {
            "platform": "telegram",
            "chat_id": "8900123006",
            "thread_id": "",
            "chat_type": "dm",
            "profile": "gopher",
        },
    )
    monkeypatch.setattr(kanban.kb, "get_task", lambda _c, _tid: task)
    monkeypatch.setattr(kanban, "_load_user_profile_env", lambda env, profile: None)

    wake_calls = []
    monkeypatch.setattr(
        kanban,
        "_send_kanban_human_notification",
        lambda **kw: ("adapter", {"success": True}),
    )

    def _wake(**kw):
        wake_calls.append(kw)
        return "mcp_bridge:/tmp/x.sock", {"success": True, "status": "delivered"}

    monkeypatch.setattr(kanban, "_send_kanban_wake", _wake)

    kanban._notify_kanban_status_change(
        "t_task", "done", summary="shipped", title="Demo task", assignee="neo"
    )

    assert len(wake_calls) == 1, "distinct creator must always get its wake"
    assert wake_calls[0]["chat_id"] == "8900123006"
    assert wake_calls[0]["chat_type"] == "dm"


def test_notify_worker_session_is_creator_skips_chat_bridge_wake(
    worker_home, monkeypatch
):
    """Dedupe by real target identity: when the woken worker session IS the
    creator's session (task.session_id binds the same session), the bridge wake
    would double-fire into the same session and is skipped. This is the ONLY
    suppression case."""
    _bind_session(worker_home, "worker-sess-1", "t_task")
    monkeypatch.setattr(kanban, "_signal_cli_wake", lambda _db, _sid: True)
    task = SimpleNamespace(
        id="t_task",
        assignee="neo",
        created_by="neo",
        session_id="worker-sess-1",
        title="Demo task",
    )
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(kanban.kb, "connect", lambda: conn)
    monkeypatch.setattr(
        kanban.kb,
        "get_origin_routing",
        lambda _c, _tid: {
            "platform": "telegram",
            "chat_id": "8900123006",
            "thread_id": "",
            "chat_type": "dm",
            "profile": "neo",
        },
    )
    monkeypatch.setattr(kanban.kb, "get_task", lambda _c, _tid: task)
    monkeypatch.setattr(kanban, "_load_user_profile_env", lambda env, profile: None)
    # Actor is a DIFFERENT session — the worker wake genuinely succeeds; only
    # the target-identity dedupe (creator session == worker session) may skip
    # the bridge wake.
    monkeypatch.setattr(
        kanban, "_acting_session_identity", lambda: _identity("actor-sess")
    )

    wake_calls = []
    monkeypatch.setattr(
        kanban,
        "_send_kanban_human_notification",
        lambda **kw: ("adapter", {"success": True}),
    )
    monkeypatch.setattr(
        kanban,
        "_send_kanban_wake",
        lambda **kw: wake_calls.append(kw) or ("adapter", {"success": True}),
    )

    kanban._notify_kanban_status_change(
        "t_task", "done", summary="shipped", title="Demo task", assignee="neo"
    )

    assert wake_calls == [], "same-session creator: bridge wake must be skipped"
    notices = _drain(worker_home, "worker-sess-1")
    assert len(notices) == 1
    assert "t_task" in notices[0]["text"]


def test_notify_without_worker_session_keeps_existing_routing(
    worker_home, monkeypatch
):
    task = SimpleNamespace(
        id="t_task",
        assignee="neo",
        created_by="gopher",
        session_id="creator-sess",
        title="Demo task",
    )
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(kanban.kb, "connect", lambda: conn)
    monkeypatch.setattr(
        kanban.kb,
        "get_origin_routing",
        lambda _c, _tid: {
            "platform": "telegram",
            "chat_id": "8900123006",
            "thread_id": "",
            "chat_type": "dm",
            "profile": "gopher",
        },
    )
    monkeypatch.setattr(kanban.kb, "get_task", lambda _c, _tid: task)
    monkeypatch.setattr(kanban, "_load_user_profile_env", lambda env, profile: None)

    human_calls = []
    wake_calls = []
    monkeypatch.setattr(
        kanban,
        "_send_kanban_human_notification",
        lambda **kw: human_calls.append(kw) or ("adapter", {"success": True}),
    )
    monkeypatch.setattr(
        kanban,
        "_send_kanban_wake",
        lambda **kw: wake_calls.append(kw) or ("adapter", {"success": True}),
    )

    kanban._notify_kanban_status_change(
        "t_task", "done", summary="shipped", title="Demo task", assignee="neo"
    )

    assert len(human_calls) == 1
    assert len(wake_calls) == 1

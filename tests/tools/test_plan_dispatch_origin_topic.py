"""plan dispatch must anchor its origin to the creating chat/topic.

Live failure 2026-12-05 (t_6cbb8e8d): gopher dispatched cards from the
hermes-agent Telegram topic via ``plan dispatch``, but the origin was stamped
``platform="session"`` unconditionally — the wake route fell through to the
assignee's DM. The dispatch creation path must reuse tell's
``_origin_topic_wake_target`` resolver (the same anchor the binding adapter
applies since 2256281963), and fall back to the session-pointer origin only
for private-DM / cron / CLI / chatless sessions.
"""

from __future__ import annotations

import sqlite3

from hermes_cli.kanban_db import SCHEMA_SQL, get_origin_routing
from tools import plan

from tests.tools.test_plan_binding_adapter import _Agent, _FlexibleSessionDB


class _DispatchAgent(_Agent):
    session_id = "20261205_073248_25b9b660"
    canonical_session_id = "20261205_073248_25b9b660"
    _session_db = _FlexibleSessionDB()


def _dispatch(monkeypatch, *, agent=None, project="hermes-agent"):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)

    import hermes_cli._subprocess_compat as _subproc

    monkeypatch.setattr(_subproc, "spawn_detached", lambda argv: None)

    agent = agent or _DispatchAgent()
    result = plan.plan(
        agent,
        "dispatch",
        title="Origin anchor test",
        goal="The origin must anchor to the creating topic.",
        project=project,
        assignee="gopher",
        steps=["Dispatch origin anchoring requires a plan."],
    )
    assert "ERROR" not in str(result), result
    task_id = conn.execute(
        "SELECT id FROM tasks WHERE assignee='gopher' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()[0]
    return conn, task_id


def test_dispatch_origin_anchors_to_creating_topic(monkeypatch):
    """A topic-thread session stamps telegram:chat:thread — not a session pointer."""
    monkeypatch.setenv("USERNAME", "neo")
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "neo")
    monkeypatch.setattr(
        "hermes_cli.kanban._resolve_session_chat",
        lambda profile, session_id: ("telegram", "-1004406953125", "group", "6"),
    )

    conn, task_id = _dispatch(monkeypatch)
    origin = get_origin_routing(conn, task_id)

    assert origin["platform"] == "telegram"
    assert origin["chat_id"] == "-1004406953125"
    assert origin["thread_id"] == "6"
    assert origin["profile"] == "neo"
    assert f"{origin['platform']}:{origin['chat_id']}:{origin['thread_id']}" == (
        "telegram:-1004406953125:6"
    )


def test_dispatch_origin_falls_back_to_session_pointer(monkeypatch):
    """A private-DM session keeps the documented session-pointer origin."""
    monkeypatch.setenv("USERNAME", "neo")
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "neo")
    monkeypatch.setattr(
        "hermes_cli.kanban._resolve_session_chat",
        lambda profile, session_id: ("telegram", "8900123006", "private", ""),
    )

    conn, task_id = _dispatch(monkeypatch)
    origin = get_origin_routing(conn, task_id)

    assert origin["platform"] == "session"
    assert origin["chat_id"] == "20261205_073248_25b9b660"
    assert origin["thread_id"] == ""
    assert origin["profile"] == "neo"


def test_dispatch_origin_resolver_failure_does_not_fail_dispatch(monkeypatch):
    """A failed origin stamp must not fail the dispatch (error tolerance)."""
    monkeypatch.setenv("USERNAME", "neo")
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "neo")
    monkeypatch.setattr(
        "hermes_cli.kanban._resolve_session_chat",
        lambda profile, session_id: (_ for _ in ()).throw(ValueError("boom")),
    )

    conn, task_id = _dispatch(monkeypatch)
    origin = get_origin_routing(conn, task_id)

    # Resolver failure → no topic target → documented session-pointer fallback.
    assert origin["platform"] == "session"
    assert origin["chat_id"] == "20261205_073248_25b9b660"
    assert origin["profile"] == "neo"

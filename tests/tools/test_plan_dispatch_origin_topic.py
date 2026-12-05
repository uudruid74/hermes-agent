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
from contextlib import contextmanager

from hermes_cli.kanban_db import SCHEMA_SQL, get_origin_routing
from tools import plan

from tests.tools.test_plan_binding_adapter import _Agent, _FlexibleSessionDB


def _seed_projects_db(monkeypatch, rows):
    """Patch projects_db.connect_closing with an in-memory project_meta store."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE project_meta (key TEXT PRIMARY KEY, value TEXT)")
    for key, value in rows.items():
        conn.execute(
            "INSERT INTO project_meta (key, value) VALUES (?, ?)", (key, value)
        )
    conn.commit()

    @contextmanager
    def _fake_closing(db_path=None):
        yield conn

    monkeypatch.setattr(
        "hermes_cli.projects_db.connect_closing", _fake_closing
    )
    return conn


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


ROWS_TOPIC6 = {
    "board_topic:default": "",
    "board_topic:hermes-agent": "telegram:-1004406953125:6",
    "board_topic:clearview": "telegram:-1004406953125:5",
}


def _topic6_session(monkeypatch):
    monkeypatch.setenv("USERNAME", "neo")
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "neo")
    monkeypatch.setattr(
        "hermes_cli.kanban._resolve_session_chat",
        lambda profile, session_id: ("telegram", "-1004406953125", "group", "6"),
    )


def test_dispatch_board_from_topic_reverse_lookup(monkeypatch):
    """project='default' from topic 6 must resolve board to 'hermes-agent'
    via the board_topic reverse map (Wintermute scope addition,
    t_c5ff6025 comment 3245)."""
    _topic6_session(monkeypatch)
    _seed_projects_db(monkeypatch, ROWS_TOPIC6)

    conn, task_id = _dispatch(monkeypatch, project="default")
    row = conn.execute("SELECT board FROM tasks WHERE id=?", (task_id,)).fetchone()
    assert row["board"] == "hermes-agent"


def test_dispatch_board_explicit_project_wins_over_topic(monkeypatch):
    """An explicit non-default project must beat the topic mapping."""
    _topic6_session(monkeypatch)
    _seed_projects_db(monkeypatch, ROWS_TOPIC6)

    conn, task_id = _dispatch(monkeypatch, project="clearview")
    row = conn.execute("SELECT board FROM tasks WHERE id=?", (task_id,)).fetchone()
    assert row["board"] == "clearview"


def test_dispatch_board_no_topic_keeps_default(monkeypatch):
    """A private-DM session with project='default' stays on default (no topic)."""
    monkeypatch.setenv("USERNAME", "neo")
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "neo")
    monkeypatch.setattr(
        "hermes_cli.kanban._resolve_session_chat",
        lambda profile, session_id: ("telegram", "8900123006", "private", ""),
    )
    _seed_projects_db(monkeypatch, ROWS_TOPIC6)

    conn, task_id = _dispatch(monkeypatch, project="default")
    row = conn.execute("SELECT board FROM tasks WHERE id=?", (task_id,)).fetchone()
    assert row["board"] == "default"


def test_dispatch_board_topic_maps_to_nothing_logs_and_defaults(monkeypatch, caplog):
    """A topic with no board_topic entry must log visibly, not silently default."""
    _topic6_session(monkeypatch)
    _seed_projects_db(
        monkeypatch,
        {"board_topic:default": "", "board_topic:clearview": "telegram:-1004406953125:5"},
    )

    with caplog.at_level("WARNING", logger="plan"):
        conn, task_id = _dispatch(monkeypatch, project="default")
    row = conn.execute("SELECT board FROM tasks WHERE id=?", (task_id,)).fetchone()
    assert row["board"] == "default"
    assert any("maps to NO board" in rec.message for rec in caplog.records)


def test_insert_request_board_from_topic_reverse_lookup(monkeypatch):
    """plan new (adapter _insert_request) with no board from topic 6 must
    resolve the board via the board_topic reverse map."""
    _topic6_session(monkeypatch)
    _seed_projects_db(monkeypatch, ROWS_TOPIC6)

    import hermes_cli._subprocess_compat as _subproc

    monkeypatch.setattr(_subproc, "spawn_detached", lambda argv: None)

    from tools.plan_binding_adapter import _insert_request
    from hermes_cli.kanban_db import SCHEMA_SQL as _KB_SCHEMA

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(_KB_SCHEMA)

    agent = _DispatchAgent()
    _insert_request(
        conn,
        task_id="t_topic_board",
        title="Topic board test",
        goal="board must come from topic",
        steps=["one"],
        agent=agent,
        board=None,
        kind="normal",
        parent_task_id=None,
        pre_approved=False,
        debug_plan_id=None,
        assignee="gopher",
    )
    row = conn.execute("SELECT board FROM tasks WHERE id=?", ("t_topic_board",)).fetchone()
    assert row["board"] == "hermes-agent"

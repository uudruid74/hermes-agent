"""Step 4: plan list command — compact rows, filters, truncation metadata.

Replaces kanban_list: reuses the shared kb.list_tasks path (same unified
tasks table, same filters) and returns compact rows only — id, title, status,
assignee, creator, reviewer, current step. Bounded, with truncation metadata.
The full record dump is remind's job, not this command's.
"""

import sqlite3

import pytest

from tools import plan


def _plan_db():
    from hermes_cli.kanban_db import SCHEMA_SQL

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


class _Agent:
    canonical_session_id = None
    session_id = "sess-1"
    profile_name = "neo"
    agent_name = "neo"


def _seed(conn, *, task_id, title, status, assignee, creator, reviewer,
          steps=None, stepno=None, board="default"):
    import json

    conn.execute(
        """
        INSERT INTO tasks (id, title, body, status, assignee, created_at,
                           board, creator, reviewer, task_steps, task_stepno)
        VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
        """,
        (task_id, title, None, status, assignee, board, creator, reviewer,
         json.dumps(steps) if steps else None, stepno),
    )
    conn.commit()


def _list(monkeypatch, conn, **kwargs):
    monkeypatch.setattr(plan, "_get_kanban_db", lambda *a, **k: conn)
    args = {"command": "list"}
    args.update(kwargs)
    return plan.plan(_Agent(), **args)


def test_list_compact_rows_with_roles_and_step(monkeypatch):
    conn = _plan_db()
    _seed(conn, task_id="t_a", title="Alpha", status="ready",
          assignee="gopher", creator="neo", reviewer="wintermute",
          steps=["one", "two"], stepno=1)
    out = _list(monkeypatch, conn)
    assert "1 shown of 1 matching" in out
    assert "t_a" in out
    assert "| ready |" in out
    assert "assignee=gopher" in out
    assert "creator=neo" in out
    assert "reviewer=wintermute" in out
    assert "Step 1/2" in out
    assert "Alpha" in out


def test_list_filters_status_assignee_creator_board(monkeypatch):
    conn = _plan_db()
    _seed(conn, task_id="t_a", title="Alpha", status="ready",
          assignee="gopher", creator="neo", reviewer="wintermute")
    _seed(conn, task_id="t_b", title="Beta", status="running",
          assignee="neo", creator="gopher", reviewer="neo")
    _seed(conn, task_id="t_c", title="Gamma", status="ready",
          assignee="zephyr", creator="neo", reviewer="user",
          board="other")

    out = _list(monkeypatch, conn, status="ready", assignee="gopher",
                creator="neo")
    assert "1 shown of 1 matching" in out
    assert "t_a" in out
    assert "t_b" not in out
    assert "t_c" not in out

    out = _list(monkeypatch, conn, board="other")
    assert "t_c" in out
    assert "t_a" not in out

    out = _list(monkeypatch, conn, creator="gopher")
    assert "t_b" in out
    assert "t_a" not in out

    out = _list(monkeypatch, conn, status="running")
    assert "t_b" in out
    assert "t_a" not in out
    assert "t_c" not in out


def test_list_truncation_metadata(monkeypatch):
    conn = _plan_db()
    for i in range(5):
        _seed(conn, task_id=f"t_{i}", title=f"Task {i}", status="ready",
              assignee="gopher", creator="neo", reviewer="user")
    out = _list(monkeypatch, conn, limit=3)
    assert "3 shown of 5 matching" in out
    assert "(truncated at limit=3)" in out
    for i in range(3):
        assert f"t_{i}" in out
    assert "t_3" not in out
    assert "t_4" not in out


def test_list_no_matches(monkeypatch):
    conn = _plan_db()
    assert _list(monkeypatch, conn, creator="nobody") == \
        "No plans match the given filters."


def test_list_invalid_limit_rejected(monkeypatch):
    conn = _plan_db()
    assert "ERROR: 'limit' must be a positive integer" in \
        _list(monkeypatch, conn, limit=0)


def test_list_default_limit_cap(monkeypatch):
    conn = _plan_db()
    for i in range(25):
        _seed(conn, task_id=f"t_{i}", title=f"Task {i}", status="ready",
              assignee="gopher", creator="neo", reviewer="user")
    out = _list(monkeypatch, conn)
    assert "20 shown of 25 matching" in out
    assert "(truncated at limit=20)" in out


def test_list_unknown_command_reports_list(monkeypatch):
    conn = _plan_db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda *a, **k: conn)
    out = plan.plan(_Agent(), command="wat")
    assert "list" in out
    assert "Unknown plan command" in out

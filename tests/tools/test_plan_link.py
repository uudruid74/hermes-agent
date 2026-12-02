"""Plan link command tests (t_8d23f0ee step 6).

The link command must reuse the exact kanban edge storage (link_tasks) and
reject self-links / cycles / unknown tasks with the same ValueError shapes the
kanban_link tool surfaces. A linked child stays in ``todo`` until every parent
is done, then ``recompute_ready`` promotes it.
"""

import sqlite3
from pathlib import Path

from tools import plan


def _make_db(tmp_path):
    """Create a file-backed kanban DB; returns its path.

    Each plan call opens its own connection (mirroring production), so the
    DB must survive individual conn.close() calls.
    """
    from hermes_cli.kanban_db import SCHEMA_SQL

    dbp = tmp_path / "kanban.db"
    conn = sqlite3.connect(dbp)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    conn.close()
    return dbp


class _Agent:
    canonical_session_id = None
    session_id = "sess-1"
    profile_name = "neo"
    agent_name = "neo"


def _make_task(dbp, title="link-target"):
    from hermes_cli import kanban_db as kb

    conn = sqlite3.connect(dbp)
    conn.row_factory = sqlite3.Row
    try:
        return kb.create_task(conn, title=title, assignee="neo")
    finally:
        conn.close()


def _link(monkeypatch, dbp, parent=None, child=None):
    def _open_db(*a, **k):
        conn = sqlite3.connect(dbp)
        conn.row_factory = sqlite3.Row
        return conn

    monkeypatch.setattr(plan, "_get_kanban_db", _open_db)
    return plan.plan(_Agent(), command="link", parent=parent, child=child)


def _conn(dbp):
    conn = sqlite3.connect(dbp)
    conn.row_factory = sqlite3.Row
    return conn


def _status(dbp, task_id):
    with _conn(dbp) as conn:
        row = conn.execute(
            "SELECT status FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
    return row["status"] if row else None


def _edge_count(dbp, parent_id, child_id):
    with _conn(dbp) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM task_links "
            "WHERE parent_id = ? AND child_id = ?",
            (parent_id, child_id),
        ).fetchone()
    return row["n"]


def test_link_wires_edge_and_gates_child(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    p = _make_task(dbp, title="parent")
    c = _make_task(dbp, title="child")
    # Both parentless: created ready.
    assert _status(dbp, p) == "ready"
    assert _status(dbp, c) == "ready"

    out = _link(monkeypatch, dbp, parent=p, child=c)

    assert f"Linked {p} -> {c}." in out
    assert _edge_count(dbp, p, c) == 1
    # Child demoted to todo because parent isn't done.
    assert _status(dbp, c) == "todo"


def test_link_promotion_after_parent_complete(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb

    dbp = _make_db(tmp_path)
    p = _make_task(dbp, title="parent")
    c = _make_task(dbp, title="child")
    _link(monkeypatch, dbp, parent=p, child=c)
    assert _status(dbp, c) == "todo"

    # complete_task itself runs the recompute that promotes the child once
    # every parent is done — no separate tick required.
    conn = _conn(dbp)
    try:
        assert kb.complete_task(conn, p) is True
    finally:
        conn.close()

    assert _status(dbp, c) == "ready"


def test_link_self_rejected_same_shape(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    p = _make_task(dbp)
    out = _link(monkeypatch, dbp, parent=p, child=p)
    assert out == "ERROR: link: a task cannot depend on itself"
    assert _edge_count(dbp, p, p) == 0


def test_link_cycle_rejected_same_shape(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    a = _make_task(dbp, title="a")
    b = _make_task(dbp, title="b")
    assert "Linked" in _link(monkeypatch, dbp, parent=a, child=b)
    out = _link(monkeypatch, dbp, parent=b, child=a)
    assert out == f"ERROR: link: linking {b} -> {a} would create a cycle"
    assert _edge_count(dbp, b, a) == 0


def test_link_unknown_task_same_shape(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    p = _make_task(dbp)
    out = _link(monkeypatch, dbp, parent=p, child="t_nope")
    assert out == "ERROR: link: unknown task(s): t_nope"


def test_link_missing_args(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    assert _link(monkeypatch, dbp, parent=None, child=None) == (
        "ERROR: 'link' requires parent and child"
    )
    p = _make_task(dbp)
    assert _link(monkeypatch, dbp, parent=p, child=None) == (
        "ERROR: 'link' requires parent and child"
    )

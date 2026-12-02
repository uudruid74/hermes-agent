"""plan dispatch requires a plan — rejected at create, never backfilled (t_8d23f0ee step 10).

The spec §(a) (2026-11-14) says every task carries a plan: `plan dispatch`
without steps is rejected at create, not backfilled at read time (there is
no synthesized default step).
"""

import json
import sqlite3

from hermes_cli.kanban_db import SCHEMA_SQL
from tools import plan

from tests.tools.test_plan_binding_adapter import _Agent, _FlexibleSessionDB


class _DispatchAgent(_Agent):
    session_id = "dispatch-mandatory"
    _session_db = _FlexibleSessionDB()


def _dispatch(monkeypatch, **kw):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    agent = _DispatchAgent()
    base = dict(
        title="Dispatch plan",
        goal="Every task carries a plan.",
        project="hermes-agent",
        assignee="gopher",
    )
    base.update(kw)
    result = plan.plan(agent, "dispatch", **base)
    return conn, result


def test_dispatch_without_steps_rejected_no_row(monkeypatch):
    conn, result = _dispatch(monkeypatch)
    assert "ERROR" in result
    assert "requires a steps[] list" in result
    assert "not backfilled at read time" in result
    assert conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"] == 0


def test_dispatch_empty_steps_list_rejected_no_row(monkeypatch):
    conn, result = _dispatch(monkeypatch, steps=[])
    assert "ERROR" in result
    assert "requires a steps[] list" in result
    assert conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"] == 0


def test_dispatch_with_steps_still_works(monkeypatch):
    conn, result = _dispatch(monkeypatch, steps=["do it", "verify it"])
    assert "ERROR" not in result
    assert result.startswith("Task ")
    row = conn.execute("SELECT * FROM tasks").fetchone()
    assert json.loads(row["task_steps"]) == ["do it", "verify it"]
    assert row["task_goal"] == "Every task carries a plan."
    assert row["assignee"] == "gopher"

"""Regression coverage for plan approval outcomes."""

import sqlite3
import threading
from types import SimpleNamespace

import pytest

from tools import plan


# `plan new` generates its own steps (t_8d23f0ee step 10) — stub the
# auxiliary generator for deterministic tests.
_GEN_TITLES = ["work"]


@pytest.fixture(autouse=True)
def _auto_gen_steps(monkeypatch):
    from hermes_cli.plan_generate import GeneratePlanOutcome

    _GEN_TITLES[:] = ["work"]

    def fake_gen(title, goal, *, timeout=None):
        return GeneratePlanOutcome(
            ok=True, titles=list(_GEN_TITLES), expansions=None
        )

    monkeypatch.setattr(
        "hermes_cli.plan_generate.generate_plan_steps", fake_gen
    )


class _SessionDB:
    def get_compression_root(self, session_id):
        assert session_id == "test-session"
        return "test-compression-root"


class _UnavailableAgent:
    canonical_session_id = None
    session_id = "test-session"
    profile_name = "neo"
    _session_db = _SessionDB()
    agent_name = "test-agent"
    _session_temperature = None
    _plan_approval_timed_out = None

    def __init__(self):
        self.callback_calls = 0

    def clarify_callback(self, question, choices=None, multi_select=False) -> str:
        self.callback_calls += 1
        return "User unavailable. Stand down and wait for the user to return. Do nothing else."


class _ApprovedAgent(_UnavailableAgent):
    def clarify_callback(self, question, choices=None, multi_select=False) -> str:
        self.callback_calls += 1
        return "Approve"


def _plan_db():
    from hermes_cli.kanban_db import SCHEMA_SQL

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


def test_get_session_id_uses_only_canonical_session_id():
    agent = SimpleNamespace(canonical_session_id=None, session_id="mutable-session")

    assert plan._get_session_id(agent) is None


def test_new_keeps_unavailable_clarify_as_pending_approval(monkeypatch):
    """A CLI timeout must not become a fabricated unspecified denial."""
    conn = _plan_db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    def unavailable_bridge(question, choices, multi_select=False, callback=None, **_kwargs):
        assert callback is not None
        answer = callback(question, choices, multi_select=multi_select)
        return '{"user_response": "%s"}' % answer

    monkeypatch.setattr(
        plan,
        "clarify_tool",
        unavailable_bridge,
        raising=False,
    )
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    agent = _UnavailableAgent()

    result = plan._cmd_new(
        agent,
        title="Timeout regression",
        goal="Do not deny an unanswered plan",
    )

    assert result.startswith("Plan awaiting approval (")
    assert "denied" not in result.lower()
    assert "unspecified" not in result.lower()
    assert agent.callback_calls == 1
    assert isinstance(agent._plan_approval_timed_out, str)
    assert agent._plan_approval_timed_out.startswith("t_")
    task = conn.execute("SELECT status, block_kind FROM tasks").fetchone()
    authorization = conn.execute(
        "SELECT state, execution_session_id, origin_session_id "
        "FROM plan_authorizations"
    ).fetchone()
    assert task["status"] == "blocked"
    assert task["block_kind"] == "approval"
    assert authorization["state"] == "pending"
    assert authorization["execution_session_id"] == "test-session"
    assert authorization["origin_session_id"] == "test-session"


def test_new_activates_plan_after_an_approve_response(monkeypatch):
    """A real approval still activates the freshly created plan."""
    conn = _plan_db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan,
        "clarify_tool",
        lambda *_args, **_kwargs: '{"user_response": "Approve"}',
        raising=False,
    )
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    agent = _ApprovedAgent()

    result = plan._cmd_new(
        agent,
        title="Approved plan",
        goal="Activate after approval",
    )

    assert result.startswith("TASK APPROVED (")
    task = conn.execute("SELECT status, block_kind FROM tasks").fetchone()
    assert task["status"] == "manual"
    assert task["block_kind"] is None


def test_new_links_approval_prompt_to_its_new_plan(monkeypatch):
    """Dashboard approval must target the plan task, not the prior session task."""
    conn = _plan_db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    seen = {}

    def bridge(question, choices, multi_select=False, callback=None, agent=None, task_id=None):
        seen.update({
            "question": question,
            "choices": choices,
            "callback": callback,
            "agent": agent,
            "task_id": task_id,
        })
        return '{"user_response": "Approve"}'

    monkeypatch.setattr(plan, "clarify_tool", bridge, raising=False)
    agent = _ApprovedAgent()

    result = plan._cmd_new(
        agent,
        title="Dashboard-linked plan",
        goal="Route approval through clarify_queue",
    )

    task_id = conn.execute("SELECT id FROM tasks").fetchone()[0]
    assert result.startswith("TASK APPROVED (")
    assert seen["task_id"] == task_id
    # 0dd92db5fd added Yolo to the initial-approval prompt (Evan's rule:
    # yolo is a property of the human's answer, offered at first approval).
    assert seen["choices"] == ["Approve", "Deny", "Yolo"]
    assert seen["callback"] == agent.clarify_callback
    assert seen["agent"] is agent


def test_new_activates_from_dashboard_queue_answer(tmp_path, monkeypatch):
    """A dashboard answer wins the clarify race and activates its plan."""
    from hermes_cli import kanban_db
    from hermes_cli.kanban_db import SCHEMA_SQL

    db_path = tmp_path / "kanban.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
    monkeypatch.setattr(kanban_db, "kanban_db_path", lambda board=None: db_path)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)

    def dashboard_callback(*_args, **_kwargs):
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE clarify_queue SET status='answered', answer='Approve' "
                "WHERE status='pending'"
            )
        threading.Event().wait(2)
        return "User unavailable. Stand down and wait for the user to return. Do nothing else."

    agent = SimpleNamespace(
        canonical_session_id=None,
        session_id="test-session",
        profile_name="neo",
        _session_db=_SessionDB(),
        agent_name="neo",
        _session_temperature=None,
        clarify_callback=dashboard_callback,
    )
    result = plan._cmd_new(
        agent,
        title="Dashboard race plan",
        goal="Approve through clarify_queue",
    )

    with sqlite3.connect(db_path) as conn:
        task = conn.execute("SELECT id, status FROM tasks").fetchone()
        queue = conn.execute(
            "SELECT task_id, status, answer FROM clarify_queue"
        ).fetchone()
    assert result.startswith("TASK APPROVED (")
    assert task[1] == "manual"
    assert queue == (task[0], "answered", "Approve")


def test_remind_returns_requested_task_status(monkeypatch):
    conn = _plan_db()
    conn.execute(
        """INSERT INTO tasks
           (id, title, status, assignee, created_at, task_steps, task_stepno,
            task_goal, board)
           VALUES ('t_remind', 'Status check', 'blocked', 'neo', 1,
                   '[\"Inspect status\"]', 1, 'Report the status', 'default')"""
    )
    conn.commit()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)

    result = plan._cmd_remind(_UnavailableAgent(), "t_remind")

    # Live dispatch routes `_cmd_remind` to the adapter (import override at
    # plan.py:1216), which labels a blocked/closed plan as not-active
    # rather than the old “Historical task:” wording.
    assert "Task: Status check" in result
    assert "Status: blocked" in result
    assert "closed, not active" in result


def test_remind_renders_parked_plan_as_attention_not_closed(monkeypatch):
    # t_a925d82f (2026-12-19): status=attention is PLAN_PARK_STATUS — a live
    # plan held for a pending clarify/tool-limit ask — and the closed-plan
    # guard used to render it as "closed, not active", which told every
    # asking agent to stop investigating. The parked wording must never
    # contain the closed string, and must name the resume channel.
    conn = _plan_db()
    conn.execute(
        """INSERT INTO tasks
           (id, title, status, assignee, created_at, task_steps, task_stepno,
            task_goal, board)
           VALUES ('t_parked', 'Parked work', 'attention', 'neo', 1,
                   '[\"Step one\"]', 1, 'Wait for ask answer', 'default')"""
    )
    conn.commit()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)

    result = plan._cmd_remind(_UnavailableAgent(), "t_parked")

    assert "Task: Parked work" in result
    assert "Status: attention" in result
    assert "PARKED, not closed" in result
    assert "closed, not active" not in result
    assert "Parked step is: Step one" in result
    # Resume channel named in both the falsy-flag and no-flag shapes.
    assert "releases the park" in result or "releases the park and the worker" in result


def test_remind_parked_plan_with_pending_ask_names_review_response(monkeypatch):
    # When the park carries a clarify flag, remind must name the exact
    # resume action: answer via `plan review` with a `response`.
    conn = _plan_db()
    conn.execute(
        """INSERT INTO tasks
           (id, title, status, assignee, created_at, task_steps, task_stepno,
            task_goal, board, clarify_flag)
           VALUES ('t_parked2', 'Parked with ask', 'attention', 'neo', 1,
                   '[\"Step one\"]', 1, 'Await answer', 'default',
                   '{\"kind\": \"tool_limit_hit\", \"step\": 1}')"""
    )
    conn.commit()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)

    result = plan._cmd_remind(_UnavailableAgent(), "t_parked2")

    assert "PARKED, not closed" in result
    assert "closed, not active" not in result
    assert "tool_limit_hit" in result
    assert "Step 1" in result
    assert "`plan review`" in result
    assert "`response`" in result

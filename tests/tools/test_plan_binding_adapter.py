"""Plan-tool adapters must resolve runtime identity only through execution bindings."""

from __future__ import annotations

import json
import sqlite3
import time
from types import SimpleNamespace

import pytest

from hermes_cli.kanban_db import SCHEMA_SQL
from tools import plan_binding_adapter, plan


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
    def get_compression_root(self, session_id: str) -> str:
        assert session_id == "current-compression-child"
        return "compression-root"


class _FlexibleSessionDB:
    def get_compression_root(self, session_id: str) -> str:
        return f"root:{session_id}"


class _Agent:
    profile_name = "Neo"
    agent_name = "neo"
    session_id = "current-compression-child"
    canonical_session_id = "stale-canonical-session"
    _session_db = _SessionDB()
    _session_temperature = None
    _plan_approval_timed_out = None

    def clarify_callback(self, *_args, **_kwargs) -> str:
        return "Approve"


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


def test_new_approval_binds_compression_root_not_session_or_env(monkeypatch):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_wrong_env_task")

    result = plan.plan(
        _Agent(), "new", title="Bound plan", goal="Bind safely"
    )

    assert result.startswith("TASK APPROVED (t_")
    task = conn.execute("SELECT id, status FROM tasks").fetchone()
    binding = conn.execute(
        "SELECT profile, root_session_id, task_id FROM execution_bindings"
    ).fetchone()
    assert task["status"] == "manual"
    assert tuple(binding) == ("neo", "compression-root", task["id"])


def test_new_approval_question_contains_full_plan(monkeypatch):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    seen = {}

    def approve(question, **_kwargs):
        seen["question"] = question
        return '{"user_response":"Approve"}'

    monkeypatch.setattr(plan, "clarify_tool", approve)

    _GEN_TITLES[:] = ["Inspect the prompt", "Render every step"]
    plan.plan(
        _Agent(),
        "new",
        title="Visible plan",
        goal="Keep the full plan visible",
    )

    assert "## Plan: Visible plan" in seen["question"]
    assert "**Goal:** Keep the full plan visible" in seen["question"]
    assert "1. Inspect the prompt" in seen["question"]
    assert "2. Render every step" in seen["question"]


def test_stop_guard_arms_only_for_open_work(monkeypatch):
    """The turn-end guard must nag only when the bound plan has open work.

    2026-10-27 (t_5718d6c2, Evan: "We hit this again"): a plan import with
    no assignee bound the IMPORTING session, the plan then went `blocked`,
    and the guard kept telling a dispatcher to call `plan advance` on a
    plan that had nothing to advance. A bound plan whose status is not
    'manual', or whose current step is already awaiting review, is not
    open work for the bound session.
    """
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()

    result = plan.plan(
        agent, "new", title="Open plan", goal="Work it"
    )
    assert result.startswith("TASK APPROVED (t_")
    task_id = conn.execute("SELECT id FROM tasks").fetchone()["id"]

    # Open step, manual plan -> the guard arms and names the task.
    assert plan_binding_adapter.active_plan_task_id(agent) == task_id

    # Blocked plan -> nothing to advance -> the guard must not arm.
    conn.execute("UPDATE tasks SET status='blocked' WHERE id=?", (task_id,))
    assert plan_binding_adapter.active_plan_task_id(agent) is None

    # Manual again, but the step is submitted for review -> not open work.
    conn.execute("UPDATE tasks SET status='manual' WHERE id=?", (task_id,))
    conn.execute(
        "INSERT INTO task_events (task_id, kind, payload, created_at) "
        "VALUES (?, 'plan-step-review-pending', ?, ?)",
        (
            task_id,
            json.dumps(
                {
                    "step": 1,
                    "summary": "worked the step",
                    "worker": "Neo",
                    "profile": "Neo",
                    "root_session_id": "compression-root",
                    "binding_revision": 1,
                }
            ),
            int(time.time()),
        ),
    )
    assert plan_binding_adapter.active_plan_task_id(agent) is None

    # Review resolved -> the step is open work again.
    conn.execute(
        "INSERT INTO task_events (task_id, kind, payload, created_at) "
        "VALUES (?, 'plan-step-review-approved', ?, ?)",
        (task_id, '{"step": 1, "reviewer": "Evan"}', int(time.time())),
    )
    assert plan_binding_adapter.active_plan_task_id(agent) == task_id


def test_active_plan_is_top_level_classifies_creator_owned(monkeypatch):
    # Evan 2026-11-14: the stop-guard must not nag top-level (creator-owned)
    # driver plans — only provably creator-owned plans classify as top-level.
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()

    result = plan.plan(agent, "new", title="Driver plan", goal="Drive")
    assert result.startswith("TASK APPROVED (t_")
    task_id = conn.execute("SELECT id FROM tasks").fetchone()["id"]

    # Creator-owned (no assignee given → assignee == created_by) → top-level.
    assert plan_binding_adapter.active_plan_is_top_level(agent) is True

    # Reassigned to another profile → delegated → not top-level.
    conn.execute("UPDATE tasks SET assignee='zephyr' WHERE id=?", (task_id,))
    assert plan_binding_adapter.active_plan_is_top_level(agent) is False

    # Back to creator-owned shape → top-level again.
    conn.execute("UPDATE tasks SET assignee='neo' WHERE id=?", (task_id,))
    assert plan_binding_adapter.active_plan_is_top_level(agent) is True

    # Missing created_by (ancient row) → not provably top-level → False.
    conn.execute("UPDATE tasks SET created_by=NULL WHERE id=?", (task_id,))
    assert plan_binding_adapter.active_plan_is_top_level(agent) is False


def test_iteration_limit_parks_manual_plan_in_attention(monkeypatch):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    notified = []
    monkeypatch.setattr(
        "hermes_cli.kanban._notify_kanban_status_change",
        lambda task_id, status, **kwargs: notified.append((task_id, status, kwargs)),
    )
    agent = _Agent()
    plan.plan(
        agent,
        "new",
        title="Long step",
        goal="finish despite a turn boundary",
    )
    task_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]

    parked = plan_binding_adapter.block_active_plan_at_iteration_limit(
        agent,
        used=200,
        maximum=200,
    )

    # The park must never route through ``blocked``: status is the dedicated
    # state, block_kind is untouched, and the binding survives.
    task = conn.execute(
        "SELECT status, block_kind, block_recurrences, task_stepno "
        "FROM tasks WHERE id=?",
        (task_id,),
    ).fetchone()
    assert parked is True
    assert tuple(task) == ("attention", None, 0, 1)
    assert conn.execute(
        "SELECT task_id FROM execution_bindings"
    ).fetchone()[0] == task_id
    event = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    assert event["kind"] == "plan-parked"
    assert "Step 1 ended at the tool-call limit (200/200) with no submission" in event["payload"]
    # Notification carries the fixed, greppable summary (Evan, 2026-10-03)
    # plus the transition's task_events.id as the delivery-ordering seq
    # (t_d979ec8d) — assert its shape and compare the fixed fields exactly.
    assert len(notified) == 1
    n_task_id, n_status, n_kwargs = notified[0]
    event_id = n_kwargs.pop("event_id")
    assert isinstance(event_id, int)
    assert (n_task_id, n_status, n_kwargs) == (
        task_id,
        "attention",
        {
            "summary": "exceeded tool call limit",
            "title": "Long step",
            "assignee": "neo",
        },
    )


def test_iteration_limit_does_not_block_plan_with_pending_review(monkeypatch):
    from hermes_cli import execution_bindings

    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()
    _GEN_TITLES[:] = ["submit this step", "finish later"]
    plan.plan(
        agent,
        "new",
        title="Submitted step",
        goal="wait for review",
    )
    key = execution_bindings.identity_for_agent(agent)
    binding = execution_bindings.get_binding(conn, key)
    assert binding is not None
    execution_bindings.advance_plan(
        conn,
        key,
        expected_task_id=binding.task_id,
        expected_revision=binding.revision,
        summary="submitted before the limit",
        actor="neo",
        step=1,
    )

    blocked = plan_binding_adapter.block_active_plan_at_iteration_limit(
        agent,
        used=200,
        maximum=200,
    )

    assert blocked is False
    task = conn.execute(
        "SELECT status, block_kind, task_stepno FROM tasks WHERE id=?",
        (binding.task_id,),
    ).fetchone()
    assert tuple(task) == ("manual", None, 1)


def test_approve_question_contains_full_plan(monkeypatch):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":""}'
    )
    agent = _Agent()
    _GEN_TITLES[:] = ["Load the goal", "Load all steps"]
    plan.plan(
        agent,
        "new",
        title="Blocked plan",
        goal="Show the blocked plan",
    )
    task_id = conn.execute("SELECT id FROM tasks").fetchone()[0]
    seen = {}

    def approve(question, _choices):
        seen["question"] = question
        return "Approve"

    agent.clarify_callback = approve

    plan.plan(agent, "approve", task_id=task_id)

    assert "## Plan: Blocked plan" in seen["question"]
    assert "**Goal:** Show the blocked plan" in seen["question"]
    assert "1. Load the goal" in seen["question"]
    assert "2. Load all steps" in seen["question"]


def test_approve_is_idempotent_after_inline_delegated_approval(monkeypatch):
    """Defect 2 (t_56369c1d, stage-12): `plan approve` must not re-prompt.

    A delegated plan approved inline by the human keeps status
    blocked/block_kind='approval' until the WORKER's `plan continue` flips
    it. The old guard looked only at task status, so a follow-up
    `plan approve` presented a SECOND approval prompt to the human and fired
    a SECOND worker wake — Evan saw a doubled approval pair on stage 12
    (t_e189638e, 2026-11-16). The durable plan_authorizations state is the
    discriminator: an approved authorization short-circuits.
    """
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    prompts = []

    def fake_clarify(question, **_kwargs):
        prompts.append(question)
        return '{"user_response":"Approve"}'

    monkeypatch.setattr(plan, "clarify_tool", fake_clarify)
    sent = []
    # spawn_detached is imported inside the functions from
    # hermes_cli._subprocess_compat — patch it at the source module.
    import hermes_cli._subprocess_compat as _subproc

    monkeypatch.setattr(_subproc, "spawn_detached", lambda argv: sent.append(argv))
    agent = _Agent()

    delegated = plan.plan(
        agent, "new", title="Worker plan", goal="theirs",
        assignee="ornith",
    )
    assert delegated.startswith("ornith has been notified"), delegated
    child_id = conn.execute(
        "SELECT id FROM tasks WHERE assignee='ornith' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()[0]
    task = conn.execute(
        "SELECT status, block_kind FROM tasks WHERE id=?", (child_id,)
    ).fetchone()
    # The delegated plan is deliberately still blocked/approval here.
    assert tuple(task) == ("blocked", "approval")
    assert len(prompts) == 1, "inline approval prompted the human once"
    wakes_after_new = len(sent)

    # The follow-up `plan approve` must NOT re-prompt or re-wake.
    again = plan.plan(agent, "approve", task_id=child_id)

    assert "already approved" in again, again
    assert len(prompts) == 1, f"second approval prompt sent: {prompts}"
    assert len(sent) == wakes_after_new, "assignee wake fired a second time"


def test_new_nests_implicitly_under_the_active_plan(monkeypatch):
    """`new` while a Plan is active nests instead of refusing (Evan, 2026-09-15).

    The refusal was the bug: an active binding is the normal state, and the
    spec is that every Plan stores the previous Plan's task id in
    `previous_task` so closing the child restores the parent — nesting to
    any depth, no explicit parent_task_id required.
    """
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()

    first = plan.plan(agent, "new", title="Parent", goal="parent")
    assert first.startswith("TASK APPROVED")
    parent_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]

    child = plan.plan(
        agent, "new", title="Implicit child", goal="no parent arg"
    )
    assert child.startswith("TASK APPROVED"), child
    child_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]
    assert child_id != parent_id
    assert conn.execute(
        "SELECT previous_task FROM tasks WHERE id=?", (child_id,)
    ).fetchone()[0] == parent_id

    # the parent is suspended, not closed, so the chain can be walked back
    assert conn.execute(
        "SELECT status FROM tasks WHERE id=?", (parent_id,)
    ).fetchone()[0] == "manual"


def test_new_rejects_a_parent_that_is_not_the_active_plan(monkeypatch):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()

    first = plan.plan(agent, "new", title="Parent", goal="parent")
    assert first.startswith("TASK APPROVED")
    before = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]

    blocked = plan.plan(
        agent, "new", title="Wrong parent", goal="no",
        parent_task_id="t_doesnotexist",
    )
    assert blocked.startswith("PLAN_CONFLICT"), blocked
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == before


def test_delegated_new_does_not_nest_under_the_callers_active_plan(monkeypatch):
    """A dispatched Plan must NOT inherit the dispatcher's active Plan.

    Evan, 2026-09-29.  Nesting is for your OWN plans.  A delegated plan that
    stores the caller's task id in `previous_task` restores THAT task onto the
    worker's binding when it closes (even on outcome=failed) — handing the
    worker a task assigned to someone else, which the worker then resumes.  A
    dispatched plan starts its own chain: previous_task must be NULL.
    """
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()

    # The caller has its own active Plan — the dispatcher's own work.
    own = plan.plan(agent, "new", title="My own plan", goal="mine")
    assert own.startswith("TASK APPROVED"), own
    own_task = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]

    # Now dispatch a plan at ANOTHER agent while our own plan is still active.
    delegated = plan.plan(
        agent, "new", title="Worker plan", goal="theirs",
        assignee="ornith",
    )
    # A delegated plan is NOT auto-approved — it notifies the worker instead.
    assert delegated.startswith("ornith has been notified"), delegated

    child_id = conn.execute(
        "SELECT id FROM tasks WHERE assignee='ornith' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()[0]
    prev = conn.execute(
        "SELECT previous_task FROM tasks WHERE id=?", (child_id,)
    ).fetchone()[0]
    assert prev is None, (
        f"delegated plan {child_id} must not nest under the dispatcher's plan "
        f"({own_task}); got previous_task={prev!r}"
    )


def test_delegated_new_rejects_an_explicit_parent(monkeypatch):
    """A delegated Plan may not nest under ANY explicit parent.

    Including the caller's own active Plan: the parent would be the
    dispatcher's task, and closing the child would restore it onto the
    worker's binding.
    """
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()

    plan.plan(agent, "new", title="My own plan", goal="mine")
    own_task = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]
    before = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]

    blocked = plan.plan(
        agent, "new", title="Nested dispatch", goal="theirs",
        assignee="ornith", parent_task_id=own_task,
    )
    assert blocked.startswith("PLAN_CONFLICT"), blocked
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == before



def test_closing_a_cross_agent_child_refuses_to_restore_foreign_parent(monkeypatch):
    """Legacy cross-agent rows must not rebind a worker onto another's task.

    Defence in depth for rows already written before delegated plans were
    barred from nesting: the restore path re-checks ownership, so a worker
    closing its own plan can never be handed the dispatcher's task.
    """
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()

    # A dispatcher's own active plan.
    plan.plan(agent, "new", title="Dispatcher plan", goal="mine")
    own_task = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]

    # A delegated child pointed at it by hand — exactly what the pre-fix code
    # wrote.  This is the row that produced the live incident.
    now = int(time.time())
    conn.execute(
        "INSERT INTO tasks (id, title, body, status, assignee, created_at, "
        "task_steps, task_stepno, task_goal, previous_task, plan_kind, "
        "pre_approved, created_by) VALUES "
        "('t_legacy_child','Legacy child','body','manual','ornith',?,?,1,'g',"
        "?, 'normal',1,'zephyr')",
        (now, '["one"]', own_task),
    )
    conn.execute(
        "INSERT INTO execution_bindings (profile, root_session_id, task_id, "
        "revision, bound_at, updated_at) VALUES ('ornith','ornith-root',"
        "'t_legacy_child',1,?,?)",
        (now, now),
    )
    conn.commit()

    from hermes_cli.execution_bindings import (
        ExecutionKey,
        InvalidTaskState,
        _close_plan_in_txn,
    )

    key = ExecutionKey(profile="ornith", root_session_id="ornith-root")
    task_row = conn.execute("SELECT * FROM tasks WHERE id='t_legacy_child'").fetchone()
    binding = conn.execute(
        "SELECT * FROM execution_bindings WHERE profile='ornith'"
    ).fetchone()
    from hermes_cli.execution_bindings import ExecutionBinding

    current = ExecutionBinding(
        profile=binding["profile"],
        root_session_id=binding["root_session_id"],
        task_id=binding["task_id"],
        revision=binding["revision"],
        bound_at=binding["bound_at"],
        updated_at=binding["updated_at"],
    )

    try:
        _close_plan_in_txn(
            conn,
            key,
            current,
            outcome="failed",
            reason="test",
            actor="ornith",
        )
        raised = None
    except InvalidTaskState as exc:
        raised = exc

    assert raised is not None, "cross-agent parent restore must be refused"
    assert "another agent's plan" in str(raised)
    # The worker must still own its own binding — not be rebound to the
    # dispatcher's task.
    bound = conn.execute(
        "SELECT task_id FROM execution_bindings WHERE profile='ornith'"
    ).fetchone()[0]
    assert bound == "t_legacy_child", bound
    assert task_row["previous_task"] == own_task





def test_advance_closes_binding_and_records_required_summary(monkeypatch):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()
    result = plan.plan(agent, "new", title="Finish", goal="finish")
    task_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]

    missing = plan.plan(agent, "advance")
    advanced = plan.plan(agent, "advance", summary="Finished the only step")

    assert missing == "ERROR: 'advance' requires summary"
    assert f"Task {task_id} Step 1 Approved by user. Plan complete." == advanced
    assert conn.execute("SELECT status FROM tasks WHERE id=?", (task_id,)).fetchone()[0] == "done"
    assert conn.execute("SELECT COUNT(*) FROM execution_bindings").fetchone()[0] == 0
    body = conn.execute(
        "SELECT body FROM task_comments WHERE task_id=? "
        "AND body LIKE '[plan-step-summary:%'",
        (task_id,),
    ).fetchone()[0]
    assert body == "[plan-step-summary:1] Finished the only step"


def test_handoff_replaces_current_step_summary_without_advancing(monkeypatch):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()
    plan.plan(
        agent, "new", title="Handoff", goal="resume safely"
    )
    task_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]

    assert plan.plan(agent, "handoff") == "ERROR: 'handoff' requires summary"
    plan.plan(agent, "handoff", summary="Initial scratch note")
    result = plan.plan(agent, "handoff", summary="Latest scratch note")

    assert "Latest scratch note" in result
    assert conn.execute(
        "SELECT task_stepno FROM tasks WHERE id=?", (task_id,)
    ).fetchone()[0] == 1
    rows = conn.execute(
        "SELECT body FROM task_comments WHERE task_id=? "
        "AND body LIKE '[plan-step-summary:%'",
        (task_id,),
    ).fetchall()
    assert [row[0] for row in rows] == [
        "[plan-step-summary:1] Latest scratch note"
    ]


def test_remind_never_labels_an_explicit_task_historical(monkeypatch):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()
    plan.plan(
        agent, "new", title="Work in progress", goal="finish it"
    )
    task_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]

    result = plan.plan(agent, "remind", task_id=task_id)

    assert "Task: Work in progress" in result
    assert "historical" not in result.casefold()


def test_remind_shows_only_goal_and_active_step(monkeypatch):
    """remind must not leak the other steps (Evan, 2026-09-14).

    A small model that sees every step loses track of which one it is on and
    starts working on the wrong one, so remind shows exactly one step and then
    points at `advance`.
    """
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()
    _GEN_TITLES[:] = ["first do this", "then do that"]
    plan.plan(
        agent,
        "new",
        title="Two-step plan",
        goal="ship it",
    )
    task_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]

    result = plan.plan(agent, "remind", task_id=task_id)

    assert "ship it" in result
    assert "first do this" in result
    assert "then do that" not in result
    assert "advance" in result


def test_continue_still_shows_every_step(monkeypatch):
    """`continue` keeps the full listing — it restores first-turn context."""
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()
    _GEN_TITLES[:] = ["first do this", "then do that"]
    plan.plan(
        agent,
        "new",
        title="Two-step plan",
        goal="ship it",
    )
    task_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]

    result = plan.plan(agent, "continue", task_id=task_id)

    assert "first do this" in result
    assert "then do that" in result


def test_continue_rebinds_session_and_agent_and_returns_step_summaries(monkeypatch):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    original = _Agent()
    _GEN_TITLES[:] = ["first", "second"]
    plan.plan(
        original, "new", title="Portable plan", goal="cross sessions"
    )
    task_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]
    plan.plan(original, "handoff", summary="Partial first step")
    plan.plan(
        original,
        "advance",
        summary="Completed first step in tools/a.py",
    )
    plan.plan(original, "handoff", summary="Started second step in tests/test_a.py")
    resumed = SimpleNamespace(
        profile_name="Ornith",
        agent_name="ornith",
        session_id="new-session",
        canonical_session_id="ignored",
        _session_db=_FlexibleSessionDB(),
        _session_temperature=None,
    )

    result = plan.plan(resumed, "continue", task_id=task_id)

    assert "Task: Portable plan" in result
    assert "Summary: Completed first step in tools/a.py" in result
    assert "Summary: Started second step in tests/test_a.py" in result
    assert "→ Step 2: second" in result
    bindings = conn.execute(
        "SELECT profile, root_session_id, task_id FROM execution_bindings"
    ).fetchall()
    assert [tuple(row) for row in bindings] == [
        ("ornith", "root:new-session", task_id)
    ]
    task = conn.execute(
        "SELECT assignee, session_id, task_stepno FROM tasks WHERE id=?", (task_id,)
    ).fetchone()
    assert tuple(task) == ("ornith", "new-session", 2)


def test_active_plan_compression_context_is_read_only_and_summary_aware(monkeypatch):
    from tools import plan_binding_adapter

    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()
    _GEN_TITLES[:] = ["inspect", "implement"]
    plan.plan(
        agent,
        "new",
        title="Compression plan",
        goal="survive provider failure",
    )
    task_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]
    plan.plan(agent, "handoff", summary="Inspection complete")
    before = [tuple(row) for row in conn.execute("SELECT * FROM execution_bindings")]

    contexts = plan_binding_adapter.active_plan_compression_context(agent)

    assert contexts is not None
    full, minimal, upcoming = contexts
    assert "Task: Compression plan" in full
    assert "Summary: Inspection complete" in full
    assert "Goal: survive provider failure" in minimal
    assert "Current step 1/2: inspect" in minimal
    assert "Summary: Inspection complete" in minimal
    # Upcoming-step reference (t_f5a8646c): the CURRENT step's text is the
    # step the session is about to walk — "inspect", not "implement".
    assert "inspect" in upcoming
    assert "implement" not in upcoming
    assert [tuple(row) for row in conn.execute("SELECT * FROM execution_bindings")] == before
    assert conn.execute("SELECT task_stepno FROM tasks WHERE id=?", (task_id,)).fetchone()[0] == 1


def test_continue_on_already_bound_plan_is_noop_and_steers_to_advance(monkeypatch):
    """Evan 2026-10-05: `continue` on a plan already bound to this session
    must NOT re-file the binding (no revision bump) and must steer the model
    to `advance`. Ornith's repeated `continue` calls raced the step-review
    gate: continue_plan recomputed revision = max(...)+1, so the pending
    review (filed at binding_revision 3) could never match the binding
    (revision 4)."""
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    agent = _Agent()
    plan.plan(
        agent, "new", title="No-op continue", goal="don't rebind"
    )
    task_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]
    before = [tuple(row) for row in conn.execute(
        "SELECT profile, root_session_id, task_id, revision FROM execution_bindings"
    )]

    result = plan.plan(agent, "continue", task_id=task_id)

    assert "ALREADY ACTIVE" in result
    assert "advance" in result
    after = [tuple(row) for row in conn.execute(
        "SELECT profile, root_session_id, task_id, revision FROM execution_bindings"
    )]
    assert after == before  # revision untouched, binding not re-filed


def test_schema_replaces_done_and_status_with_advance_summary_handoff_continue():
    properties = plan.PLAN_SCHEMA["parameters"]["properties"]
    commands = properties["command"]["enum"]

    assert "done" not in commands
    # 'status' exists only as the plan list filter (approved §(h)) — it
    # must never act as a state-toggle verb.
    assert "status" in properties
    assert "filter" in properties["status"]["description"].lower()
    assert {"advance", "handoff", "continue"}.issubset(commands)
    assert "files" in properties["summary"]["description"].lower()
    assert "advance" in properties["summary"]["description"]
    assert "handoff" in properties["summary"]["description"]
    assert "Unknown plan command 'done'" in plan.plan(_Agent(), "done")


# ---------------------------------------------------------------------------
# subject = full/heap compaction gate (Evan, 2026-09-18)
#
# The compressor reads `sessions.subject`; a change discards the Protected
# area (FULL compaction), an identical value keeps it (HEAP compaction, which
# leaves the cacheable prefix byte-stable).  So the subject has to track the
# Plan's ACTIVE STEP.  Before this, the four legacy writes lived only in the
# shadowed plan helpers, so the live adapter path never set a subject at
# all and the gate could never fire.
# ---------------------------------------------------------------------------


class _SubjectAgent(_Agent):
    """_Agent with a subject-recording session DB."""

    def __init__(self):
        self.subjects: list = []
        self.task_ids: list = []
        outer = self

        class _DB:
            def get_compression_root(self, session_id: str) -> str:
                return f"root:{session_id}"

            def set_session_subject(self, session_id, subject) -> None:
                outer.subjects.append(subject)

            def set_session_task_id(self, session_id, task_id) -> None:
                outer.task_ids.append(task_id)

        self._session_db = _DB()
        self.session_id = "subject-session"
        self.profile_name = "neo"
        self.agent_name = "neo"
        self.canonical_session_id = "subject-session"
        self._session_temperature = None
        self._plan_approval_timed_out = None

    def clarify_callback(self, *_args, **_kwargs) -> str:
        return "Approve"


def _start_plan(monkeypatch, agent, steps):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_a, **_k: '{"user_response":"Approve"}'
    )
    _GEN_TITLES[:] = list(steps)
    result = plan.plan(
        agent, "new", title="Subject plan", goal="gate the compaction"
    )
    assert result.startswith("TASK APPROVED (t_")
    return conn


def test_subject_tracks_the_active_step_and_changes_on_advance(monkeypatch):
    agent = _SubjectAgent()
    _start_plan(monkeypatch, agent, ["inspect", "implement", "verify"])

    # Activation named step 1.
    assert agent.subjects[-1] == "Subject plan: inspect"

    plan.plan(agent, "advance", summary="inspected")
    assert agent.subjects[-1] == "Subject plan: implement"

    plan.plan(agent, "advance", summary="implemented")
    assert agent.subjects[-1] == "Subject plan: verify"
    assert not getattr(agent, "_force_compression_after_plan_completion", False)

    # Every transition wrote a DIFFERENT value: each makes the next compaction full.
    assert len(set(agent.subjects)) == len(agent.subjects)


def test_step_awaiting_user_review_leaves_the_subject_alone(monkeypatch):
    """A pending user review must not fake a subject change.

    A no-op write would be harmless (same value = cache preserved), but a
    wrong value would trigger a needless full compaction, so nothing is
    written at all.
    """
    agent = _SubjectAgent()
    _start_plan(monkeypatch, agent, ["inspect", "implement"])
    assert agent.subjects[-1] == "Subject plan: inspect"
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_a, **_k: '{"user_response":""}'
    )

    result = plan.plan(agent, "advance", summary="claim only")

    assert "wait for verification" in result
    assert agent.subjects[-1] == "Subject plan: inspect"
    assert agent.subjects.count("Subject plan: implement") == 0


def test_closing_the_plan_clears_the_subject(monkeypatch):
    """No active Plan means no subject.

    A stale subject never changes again, so the Protected area would
    accumulate globals forever and never take a full compaction.
    """
    agent = _SubjectAgent()
    _start_plan(monkeypatch, agent, ["only step"])
    assert agent.subjects[-1] == "Subject plan: only step"

    plan.plan(agent, "advance", summary="finished")

    assert agent.subjects[-1] == ""
    assert getattr(agent, "_force_compression_after_plan_completion", False) is True


def test_final_advance_clears_session_task_and_remind_has_no_active_plan(monkeypatch):
    """A root Plan's last advance must leave no active-plan identity anywhere."""
    agent = _SubjectAgent()
    conn = _start_plan(monkeypatch, agent, ["only step"])
    task_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]
    # Compatibility state may still carry the Plan id from an older runtime.
    agent.task_ids.append(task_id)

    result = plan.plan(agent, "advance", summary="finished")

    assert result == f"Task {task_id} Step 1 Approved by user. Plan complete."
    assert agent.task_ids[-1] is None
    # The steering message is the point: no plan is active, so remind must
    # tell the caller how to claim one rather than just saying "no".
    assert plan.plan(agent, "remind") == (
        "ERROR: No active plan in this session. Run `plan continue <task_id>` "
        "with a valid task id to claim the task."
    )


def test_archiving_the_active_plan_requests_completion_compression(monkeypatch):
    agent = _SubjectAgent()
    conn = _start_plan(monkeypatch, agent, ["only step"])
    task_id = conn.execute("SELECT task_id FROM execution_bindings").fetchone()[0]

    result = plan.plan(agent, "archive", task_id=task_id)

    assert result == f"ARCHIVED: {task_id}"
    assert agent.subjects[-1] == ""
    assert agent.task_ids[-1] is None
    assert getattr(agent, "_force_compression_after_plan_completion", False) is True


# ---------------------------------------------------------------------------
# remind (no task_id) must NEVER auto-attach a plan this session did not
# claim: no binding means no active plan, full stop. It steers the worker to
# `plan continue <task_id>` when an assigned task is waiting, and fails
# otherwise. There is no reclaim and no fallback (Evan directive 2026-10-05).
# ---------------------------------------------------------------------------


def _plan_task(conn, task_id, *, assignee="neo", created_at, status="manual", title="Orphaned plan"):
    conn.execute(
        "INSERT INTO tasks (id, title, status, assignee, created_at, task_steps, "
        "task_stepno, task_goal, board) VALUES (?, ?, ?, ?, ?, ?, 1, ?, 'default')",
        (task_id, title, status, assignee, created_at, '["step one"]', "finish it"),
    )


def test_remind_without_task_id_and_no_active_plan_fails(monkeypatch):
    """No binding + no waiting task = plain failure. Never auto-attach."""
    from tools import plan_binding_adapter

    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    # An open plan row exists but belongs to no live binding: it must stay
    # untouched — remind has no reclaim path.
    _plan_task(conn, "t_orphan", created_at=int(time.time()))

    resumed = _SubjectAgent()
    resumed.session_id = "new-session"

    result = plan.plan(resumed, "remind")

    assert "No active plan in this session" in result
    assert "plan continue <task_id>" in result
    assert conn.execute("SELECT 1 FROM execution_bindings").fetchone() is None
    assert conn.execute(
        "SELECT status FROM tasks WHERE id='t_orphan'"
    ).fetchone()[0] == "manual"


def test_remind_steers_to_continue_for_unclaimed_dispatched_task(monkeypatch):
    from tools import plan_binding_adapter

    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    now = int(time.time())
    # A task assigned to this agent but still in a waiting state, no binding.
    _plan_task(conn, "t_await", created_at=now, status="blocked", title="Claim me")

    resumed = _SubjectAgent()
    resumed.session_id = "new-session"

    result = plan.plan(resumed, "remind")

    # It steers the worker to `continue`, it does NOT say "no plan / not real".
    assert "t_await" in result
    assert "plan continue t_await" in result
    assert "ERROR" not in result


def test_archive_without_task_id_and_no_active_plan_is_an_error(monkeypatch):
    """archive (no task_id) closes the ACTIVE plan only — never an orphan."""
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    # An orphaned open plan exists, but archive must NOT reach it.
    now = int(time.time())
    _plan_task(conn, "t_orphan", created_at=now, title="Wrong plan")

    resumed = _SubjectAgent()
    resumed.session_id = "new-session"

    result = plan.plan(resumed, "archive")

    assert result.startswith("ERROR: 'archive' requires task_id")
    assert conn.execute(
        "SELECT status FROM tasks WHERE id='t_orphan'"
    ).fetchone()[0] == "manual"



# ---------------------------------------------------------------------------
# remind must surface a claim that is still owed, and must never let a stored
# step position stand alone as "the current step".
# (bug 2026-10-05: fresh worker handed "Active Step 3" from a prior run)
# ---------------------------------------------------------------------------


def test_remind_flags_a_separate_plan_awaiting_claim(monkeypatch):
    """A claim owed on another row must be surfaced alongside the active step.

    The incident shape: an EARLIER session advanced the bound plan to step 3,
    and a second dispatched plan sits unclaimed. The stored step is shown, but
    the UNCLAIMED warning names `plan continue` as the only way to claim
    the waiting row (and confirms which plan is intended).
    """
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    now = int(time.time())
    # The ACTIVE plan, bound to this session (claimed by `continue`), with a
    # step position an earlier session advanced.
    _plan_task(conn, "t_active", created_at=now - 100, status="manual", title="Active plan")
    import json as _json

    conn.execute(
        "UPDATE tasks SET task_steps = ?, task_stepno = 3 WHERE id = 't_active'",
        (_json.dumps([f"step {i}" for i in range(1, 13)]),),
    )
    conn.execute(
        "INSERT INTO execution_bindings (profile, root_session_id, task_id, "
        "bound_at, updated_at) VALUES ('neo', 'root:new-session', 't_active', ?, ?)",
        (now, now),
    )
    # A second dispatched plan, still waiting to be claimed.
    _plan_task(conn, "t_wait", created_at=now, status="ready", title="Waiting plan")

    agent = _SubjectAgent()
    agent.session_id = "new-session"

    result = plan.plan(agent, "remind")

    assert "Active Step 3 of 12" in result
    assert "t_wait" in result
    assert "UNCLAIMED" in result
    assert "plan continue t_wait" in result


def test_delegated_plan_origin_stamps_creating_topic(monkeypatch):
    """A delegated plan created inside a group topic anchors its wake to that
    topic (profile:telegram:chat:thread), never the assignee's DM
    (t_c5ff6025). The creating path reuses tell's `_origin_topic_wake_target`
    resolver."""

    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    monkeypatch.setenv("USERNAME", "neo")
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "neo")
    monkeypatch.setattr(
        "hermes_cli.kanban._resolve_session_chat",
        lambda profile, session_id: ("telegram", "-1004406953125", "group", "6"),
    )
    import hermes_cli._subprocess_compat as _subproc

    monkeypatch.setattr(_subproc, "spawn_detached", lambda argv: None)

    agent = _Agent()

    delegated = plan.plan(
        agent, "new", title="Worker plan", goal="theirs",
        assignee="ornith",
    )
    assert delegated.startswith("ornith has been notified"), delegated
    child_id = conn.execute(
        "SELECT id FROM tasks WHERE assignee='ornith' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()[0]

    from hermes_cli.kanban_db import get_origin_routing

    origin = get_origin_routing(conn, child_id)
    assert origin["platform"] == "telegram"
    assert origin["chat_id"] == "-1004406953125"
    assert origin["thread_id"] == "6"
    assert origin["profile"] == "neo"
    # This dict is exactly what _deliver_kanban_notification consumes to
    # build the wake target `platform:chat_id:thread_id` for the creating
    # topic — the anchored delivery (t_c5ff6025).
    assert f"{origin['platform']}:{origin['chat_id']}:{origin['thread_id']}" == (
        "telegram:-1004406953125:6"
    )


def test_delegated_plan_origin_falls_back_to_session_pointer(monkeypatch):
    """A private-DM origin has no shared topic, so the origin stays the
    session pointer (platform='session') — the documented fallback."""

    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan, "clarify_tool", lambda *_args, **_kwargs: '{"user_response":"Approve"}'
    )
    monkeypatch.setenv("USERNAME", "neo")
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "neo")
    monkeypatch.setattr(
        "hermes_cli.kanban._resolve_session_chat",
        lambda profile, session_id: ("telegram", "8900123006", "private", ""),
    )
    import hermes_cli._subprocess_compat as _subproc

    monkeypatch.setattr(_subproc, "spawn_detached", lambda argv: None)

    agent = _Agent()
    agent._session_db = _FlexibleSessionDB()
    agent.session_id = "20260923_010101_abcdef"

    delegated = plan.plan(
        agent, "new", title="Worker plan", goal="theirs",
        assignee="ornith",
    )
    assert delegated.startswith("ornith has been notified"), delegated
    child_id = conn.execute(
        "SELECT id FROM tasks WHERE assignee='ornith' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()[0]

    from hermes_cli.kanban_db import get_origin_routing

    origin = get_origin_routing(conn, child_id)
    assert origin["platform"] == "session"
    assert origin["chat_id"] == "20260923_010101_abcdef"
    assert origin["thread_id"] == ""
    assert origin["profile"] == "neo"

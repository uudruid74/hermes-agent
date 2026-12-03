"""Plan fail with kind — §(b) routable block wiring (t_8d23f0ee step 7).

kind=dependency parks in todo, wakes nobody, auto-resumes when no unfinished
parents remain (recompute_ready). kind=needs_input routes the question to the
creator and stays blocked. kind=capability|transient surface to the reviewer
for re-disposition and stay blocked. Omitted kind keeps the legacy close-as-
failed behavior — it must NOT be merged into the routable kinds.
"""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from hermes_cli.kanban_db import SCHEMA_SQL
from tools import plan
from tools import plan_binding_adapter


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
        return "compression-root"

    def set_session_subject(self, *_a, **_kw):
        return None

    def set_session_mood(self, *_a, **_kw):
        return None


class _Agent:
    profile_name = "Neo"
    agent_name = "neo"
    session_id = "current-compression-child"
    canonical_session_id = "current-compression-child"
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


@pytest.fixture()
def env(monkeypatch):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan,
        "clarify_tool",
        lambda *_args, **_kwargs: '{"user_response":"Approve"}',
    )
    spawned = []

    def _spawn(cmd, *a, **kw):
        spawned.append(cmd)
        return None

    import hermes_cli._subprocess_compat as subproc

    monkeypatch.setattr(subproc, "spawn_detached", _spawn)
    return SimpleNamespace(conn=conn, spawned=spawned)


def _active_plan(env):
    """Create + approve a plan; returns (agent, task_id, status)."""
    agent = _Agent()
    result = plan.plan(
        agent, "new", title="Bound plan", goal="Work it"
    )
    assert result.startswith("TASK APPROVED (t_")
    task_id = env.conn.execute("SELECT id FROM tasks").fetchone()["id"]
    return agent, task_id


def _events(conn, task_id):
    return [
        dict(r)["kind"]
        for r in conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id",
            (task_id,),
        ).fetchall()
    ]


def _event_payloads(conn, task_id, kind):
    out = []
    for r in conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? "
        "ORDER BY id",
        (task_id, kind),
    ).fetchall():
        payload = r["payload"]
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (TypeError, ValueError):
                pass
        out.append(payload)
    return out


def test_fail_dependency_parks_in_todo_without_wake(env):
    agent, task_id = _active_plan(env)

    result = plan.plan(agent, "fail", reason="waiting on parent", kind="dependency")

    assert f"Task {task_id} parked as dependency" in result
    row = env.conn.execute(
        "SELECT status, block_kind FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    assert row["status"] == "todo"
    assert row["block_kind"] == "dependency"
    kinds = _events(env.conn, task_id)
    assert "dependency_wait" in kinds
    # Nobody woken: no review ask event, no send spawn.
    assert "review-clarify" not in kinds
    assert "review-blocked" not in kinds
    assert env.spawned == []


def test_fail_dependency_resumes_when_parents_done(env):
    agent, task_id = _active_plan(env)
    plan.plan(agent, "fail", reason="waiting", kind="dependency")

    from hermes_cli.kanban_db import recompute_ready

    # No unfinished parents remain → the same recompute that fires on a
    # parent completing promotes the parked task back to ready.
    promoted = recompute_ready(env.conn)
    status = env.conn.execute(
        "SELECT status FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()["status"]
    assert promoted >= 1
    assert status == "ready"


def test_fail_needs_input_routes_question_to_creator_and_stays_blocked(env):
    agent, task_id = _active_plan(env)

    result = plan.plan(
        agent, "fail", reason="need the deploy target", kind="needs_input"
    )

    assert f"Task {task_id} parked as needs_input" in result
    row = env.conn.execute(
        "SELECT status, block_kind FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    assert row["status"] == "blocked"
    assert row["block_kind"] == "needs_input"
    payloads = _event_payloads(env.conn, task_id, "review-clarify")
    assert payloads and "need the deploy target" in payloads[-1].get("text", "")
    # The ask wakes the creator (sticky dispatcher = the plan's creator).
    assert len(env.spawned) == 1
    assert "neo" in str(env.spawned[0])

    # Blocked for input is a human park — recompute must NOT promote it.
    from hermes_cli.kanban_db import recompute_ready

    assert recompute_ready(env.conn) == 0
    assert env.conn.execute(
        "SELECT status FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()["status"] == "blocked"


@pytest.mark.parametrize("kind", ["capability", "transient"])
def test_fail_capability_transient_surface_to_reviewer_and_stay_blocked(env, kind):
    agent, task_id = _active_plan(env)

    result = plan.plan(agent, "fail", reason=f"{kind} wall", kind=kind)

    assert f"Task {task_id} parked as {kind}" in result
    row = env.conn.execute(
        "SELECT status, block_kind FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    assert row["status"] == "blocked"
    assert row["block_kind"] == kind
    payloads = _event_payloads(env.conn, task_id, "review-blocked")
    assert payloads and f"{kind} wall" in payloads[-1].get("text", "")
    assert len(env.spawned) == 1
    assert "neo" in str(env.spawned[0])

    from hermes_cli.kanban_db import recompute_ready

    assert recompute_ready(env.conn) == 0


def test_fail_invalid_kind_rejected_no_state_change(env):
    agent, task_id = _active_plan(env)

    result = plan.plan(agent, "fail", reason="x", kind="bogus")

    assert result.startswith("ERROR:")
    row = env.conn.execute(
        "SELECT status, block_kind FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    assert row["status"] == "manual"
    assert row["block_kind"] is None
    assert env.spawned == []


def test_fail_without_kind_keeps_legacy_close(env):
    """Omitted kind must remain the legacy close-as-failed — not merged."""
    agent, task_id = _active_plan(env)

    result = plan.plan(agent, "fail", reason="gave up")

    assert result.startswith(f"Plan {task_id} failed")
    row = env.conn.execute(
        "SELECT status FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    assert row["status"] == "archived"
    assert "plan-failed" in _events(env.conn, task_id)
    assert env.spawned == []

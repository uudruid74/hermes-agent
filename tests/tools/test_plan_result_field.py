"""Plan advance/complete result field — proof-bearing text (t_8d23f0ee step 8).

`result` rides the summary's sibling channel: stored WHOLE and verbatim,
never truncated, never middle-cut — the 1024-char cap belongs to the
summary only. A 4K result must round-trip unchanged through remind (the
plan block render) and export (render_plan_spec).
"""

import sqlite3
from types import SimpleNamespace

import pytest

from hermes_cli.kanban_db import SCHEMA_SQL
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


def _active_plan(env, steps=("do it",)):
    agent = _Agent()
    _GEN_TITLES[:] = list(steps)
    result = plan.plan(
        agent, "new", title="Bound plan", goal="Work it"
    )
    assert result.startswith("TASK APPROVED (t_")
    task_id = env.conn.execute("SELECT id FROM tasks").fetchone()["id"]
    return agent, task_id


def _result_comments(conn, task_id):
    return [
        row["body"]
        for row in conn.execute(
            "SELECT body FROM task_comments WHERE task_id = ? "
            "AND body LIKE '[plan-step-result:%' ORDER BY id",
            (task_id,),
        ).fetchall()
    ]


FOUR_K = "A" * 4096


def test_result_4k_stored_whole_in_task_comment(env):
    agent, task_id = _active_plan(env)
    result = plan.plan(
        agent, "advance", summary="step one done", result=FOUR_K
    )
    assert not result.startswith("ERROR:")

    comments = _result_comments(env.conn, task_id)
    assert len(comments) == 1
    assert comments[0] == f"[plan-step-result:1] {FOUR_K}"


def test_result_4k_roundtrips_unchanged_through_remind_and_export(env):
    agent, task_id = _active_plan(env, steps=("first", "second"))
    plan.plan(agent, "advance", summary="step one done", result=FOUR_K)

    remind = plan.plan(agent, "remind")
    assert not remind.startswith("ERROR:")
    assert f"Previous step result: {FOUR_K}" in remind

    exported = plan.plan(agent, "export", task_id=task_id)
    assert not exported.startswith("ERROR:")
    assert f"**Result:** {FOUR_K}" in exported


def test_advance_without_result_writes_no_result_comment(env):
    agent, task_id = _active_plan(env)
    result = plan.plan(agent, "advance", summary="step one done")
    assert not result.startswith("ERROR:")
    assert _result_comments(env.conn, task_id) == []


def test_final_advance_completion_keeps_result(env):
    agent, task_id = _active_plan(env, steps=("only step",))
    result = plan.plan(agent, "advance", summary="done", result=FOUR_K)
    assert not result.startswith("ERROR:")

    assert _result_comments(env.conn, task_id) == [
        f"[plan-step-result:1] {FOUR_K}"
    ]


def test_summary_still_refuses_over_1024(env):
    agent, task_id = _active_plan(env)
    oversized = "x" * 1025
    result = plan.plan(agent, "advance", summary=oversized, result=FOUR_K)
    assert result.startswith("ERROR:")
    assert "1024" in result
    # Nothing written: no summary comment, no result comment, no pending review.
    assert _result_comments(env.conn, task_id) == []
    rows = env.conn.execute(
        "SELECT count(*) AS n FROM task_events "
        "WHERE task_id = ? AND kind = 'plan-step-review-pending'",
        (task_id,),
    ).fetchone()
    assert rows["n"] == 0


def test_schema_declares_result_stored_whole(env):
    properties = plan.PLAN_SCHEMA["parameters"]["properties"]
    assert "result" in properties
    desc = properties["result"]["description"].lower()
    assert "stored whole" in desc
    assert "never truncated" in desc

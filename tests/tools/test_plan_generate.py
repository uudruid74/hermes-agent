"""Plan new auto-generated steps — auxiliary planner path (t_8d23f0ee step 9).

plan new with no steps: the auxiliary planner (call_llm, task=plan_planner)
returns JSON steps + per-step expansions, which then flow through the SAME
_create_plan validation/storage path as plan import. Both paths must produce
the same object with the same hard limits (128-byte step titles, 2K
expansions, 2K goal, 12 steps) — refusals never truncate.
"""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from hermes_cli.kanban_db import SCHEMA_SQL
from hermes_cli.plan_limits import (
    PLAN_EXPANSION_MAX_CHARS,
    PLAN_GOAL_MAX_CHARS,
    PLAN_MAX_STEPS,
    PLAN_STEP_TITLE_MAX_BYTES,
)
from tools import plan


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


def _llm_response(payload: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))]
    )


_GOOD_STEPS = [
    {"title": "Implement widget", "expansion": "Build the widget per the spec."},
    {"title": "Test widget", "expansion": "Run the widget test suite."},
]


@pytest.fixture()
def env(monkeypatch):
    conn = _db()
    monkeypatch.setattr(plan, "_get_kanban_db", lambda board=None: conn)
    monkeypatch.setattr(
        plan,
        "clarify_tool",
        lambda *_args, **_kwargs: '{"user_response":"Approve"}',
    )
    calls = []
    monkeypatch.setattr(
        "agent.auxiliary_client.call_llm",
        lambda *a, **kw: calls.append(kw)
        or _llm_response(json.dumps({"steps": _GOOD_STEPS})),
    )
    return SimpleNamespace(conn=conn, llm_calls=calls)


def _task_row(env):
    rows = env.conn.execute("SELECT * FROM tasks").fetchall()
    assert len(rows) == 1, f"expected exactly 1 task, got {len(rows)}"
    return rows[0]


def _new(env, **kw):
    agent = _Agent()
    base = dict(title="Planned work", goal="Make it work")
    base.update(kw)
    return plan.plan(agent, "new", **base)


def _import_spec(tmp_path, titles, expansions, goal="Make it work", title="Planned work"):
    lines = [f"# {title}", "", goal, ""]
    for i, (t, e) in enumerate(zip(titles, expansions), 1):
        lines.append(f"## {t}")
        lines.append(e)
        lines.append("")
    path = tmp_path / "plan.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def test_new_without_steps_generates_via_aux_planner(env):
    result = _new(env)
    assert result.startswith("TASK APPROVED (t_")
    assert len(env.llm_calls) == 1
    assert env.llm_calls[0]["task"] == "plan_planner"
    row = _task_row(env)
    assert json.loads(row["task_steps"]) == [s["title"] for s in _GOOD_STEPS]
    assert json.loads(row["task_step_expansions"]) == [
        s["expansion"] for s in _GOOD_STEPS
    ]
    assert row["task_goal"] == "Make it work"
    assert "Spec:" in row["body"]
    for s in _GOOD_STEPS:
        assert s["expansion"] in row["body"]


def test_generated_and_import_paths_produce_same_object(env, tmp_path):
    # Generated path.
    new_result = _new(env)
    assert new_result.startswith("TASK APPROVED (t_")
    new_row = _task_row(env)

    # Hand-authored path with identical content.
    agent = _Agent()
    import_file = _import_spec(
        tmp_path,
        [s["title"] for s in _GOOD_STEPS],
        [s["expansion"] for s in _GOOD_STEPS],
    )
    import_result = plan.plan(agent, "import", file=import_file)
    assert import_result.startswith("TASK APPROVED (t_")
    rows = env.conn.execute("SELECT * FROM tasks").fetchall()
    assert len(rows) == 2
    import_row = rows[1]

    for field in ("title", "task_goal", "task_steps", "task_step_expansions", "body"):
        assert new_row[field] == import_row[field], (
            f"field {field} differs between generated and imported plans"
        )
    assert json.loads(new_row["task_steps"]) == json.loads(import_row["task_steps"])
    assert json.loads(new_row["task_step_expansions"]) == json.loads(
        import_row["task_step_expansions"]
    )


def test_generated_malformed_json_refused_no_write(env):
    from agent.auxiliary_client import call_llm  # noqa: F401

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "agent.auxiliary_client.call_llm",
        lambda *a, **kw: _llm_response("this is not json"),
    )
    try:
        result = _new(env)
        assert "malformed JSON" in result
        assert "could not generate steps" in result
        assert env.conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"] == 0
    finally:
        monkeypatch.undo()


def test_generated_llm_error_surfaces(env):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "agent.auxiliary_client.call_llm",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    try:
        result = _new(env)
        assert "LLM error: RuntimeError" in result
        assert env.conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"] == 0
    finally:
        monkeypatch.undo()


def test_generated_over_limit_step_count_refused(env):
    many = [{"title": f"step {i}", "expansion": "x"} for i in range(PLAN_MAX_STEPS + 1)]
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "agent.auxiliary_client.call_llm",
        lambda *a, **kw: _llm_response(json.dumps({"steps": many})),
    )
    try:
        result = _new(env)
        assert f"at most {PLAN_MAX_STEPS} steps" in result
        assert "SUBPLANS" in result
        assert env.conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"] == 0
    finally:
        monkeypatch.undo()


def test_generated_over_limit_title_refused(env):
    long_title = "x" * (PLAN_STEP_TITLE_MAX_BYTES + 1)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "agent.auxiliary_client.call_llm",
        lambda *a, **kw: _llm_response(
            json.dumps({"steps": [{"title": long_title, "expansion": "y"}]})
        ),
    )
    try:
        result = _new(env)
        assert f"limit is {PLAN_STEP_TITLE_MAX_BYTES}" in result
        assert env.conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"] == 0
    finally:
        monkeypatch.undo()


def test_generated_over_limit_expansion_refused(env):
    long_expansion = "y" * (PLAN_EXPANSION_MAX_CHARS + 1)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "agent.auxiliary_client.call_llm",
        lambda *a, **kw: _llm_response(
            json.dumps({"steps": [{"title": "t", "expansion": long_expansion}]})
        ),
    )
    try:
        result = _new(env)
        assert f"limit is {PLAN_EXPANSION_MAX_CHARS}" in result
        assert env.conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"] == 0
    finally:
        monkeypatch.undo()


def test_goal_over_limit_refused_even_with_generated_steps(env):
    goal = "g" * (PLAN_GOAL_MAX_CHARS + 1)
    result = _new(env, goal=goal)
    assert "'goal' is" in result
    assert env.conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"] == 0


def test_explicit_steps_bypass_generator(env):
    result = _new(env, steps=["hand authored"])
    assert result.startswith("TASK APPROVED (t_")
    assert env.llm_calls == []
    row = _task_row(env)
    assert json.loads(row["task_steps"]) == ["hand authored"]
    assert row["task_step_expansions"] is None


def test_aux_generator_returns_empty_steps_refused(env):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "agent.auxiliary_client.call_llm",
        lambda *a, **kw: _llm_response(json.dumps({"steps": []})),
    )
    try:
        result = _new(env)
        assert "returned no steps" in result
        assert env.conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"] == 0
    finally:
        monkeypatch.undo()

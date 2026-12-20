"""t_d8e4bfa8 — a re-claim that bumps the binding revision must re-stamp the
pending review payload, or `plan review` deadlocks forever.

Live repro (t_325c2300, 2026-12-20): worker files `plan advance 5` at
binding revision 8; gateway restart kills the session; the worker runs
`plan continue` to re-claim — `execution_bindings.revision` bumps 8 → 10;
the pending review event still carries `binding_revision=8`. `advance`'s
pending fast-path deliberately mutates nothing (Evan 2026-09-29), and
`review_plan_step` asserts the pending payload's revision against the
current binding → `BindingRevisionConflict: expected revision 8, found
10`, retriable forever. No command could resolve the review.
"""

from __future__ import annotations

import json
import sqlite3

from hermes_cli import execution_bindings as bindings
from hermes_cli import kanban_db as kb


def _insert_task(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    status: str = "manual",
    steps: tuple[str, ...] = ("first", "second"),
    step_no: int | None = 1,
) -> None:
    conn.execute(
        """
        INSERT INTO tasks (
            id, title, status, assignee, created_at, task_steps, task_stepno,
            task_goal, previous_task, plan_kind, pre_approved, board
        ) VALUES (?, ?, ?, 'tester', 1, ?, ?, 'goal', NULL, 'normal', 0, 'default')
        """,
        (task_id, task_id, status, json.dumps(list(steps)), step_no),
    )
    conn.commit()


def _key() -> bindings.ExecutionKey:
    return bindings.ExecutionKey(profile="ornith", root_session_id="worker-session")


def _file_pending_review(conn, task_id: str, key, revision: int) -> None:
    """Insert a plan-step-review-pending event with an explicit revision."""
    conn.execute(
        """
        INSERT INTO task_events (task_id, kind, payload, created_at)
        VALUES (?, 'plan-step-review-pending', ?, 1)
        """,
        (
            task_id,
            json.dumps(
                {
                    "profile": key.profile,
                    "root_session_id": key.root_session_id,
                    "binding_revision": revision,
                    "step": 1,
                    "summary": "step summary under review",
                    "result": "",
                    "worker": key.profile,
                }
            ),
        ),
    )
    conn.commit()


def _pending_payload(conn, task_id: str) -> dict:
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? "
        "AND kind = 'plan-step-review-pending' ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    assert row is not None
    return json.loads(row["payload"])


def test_review_succeeds_after_reclaim_bumps_revision(tmp_path):
    """The deadlock repro: review after continue must not raise RevisionConflict."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_deadlock", step_no=1)
        original = bindings.bootstrap_worker_binding(conn, _key(), "t_deadlock")
        # Worker files the review at the then-current revision...
        assert original.revision == 1
        _file_pending_review(conn, "t_deadlock", _key(), original.revision)

        # ...gateway restart kills the claim; the worker re-claims via
        # continue — same key here, but the revision counter re-bumps.
        rebound = bindings.continue_plan(
            conn, _key(), "t_deadlock",
            actor="ornith", session_id="worker-session",
        )
        # The repro shape: revision moved under the pending review.
        # (bootstrap=1 → continue's max(prior)+1 re-asserts 2.)
        assert rebound.revision >= original.revision

        # Before the fix this raised BindingRevisionConflict("expected
        # revision 1, found 2") — now the reviewer's approve goes through.
        result = bindings.review_plan_step(
            conn,
            task_id="t_deadlock",
            decision="approved",
            reviewer="gopher",
        )
        assert result.reviewed_step == 1

        # The pending event's payload was re-stamped in-flight, not just
        # tolerated: the durable record now matches the live binding.
        payload = _pending_payload(conn, "t_deadlock")
        assert payload["binding_revision"] == rebound.revision
        assert payload["root_session_id"] == "worker-session"
        assert payload["profile"] == "ornith"
        # Review content untouched.
        assert payload["summary"] == "step summary under review"
        assert payload["step"] == 1


def test_review_succeeds_after_reclaim_changes_session_key(tmp_path):
    """A continue from a DIFFERENT session re-keys the binding; the pending
    event must be re-stamped so the reviewer's rebuilt key finds the row."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_rekey", step_no=1)
        original = bindings.bootstrap_worker_binding(conn, _key(), "t_rekey")
        _file_pending_review(conn, "t_rekey", _key(), original.revision)

        new_key = bindings.ExecutionKey(
            profile="ornith", root_session_id="fresh-session"
        )
        rebound = bindings.continue_plan(
            conn, new_key, "t_rekey",
            actor="ornith", session_id="fresh-session",
        )
        assert rebound.revision > original.revision

        result = bindings.review_plan_step(
            conn,
            task_id="t_rekey",
            decision="denied",
            reviewer="gopher",
            reason="re-vouch the summary after the re-claim",
        )
        assert result.reviewed_step == 1
        payload = _pending_payload(conn, "t_rekey")
        assert payload["root_session_id"] == "fresh-session"
        assert payload["binding_revision"] == rebound.revision


def test_restamp_preserves_step_and_summary_fields(tmp_path):
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_fields", step_no=1)
        original = bindings.bootstrap_worker_binding(conn, _key(), "t_fields")
        _file_pending_review(conn, "t_fields", _key(), original.revision)

        bindings.continue_plan(
            conn, _key(), "t_fields",
            actor="ornith", session_id="worker-session",
        )

        payload = _pending_payload(conn, "t_fields")
        assert payload["step"] == 1
        assert payload["summary"] == "step summary under review"
        assert payload["worker"] == "ornith"
        assert payload["result"] == ""


def test_restamp_skips_when_payload_already_current(tmp_path):
    """A no-op continue (same key, revision unchanged by the early return)
    must not rewrite a payload that already matches — no spurious churn."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_noop", step_no=1)
        current = bindings.bootstrap_worker_binding(conn, _key(), "t_noop")

        def _count_revision_stamp() -> int:
            row = conn.execute(
                "SELECT payload FROM task_events WHERE task_id='t_noop' "
                "AND kind='plan-step-review-pending' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            assert row is not None
            return json.loads(row["payload"])["binding_revision"]

        # The already-bound early return path: continue is a no-op and the
        # helper must leave a matching payload byte-identical.
        payload_row = conn.execute(
            "SELECT COUNT(*) FROM task_events WHERE task_id='t_noop' "
            "AND kind='plan-step-review-pending'"
        ).fetchone()[0]
        assert payload_row == 0

        # Direct kernel call: correctly-stamped payload → no rewrite.
        conn.execute(
            """
            INSERT INTO task_events (task_id, kind, payload, created_at)
            VALUES ('t_noop', 'plan-step-review-pending', ?, 1)
            """,
            (
                json.dumps(
                    {
                        "profile": "ornith",
                        "root_session_id": "worker-session",
                        "binding_revision": current.revision,
                        "step": 1,
                        "summary": "s",
                        "result": "",
                        "worker": "ornith",
                    }
                ),
            ),
        )
        conn.commit()
        before_json = conn.execute(
            "SELECT payload FROM task_events WHERE task_id='t_noop' "
            "AND kind='plan-step-review-pending' ORDER BY id DESC LIMIT 1"
        ).fetchone()["payload"]
        bindings._restamp_pending_review_binding(
            conn, "t_noop", _key(), current.revision
        )
        after_json = conn.execute(
            "SELECT payload FROM task_events WHERE task_id='t_noop' "
            "AND kind='plan-step-review-pending' ORDER BY id DESC LIMIT 1"
        ).fetchone()["payload"]
        assert before_json == after_json
        assert _count_revision_stamp() == current.revision


def test_restamp_without_pending_review_is_a_noop(tmp_path):
    """continue with no pending review must not create or touch events."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_nopending", step_no=1)
        bindings.bootstrap_worker_binding(conn, _key(), "t_nopending")
        bindings.continue_plan(
            conn, _key(), "t_nopending",
            actor="ornith", session_id="worker-session",
        )
        count = conn.execute(
            "SELECT COUNT(*) FROM task_events WHERE task_id='t_nopending' "
            "AND kind LIKE 'plan-step-review%'"
        ).fetchone()[0]
        assert count == 0

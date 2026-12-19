"""Contract tests for the authoritative Plan execution-binding kernel."""

from __future__ import annotations

import json
import os
import sqlite3
import time

import pytest

from hermes_cli import execution_bindings as bindings
from hermes_cli import kanban_db as kb

# A PID that is alive on this host (this pytest process itself). Used by the
# live-worker refusal tests: _pid_alive on our own pid is deterministically
# True, so no sleeping subprocess is needed.
_LIVE_PID = os.getpid()


def _insert_task(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    status: str = "manual",
    previous_task: str | None = None,
    steps: tuple[str, ...] = ("first",),
    step_no: int | None = 1,
    pre_approved: bool = False,
    plan_kind: str = "normal",
) -> None:
    conn.execute(
        """
        INSERT INTO tasks (
            id, title, status, assignee, created_at, task_steps, task_stepno,
            task_goal, previous_task, plan_kind, pre_approved, board
        ) VALUES (?, ?, ?, 'tester', 1, ?, ?, 'goal', ?, ?, ?, 'default')
        """,
        (
            task_id,
            task_id,
            status,
            json.dumps(list(steps)),
            step_no,
            previous_task,
            plan_kind,
            int(pre_approved),
        ),
    )
    conn.commit()


def _approve(conn: sqlite3.Connection, plan_id: str) -> None:
    conn.execute(
        """
        INSERT INTO plan_authorizations (
            plan_id, board, kind, state, plan_digest, execution_task_id,
            requested_at, approved_at, revision
        ) VALUES (?, 'default', 'manual', 'approved', ?, ?, 1, 2, 1)
        """,
        (plan_id, "a" * 64, plan_id),
    )
    conn.commit()


def _key() -> bindings.ExecutionKey:
    return bindings.ExecutionKey(profile="wintermute", root_session_id="root-session")


def test_fresh_schema_has_execution_binding_table_and_index(tmp_path):
    with kb.connect(tmp_path / "kanban.db") as conn:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        indexes = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }

    assert "execution_bindings" in tables
    assert "idx_execution_bindings_task" in indexes


def test_worker_bootstrap_is_idempotent_but_conflicts_fail_closed(tmp_path):
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_worker", status="running")
        _insert_task(conn, "t_other", status="running")

        first = bindings.bootstrap_worker_binding(conn, _key(), "t_worker")
        second = bindings.bootstrap_worker_binding(conn, _key(), "t_worker")

        assert first == second
        assert first.task_id == "t_worker"
        assert first.revision == 1

        with pytest.raises(bindings.ActiveTaskConflict):
            bindings.bootstrap_worker_binding(conn, _key(), "t_other")

        assert bindings.require_binding(conn, _key()).task_id == "t_worker"


def test_bootstrap_rejects_missing_or_closed_task(tmp_path):
    with kb.connect(tmp_path / "kanban.db") as conn:
        with pytest.raises(bindings.InvalidTaskState):
            bindings.bootstrap_worker_binding(conn, _key(), "t_missing")

        _insert_task(conn, "t_done", status="done", step_no=None)
        with pytest.raises(bindings.InvalidTaskState):
            bindings.bootstrap_worker_binding(conn, _key(), "t_done")


def test_plan_activation_requires_durable_approval(tmp_path):
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_plan", status="blocked")

        with pytest.raises(bindings.PlanAuthorizationRequired):
            bindings.activate_plan(
                conn,
                _key(),
                "t_plan",
                expected_parent_task_id=None,
                expected_revision=None,
            )

        _approve(conn, "t_plan")
        active = bindings.activate_plan(
            conn,
            _key(),
            "t_plan",
            expected_parent_task_id=None,
            expected_revision=None,
        )

        task = conn.execute(
            "SELECT status, block_kind, previous_task FROM tasks WHERE id='t_plan'"
        ).fetchone()
        assert active.task_id == "t_plan"
        assert active.revision == 1
        assert dict(task) == {
            "status": "manual",
            "block_kind": None,
            "previous_task": None,
        }


def test_explicit_nested_activation_requires_exact_parent_and_revision(tmp_path):
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_parent")
        _insert_task(conn, "t_child", status="blocked")
        _approve(conn, "t_child")
        parent = bindings.bootstrap_worker_binding(conn, _key(), "t_parent")

        with pytest.raises(bindings.ActiveTaskConflict):
            bindings.activate_plan(
                conn,
                _key(),
                "t_child",
                expected_parent_task_id=None,
                expected_revision=parent.revision,
            )
        with pytest.raises(bindings.BindingRevisionConflict):
            bindings.activate_plan(
                conn,
                _key(),
                "t_child",
                expected_parent_task_id="t_parent",
                expected_revision=parent.revision + 1,
            )

        child = bindings.activate_plan(
            conn,
            _key(),
            "t_child",
            expected_parent_task_id="t_parent",
            expected_revision=parent.revision,
        )
        row = conn.execute(
            "SELECT previous_task, status FROM tasks WHERE id='t_child'"
        ).fetchone()

        assert child.task_id == "t_child"
        assert child.revision == parent.revision + 1
        assert dict(row) == {"previous_task": "t_parent", "status": "manual"}


def test_approved_review_changes_step_and_binding_revision(tmp_path):
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_plan", steps=("first", "second"))
        current = bindings.bootstrap_worker_binding(conn, _key(), "t_plan")

        pending = bindings.advance_plan(
            conn,
            _key(),
            expected_task_id="t_plan",
            expected_revision=current.revision,
            summary="verified first",
            actor="Wintermute",
        )
        assert pending.step_no == 1
        assert pending.binding_revision == current.revision

        result = bindings.review_plan_step(
            conn,
            task_id="t_plan",
            decision="approved",
            reviewer="Neo",
        )

        assert result.closed is False
        assert result.next_step_no == 2
        assert result.next_step == "second"
        assert result.binding_revision == current.revision + 1
        assert conn.execute(
            "SELECT task_stepno FROM tasks WHERE id='t_plan'"
        ).fetchone()[0] == 2


@pytest.mark.parametrize(
    ("outcome", "expected_status", "event_kind"),
    [
        ("done", "done", "plan-completed"),
        ("failed", "archived", "plan-failed"),
        ("test-complete", "archived", "plan-test-complete"),
    ],
)
def test_every_terminal_outcome_restores_the_same_parent(
    tmp_path, outcome, expected_status, event_kind
):
    with kb.connect(tmp_path / f"{outcome}.db") as conn:
        _insert_task(conn, "t_parent")
        _insert_task(conn, "t_child", previous_task="t_parent")
        parent = bindings.bootstrap_worker_binding(conn, _key(), "t_parent")
        conn.execute(
            "UPDATE execution_bindings SET task_id='t_child', revision=? "
            "WHERE profile=? AND root_session_id=?",
            (parent.revision + 1, _key().profile, _key().root_session_id),
        )
        conn.commit()
        child = bindings.require_binding(conn, _key())

        result = bindings.close_plan(
            conn,
            _key(),
            expected_task_id="t_child",
            expected_revision=child.revision,
            outcome=outcome,
            reason="controlled" if outcome == "failed" else None,
            actor="Wintermute",
        )

        assert result.closed is True
        assert result.restored_task_id == "t_parent"
        restored = bindings.require_binding(conn, _key())
        assert restored.task_id == "t_parent"
        assert restored.revision == child.revision + 1
        assert conn.execute(
            "SELECT status FROM tasks WHERE id='t_child'"
        ).fetchone()[0] == expected_status
        assert conn.execute(
            "SELECT 1 FROM task_events WHERE task_id='t_child' AND kind=?",
            (event_kind,),
        ).fetchone()


def test_final_advance_closes_root_and_removes_binding(tmp_path, monkeypatch):
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_plan")
        current = bindings.bootstrap_worker_binding(conn, _key(), "t_plan")
        transaction_states: list[bool] = []
        monkeypatch.setattr(
            "hermes_cli.kanban._notify_kanban_status_change",
            lambda *_args, **_kwargs: transaction_states.append(conn.in_transaction),
        )

        pending = bindings.advance_plan(
            conn,
            _key(),
            expected_task_id="t_plan",
            expected_revision=current.revision,
            summary="verified final step",
            actor="Wintermute",
        )
        assert pending.closed is False
        result = bindings.review_plan_step(
            conn,
            task_id="t_plan",
            decision="approved",
            reviewer="Neo",
        )

        assert result.closed is True
        assert result.restored_task_id is None
        assert bindings.get_binding(conn, _key()) is None
        row = conn.execute(
            "SELECT status, task_stepno FROM tasks WHERE id='t_plan'"
        ).fetchone()
        assert row["status"] == "done"
        assert row["task_stepno"] is None
        assert transaction_states == [False]


def test_root_close_notifies_only_after_transaction_commits(tmp_path, monkeypatch):
    """Notification must never run while close_plan owns the Kanban write lock."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_root")
        current = bindings.bootstrap_worker_binding(conn, _key(), "t_root")
        transaction_states: list[bool] = []
        monkeypatch.setattr(
            "hermes_cli.kanban._notify_kanban_status_change",
            lambda *_args, **_kwargs: transaction_states.append(conn.in_transaction),
        )

        result = bindings.close_plan(
            conn,
            _key(),
            expected_task_id="t_root",
            expected_revision=current.revision,
            outcome="failed",
            reason="controlled failure",
            actor="Wintermute",
        )

        assert result.closed is True
        assert result.restored_task_id is None
        assert transaction_states == [False]


def test_stale_compare_and_set_does_not_mutate_plan(tmp_path):
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_plan", steps=("first", "second"))
        current = bindings.bootstrap_worker_binding(conn, _key(), "t_plan")

        with pytest.raises(bindings.BindingRevisionConflict):
            bindings.advance_plan(
                conn,
                _key(),
                expected_task_id="t_plan",
                expected_revision=current.revision + 1,
                summary="stale summary",
                actor="Wintermute",
            )

        assert conn.execute(
            "SELECT task_stepno FROM tasks WHERE id='t_plan'"
        ).fetchone()[0] == 1
        assert bindings.require_binding(conn, _key()) == current


def test_event_failure_rolls_back_task_binding_comment_and_event(tmp_path, monkeypatch):
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_plan", steps=("first", "second"))
        current = bindings.bootstrap_worker_binding(conn, _key(), "t_plan")

        def fail_event(*_args, **_kwargs):
            raise RuntimeError("injected event failure")

        monkeypatch.setattr(bindings, "_append_event", fail_event)
        with pytest.raises(RuntimeError, match="injected event failure"):
            bindings.advance_plan(
                conn,
                _key(),
                expected_task_id="t_plan",
                expected_revision=current.revision,
                summary="must roll back",
                actor="Wintermute",
            )

        assert conn.execute(
            "SELECT task_stepno FROM tasks WHERE id='t_plan'"
        ).fetchone()[0] == 1
        assert bindings.require_binding(conn, _key()) == current
        assert conn.execute(
            "SELECT COUNT(*) FROM task_comments WHERE task_id='t_plan'"
        ).fetchone()[0] == 0


def test_continue_archived_plan_reactivates_and_logs_event(tmp_path):
    """Evan 2026-09-13: `continue` must revive a fail/test-complete-archived
    plan into the caller's current session as status manual, and log a
    plan-continued event so the resurrection is visible in the audit trail."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_archived", status="archived",
                     steps=("first", "second"), step_no=2)

        result = bindings.continue_plan(
            conn, _key(), "t_archived",
            actor="Ornith", session_id="session-2",
        )

        assert result.task_id == "t_archived"
        row = conn.execute(
            "SELECT status, assignee, session_id, task_stepno FROM tasks WHERE id='t_archived'"
        ).fetchone()
        assert row["status"] == "manual"
        assert row["assignee"] == "Ornith"
        assert row["session_id"] == "session-2"
        assert row["task_stepno"] == 2  # resumes at the failed step

        event = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id='t_archived' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert event["kind"] == "plan-continued"
        payload = json.loads(event["payload"])
        assert payload["from_status"] == "archived"
        assert payload["actor"] == "Ornith"
        assert payload["session_id"] == "session-2"


def test_continue_rejects_terminal_done_status(tmp_path):
    """Done plans stay closed — continue must not resurrect completed work."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_done", status="done", step_no=None)

        with pytest.raises(bindings.InvalidTaskState, match="cannot continue"):
            bindings.continue_plan(
                conn, _key(), "t_done",
                actor="Ornith", session_id="session-2",
            )


def test_continue_blocked_plan_converts_to_manual_and_rebinds(tmp_path):
    """Evan 2026-09-21: `continue` must accept a blocked plan — convert it to
    manual and bind it to the caller's current session (live handoff from the
    kanban blocked pool to an active Telegram-watchable session)."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_blocked", status="blocked",
                     steps=("first", "second"), step_no=1)

        result = bindings.continue_plan(
            conn, _key(), "t_blocked",
            actor="Neo", session_id="session-live",
        )

        assert result.task_id == "t_blocked"
        row = conn.execute(
            "SELECT status, assignee, session_id, task_stepno FROM tasks WHERE id='t_blocked'"
        ).fetchone()
        assert row["status"] == "manual"       # blocked → manual conversion
        assert row["assignee"] == "Neo"
        assert row["session_id"] == "session-live"
        assert row["task_stepno"] == 1

        event = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id='t_blocked' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert event["kind"] == "plan-continued"
        payload = json.loads(event["payload"])
        assert payload["from_status"] == "blocked"


# ---------------------------------------------------------------------------
# Plan close completion side-effects (t_7acfa6ee) — the plan path must reuse
# complete_task's completion machinery, not hand-write status='done'.
# ---------------------------------------------------------------------------

def _scratch_workspace(root, task_id):
    """Create a managed-looking git workspace with uncommitted changes."""
    import subprocess as sp

    ws = root / "workspaces" / task_id
    ws.mkdir(parents=True)
    sp.run(["git", "init", "-q"], cwd=ws, check=True)
    (ws / "result.txt").write_text("deliverable\n")
    return ws


def test_plan_root_close_auto_commits_workspace_and_cleans_up(
    tmp_path, monkeypatch
):
    """A root plan closed `done` runs the SAME completion side-effects as
    kanban_complete: the workspace is auto-committed and the scratch
    workspace is cleaned up. Before t_7acfa6ee, `_close_plan_in_txn`
    wrote status='done' by hand and the side-effects never ran."""
    import subprocess as sp

    ws = _scratch_workspace(tmp_path, "t_root")
    cleaned: list[str] = []
    monkeypatch.setattr(
        "hermes_cli.kanban_db._is_managed_scratch_path",
        lambda p: True,
    )
    # Cleanup deletion is orthogonal here (complete_task already owns its
    # contract); no-op it so the workspace survives for git verification.
    monkeypatch.setattr(
        "hermes_cli.kanban_db._cleanup_workspace",
        lambda conn_, task_id: cleaned.append(task_id),
    )
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_root")
        conn.execute(
            "UPDATE tasks SET workspace_kind='scratch', workspace_path=? "
            "WHERE id='t_root'",
            (str(ws),),
        )
        conn.commit()
        current = bindings.bootstrap_worker_binding(conn, _key(), "t_root")
        monkeypatch.setattr(
            "hermes_cli.kanban._notify_kanban_status_change",
            lambda *_a, **_kw: None,
        )

        bindings.close_plan(
            conn,
            _key(),
            expected_task_id="t_root",
            expected_revision=current.revision,
            outcome="done",
            reason=None,
            actor="Wintermute",
        )

        # Auto-commit ran: the deliverable is committed in the workspace.
        log = sp.run(
            ["git", "-C", str(ws), "log", "--oneline"],
            capture_output=True, text=True, check=True,
        ).stdout
        assert log.strip(), "plan close never committed the workspace"

        # The completion machinery ran: cleanup was invoked for this task.
        assert cleaned == ["t_root"]

        # The hand-written UPDATE is the ONLY status write; the completion
        # machinery must not have blocked it — status is done.
        assert conn.execute(
            "SELECT status FROM tasks WHERE id='t_root'"
        ).fetchone()[0] == "done"


def test_continue_running_dead_run_rebounds(
    tmp_path, monkeypatch
):
    """Bug 2026-12-19-plan-continue-refuses-running-but-unbound: `continue`
    IS the reset. A gateway restart leaves the plan row status=running with
    a dead run (no binding, dead worker pid, stale heartbeat). Continue
    must take over: close the orphaned run as reclaimed, release the claim,
    re-bind to the caller, and land back in manual."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_orphan", status="running", steps=("one", "two"),
                     step_no=1)
        # Orphaned-run shape (t_c2474c63 repro): worker gone, heartbeat stale.
        conn.execute(
            "UPDATE tasks SET worker_pid = NULL, last_heartbeat_at = 1, "
            "current_run_id = 77, claim_lock = 'cl' WHERE id = 't_orphan'"
        )
        conn.execute(
            "INSERT INTO task_runs (id, task_id, status, started_at, "
            "claim_lock, last_heartbeat_at) "
            "VALUES (77, 't_orphan', 'running', 1, 'cl', 1)"
        )
        conn.commit()

        result = bindings.continue_plan(
            conn, _key(), "t_orphan",
            actor="Neo", session_id="session-2",
        )

        assert result.task_id == "t_orphan"
        row = conn.execute(
            "SELECT status, assignee, session_id, claim_lock, worker_pid, "
            "current_run_id FROM tasks WHERE id='t_orphan'"
        ).fetchone()
        assert row["status"] == "manual"
        assert row["assignee"] == "Neo"
        assert row["session_id"] == "session-2"
        assert row["claim_lock"] is None
        assert row["worker_pid"] is None
        assert row["current_run_id"] is None
        # The orphaned run is closed, not left dangling for the dispatcher.
        run = conn.execute(
            "SELECT status, outcome FROM task_runs WHERE id=77"
        ).fetchone()
        assert run["status"] == "reclaimed"
        assert run["outcome"] == "reclaimed"
        # Audit trail: reclaimed event + plan-continued from running.
        kinds = [r["kind"] for r in conn.execute(
            "SELECT kind FROM task_events WHERE task_id='t_orphan' ORDER BY id"
        ).fetchall()]
        assert "reclaimed" in kinds
        assert kinds[-1] == "plan-continued"
        last = conn.execute(
            "SELECT payload FROM task_events WHERE task_id='t_orphan' "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert json.loads(last["payload"])["from_status"] == "running"


def test_continue_running_live_claim_refused(tmp_path, monkeypatch):
    """A running plan with a LIVE claim is never taken over: fresh heartbeat
    blocks even with a dead pid — continue must not reach under a working
    worker; the dispatcher reclaims on its own schedule."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_live", status="running")
        fresh_hb = int(time.time()) - 30
        conn.execute(
            "UPDATE tasks SET worker_pid = NULL, last_heartbeat_at = ?, "
            "current_run_id = 5 WHERE id = 't_live'",
            (fresh_hb,),
        )
        conn.commit()

        with pytest.raises(bindings.InvalidTaskState, match="live claim"):
            bindings.continue_plan(
                conn, _key(), "t_live",
                actor="Neo", session_id="session-2",
            )
        # Refusal is non-destructive.
        row = conn.execute(
            "SELECT status, last_heartbeat_at FROM tasks WHERE id='t_live'"
        ).fetchone()
        assert row["status"] == "running"
        assert row["last_heartbeat_at"] == fresh_hb


def test_continue_running_live_pid_refused(tmp_path):
    """A living worker process blocks takeover even with a stale heartbeat —
    the pid check is the last liveness fact and it is authoritative."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_alivepid", status="running")
        conn.execute(
            "UPDATE tasks SET worker_pid = ?, last_heartbeat_at = 1 "
            "WHERE id = 't_alivepid'",
            (_LIVE_PID,),
        )
        conn.commit()

        with pytest.raises(bindings.InvalidTaskState, match="live claim"):
            bindings.continue_plan(
                conn, _key(), "t_alivepid",
                actor="Neo", session_id="session-2",
            )
        assert conn.execute(
            "SELECT status FROM tasks WHERE id='t_alivepid'"
        ).fetchone()["status"] == "running"


def test_continue_running_pending_wake_refused(tmp_path):
    """A wake still inside its pickup window owns the claim (t_a801f1576
    zombie-wake family): takeover would double-fire the wake next tick."""
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_wake", status="running")
        now = int(time.time())
        conn.execute(
            "UPDATE tasks SET worker_pid = NULL, last_heartbeat_at = NULL, "
            "current_run_id = 9 WHERE id = 't_wake'"
        )
        conn.execute(
            "INSERT INTO task_runs (id, task_id, status, started_at) "
            "VALUES (9, 't_wake', 'running', ?)",
            (now - 10,),
        )
        conn.execute(
            "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
            "VALUES ('t_wake', 9, 'wake_fired', '{}', ?)",
            (now - 10,),
        )
        conn.commit()

        with pytest.raises(bindings.InvalidTaskState, match="live claim"):
            bindings.continue_plan(
                conn, _key(), "t_wake",
                actor="Neo", session_id="session-2",
            )
        assert conn.execute(
            "SELECT status FROM tasks WHERE id='t_wake'"
        ).fetchone()["status"] == "running"


def test_plan_close_with_parent_restore_does_not_complete_side_effects(
    tmp_path, monkeypatch
):
    """A child close that RESTORES a parent keeps the lineage alive —
    no completion side-effects fire on the closing child."""
    import subprocess as sp

    ws = _scratch_workspace(tmp_path, "t_child")
    with kb.connect(tmp_path / "kanban.db") as conn:
        _insert_task(conn, "t_parent")
        _insert_task(conn, "t_child", previous_task="t_parent")
        conn.execute(
            "UPDATE tasks SET workspace_kind='scratch', workspace_path=? "
            "WHERE id='t_child'",
            (str(ws),),
        )
        conn.commit()
        parent = bindings.bootstrap_worker_binding(conn, _key(), "t_parent")
        conn.execute(
            "UPDATE execution_bindings SET task_id='t_child', revision=? "
            "WHERE profile=? AND root_session_id=?",
            (parent.revision + 1, _key().profile, _key().root_session_id),
        )
        conn.commit()
        child = bindings.require_binding(conn, _key())
        monkeypatch.setattr(
            "hermes_cli.kanban._notify_kanban_status_change",
            lambda *_a, **_kw: None,
        )

        result = bindings.close_plan(
            conn,
            _key(),
            expected_task_id="t_child",
            expected_revision=child.revision,
            outcome="done",
            reason=None,
            actor="Wintermute",
        )

        assert result.closed is True
        assert result.restored_task_id == "t_parent"
        # Parent-restore close: workspace NOT auto-committed (still dirty).
        status = sp.run(
            ["git", "-C", str(ws), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout
        assert status.strip(), "parent-restore close must not complete the child"

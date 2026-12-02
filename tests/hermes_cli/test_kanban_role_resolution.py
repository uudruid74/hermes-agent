"""Table-driven tests for dispatch-time role resolution — spec §(k).

The design (2026-11-14-plan-creator-approver-field.md §(k)) fixes:

    creator  : explicit > agent-in-charge > (AIC == worker ? "user" : AIC)
    reviewer : explicit > (yolo ? worker : creator)
               > (reviewer == worker ? "user" : reviewer)
    worker   : assignee

Roles are resolved once at dispatch, stored on the row, and NEVER recomputed
afterwards — a worker-authored plan has creator == worker with a *different*
reviewer, and "user" is a legal value for both roles, so no inference over
profile names can recover the stored values.
"""

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, "/home/ekl/.hermes/hermes-agent")

from hermes_cli import kanban_db as kb

BOARD = "hermes-agent"


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    # Boostrap the real schema (board_state included) so create_task has the
    # full column set it needs.
    c.executescript(kb.SCHEMA_SQL)
    yield c
    c.close()


def _set_aic(conn, agent, board=BOARD):
    conn.execute(
        "INSERT OR REPLACE INTO board_state (key, value) VALUES (?, ?)",
        (f"aic:{board}", agent),
    )


def _resolve(conn, *, board=BOARD, assignee=None, creator=None, reviewer=None,
             yolo=False, actor=None):
    return kb.resolve_dispatch_roles(
        conn,
        board=board,
        assignee=assignee,
        creator=creator,
        reviewer=reviewer,
        yolo=yolo,
        actor=actor,
    )


# ---------------------------------------------------------------------------
# creator: explicit > AIC > (AIC == worker ? "user" : AIC)
# ---------------------------------------------------------------------------

def test_creator_explicit_wins_over_aic(conn):
    _set_aic(conn, "zephyr")
    assert _resolve(conn, assignee="neo", creator="wintermute") == (
        "wintermute", "wintermute",
    )


def test_creator_defaults_to_aic(conn):
    _set_aic(conn, "zephyr")
    assert _resolve(conn, assignee="neo") == ("zephyr", "zephyr")


def test_creator_user_when_aic_is_worker(conn):
    _set_aic(conn, "neo")
    assert _resolve(conn, assignee="neo") == ("user", "user")


def test_creator_falls_back_to_actor_when_no_aic(conn):
    assert _resolve(conn, assignee="neo", actor="gopher") == (
        "gopher", "gopher",
    )


def test_creator_user_when_no_aic_and_no_actor(conn):
    assert _resolve(conn, assignee="neo") == ("user", "user")


def test_creator_explicit_user_is_legal(conn):
    _set_aic(conn, "zephyr")
    assert _resolve(conn, assignee="neo", creator="user") == (
        "user", "user",
    )


# ---------------------------------------------------------------------------
# reviewer: explicit > (yolo ? worker : creator) > (reviewer == worker ? "user" : reviewer)
# ---------------------------------------------------------------------------

def test_reviewer_explicit_wins_over_creator(conn):
    _set_aic(conn, "zephyr")
    assert _resolve(conn, assignee="neo", reviewer="wintermute") == (
        "zephyr", "wintermute",
    )


def test_reviewer_defaults_to_creator(conn):
    _set_aic(conn, "zephyr")
    assert _resolve(conn, assignee="neo") == ("zephyr", "zephyr")


def test_reviewer_user_when_creator_is_worker(conn):
    # Worker-authored plan: creator == worker, reviewer must NOT be the worker.
    assert _resolve(conn, assignee="neo", creator="neo") == (
        "neo", "user",
    )


def test_reviewer_explicit_worker_is_legal(conn):
    # Explicitly set otherwise — worker MAY review (explicit wins).
    assert _resolve(conn, assignee="neo", creator="zephyr", reviewer="neo") == (
        "zephyr", "neo",
    )


def test_reviewer_yolo_sets_worker(conn):
    _set_aic(conn, "zephyr")
    assert _resolve(conn, assignee="neo", yolo=True) == (
        "zephyr", "neo",
    )


def test_reviewer_explicit_wins_over_yolo(conn):
    _set_aic(conn, "zephyr")
    assert _resolve(conn, assignee="neo", yolo=True, reviewer="wintermute") == (
        "zephyr", "wintermute",
    )


def test_reviewer_user_when_creator_user(conn):
    assert _resolve(conn, assignee="neo") == ("user", "user")


# ---------------------------------------------------------------------------
# worker == assignee — persisted roles are read back from the row
# ---------------------------------------------------------------------------

def test_create_task_persists_resolved_roles(conn):
    _set_aic(conn, "zephyr")
    with conn:
        task_id = kb.create_task(
            conn,
            title="matrix",
            assignee="neo",
            board=BOARD,
            created_by="gopher",
        )
    row = conn.execute(
        "SELECT creator, reviewer, assignee FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    assert (row["creator"], row["reviewer"], row["assignee"]) == (
        "zephyr", "zephyr", "neo",
    )


def test_create_task_explicit_roles_win(conn):
    _set_aic(conn, "zephyr")
    with conn:
        task_id = kb.create_task(
            conn,
            title="matrix",
            assignee="neo",
            board=BOARD,
            created_by="gopher",
            creator="wintermute",
            reviewer="wintermute",
        )
    row = conn.execute(
        "SELECT creator, reviewer FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    assert (row["creator"], row["reviewer"]) == ("wintermute", "wintermute")


def test_create_task_yolo_reviewer_is_worker(conn):
    _set_aic(conn, "zephyr")
    with conn:
        task_id = kb.create_task(
            conn,
            title="matrix",
            assignee="neo",
            board=BOARD,
            created_by="gopher",
            yolo=True,
        )
    row = conn.execute(
        "SELECT creator, reviewer FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    assert (row["creator"], row["reviewer"]) == ("zephyr", "neo")


def test_create_task_worker_authored_plan_roles(conn):
    # The two reasons the roles are STORED, never re-derived:
    # 1. creator == worker but reviewer != worker.
    # 2. "user" is a legal value for both.
    with conn:
        task_id = kb.create_task(
            conn,
            title="matrix",
            assignee="neo",
            board=BOARD,
            created_by="neo",
            creator="neo",
        )
    row = conn.execute(
        "SELECT creator, reviewer FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    assert (row["creator"], row["reviewer"]) == ("neo", "user")

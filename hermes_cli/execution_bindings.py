"""Authoritative execution binding and manual Plan lifecycle kernel.

The consolidated Kanban database owns active-task identity.  Session rows own
transcript lineage only; callers must resolve a stable lineage root before
constructing :class:`ExecutionKey`.  Environment variables are bootstrap
inputs, never read fallbacks.

Only this module mutates ``execution_bindings`` or combines a binding change
with a manual Plan lifecycle transition.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import sqlite3
import time
from typing import Literal, Optional

from hermes_cli.kanban_db import kanban_db_path, write_txn


class ExecutionBindingError(RuntimeError):
    """Base class for deterministic execution-binding failures."""


class BindingNotFound(ExecutionBindingError):
    """No durable binding exists for the requested execution key."""


class ActiveTaskConflict(ExecutionBindingError):
    """A different task is already bound to this execution lineage."""


class BindingRevisionConflict(ExecutionBindingError):
    """The caller acted on a stale execution-binding revision."""


class InvalidTaskState(ExecutionBindingError):
    """The target task is missing or cannot participate in this transition."""


class PlanAuthorizationRequired(ExecutionBindingError):
    """A manual Plan has no durable approved authorization."""


class PlanStateUnavailable(ExecutionBindingError):
    """The authoritative binding or strict session lineage could not be read."""


@dataclass(frozen=True)
class ExecutionKey:
    profile: str
    root_session_id: str


def identity_for_agent(agent) -> ExecutionKey:
    """Resolve an agent to its normalized, compression-stable execution key."""
    profile = getattr(agent, "profile_name", None)
    session_id = getattr(agent, "session_id", None)
    session_db = getattr(agent, "_session_db", None)
    if not isinstance(profile, str) or not profile.strip():
        raise PlanStateUnavailable("agent profile is unavailable")
    if not isinstance(session_id, str) or not session_id.strip():
        raise PlanStateUnavailable("agent session is unavailable")
    if session_db is None:
        raise PlanStateUnavailable("agent session database is unavailable")
    try:
        root_session_id = session_db.get_compression_root(session_id)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        raise PlanStateUnavailable("strict compression lineage is unavailable") from exc
    return ExecutionKey(profile=profile.strip().casefold(), root_session_id=root_session_id)


@dataclass(frozen=True)
class ExecutionBinding:
    profile: str
    root_session_id: str
    task_id: str
    revision: int
    bound_at: int
    updated_at: int


@dataclass(frozen=True)
class PlanStepResult:
    task_id: str
    step_no: Optional[int]
    next_step: Optional[str]
    closed: bool
    restored_task_id: Optional[str]
    binding_revision: Optional[int]


@dataclass(frozen=True)
class PendingStepReview:
    event_id: int
    task_id: str
    step_no: int
    summary: str
    result: str
    worker: str
    profile: str
    root_session_id: str
    binding_revision: int


@dataclass(frozen=True)
class PlanReviewResult:
    task_id: str
    reviewed_step: int
    next_step_no: Optional[int]
    next_step: Optional[str]
    closed: bool
    restored_task_id: Optional[str]
    binding_revision: Optional[int]
    decision: Literal["approved", "denied"]
    auto_approve_enabled: bool = False


PlanOutcome = Literal["done", "failed", "test-complete"]
_EXECUTABLE_BOOTSTRAP_STATUSES = frozenset({"manual", "running"})


def _validate_key(key: ExecutionKey) -> None:
    if not isinstance(key, ExecutionKey):
        raise TypeError("key must be an ExecutionKey")
    if not key.profile or not key.profile.strip():
        raise ValueError("execution profile must not be empty")
    if not key.root_session_id or not key.root_session_id.strip():
        raise ValueError("root_session_id must not be empty")


def _binding_from_row(row: sqlite3.Row) -> ExecutionBinding:
    return ExecutionBinding(
        profile=str(row["profile"]),
        root_session_id=str(row["root_session_id"]),
        task_id=str(row["task_id"]),
        revision=int(row["revision"]),
        bound_at=int(row["bound_at"]),
        updated_at=int(row["updated_at"]),
    )


def _get_binding_row(
    conn: sqlite3.Connection, key: ExecutionKey
) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT profile, root_session_id, task_id, revision, bound_at, updated_at "
        "FROM execution_bindings WHERE profile = ? AND root_session_id = ?",
        (key.profile, key.root_session_id),
    ).fetchone()


def get_binding(
    conn: sqlite3.Connection, key: ExecutionKey
) -> Optional[ExecutionBinding]:
    """Read the sole durable binding for ``key`` without inferring a fallback."""
    _validate_key(key)
    row = _get_binding_row(conn, key)
    return _binding_from_row(row) if row is not None else None


def resolve_active_for_agent(
    agent, board: Optional[str] = None
) -> Optional[ExecutionBinding]:
    """Read the sole runtime binding without environment/session fallback."""
    key = identity_for_agent(agent)
    try:
        conn = sqlite3.connect(str(kanban_db_path(board)))
        conn.row_factory = sqlite3.Row
        try:
            return get_binding(conn, key)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise PlanStateUnavailable("execution binding database is unavailable") from exc


def require_binding(conn: sqlite3.Connection, key: ExecutionKey) -> ExecutionBinding:
    """Return the durable binding or raise a typed fail-closed error."""
    binding = get_binding(conn, key)
    if binding is None:
        raise BindingNotFound(
            f"no active task for {key.profile}:{key.root_session_id}"
        )
    return binding


def _task_row(conn: sqlite3.Connection, task_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None:
        raise InvalidTaskState(f"task {task_id} does not exist")
    return row


def _append_event(
    conn: sqlite3.Connection,
    task_id: str,
    kind: str,
    *,
    payload: Optional[dict] = None,
    now: Optional[int] = None,
) -> None:
    conn.execute(
        "INSERT INTO task_events (task_id, kind, payload, created_at) "
        "VALUES (?, ?, ?, ?)",
        (
            task_id,
            kind,
            json.dumps(payload, sort_keys=True, separators=(",", ":"))
            if payload is not None
            else None,
            int(time.time()) if now is None else now,
        ),
    )


def _binding_payload(key: ExecutionKey, revision: int) -> dict:
    return {
        "profile": key.profile,
        "root_session_id": key.root_session_id,
        "binding_revision": revision,
    }


def _set_step_summary(
    conn: sqlite3.Connection,
    task_id: str,
    step_no: int,
    summary: str,
    *,
    actor: str,
    now: int,
) -> None:
    """Replace the stored summary for one Plan step.

    The summary is stored WHOLE and verbatim (Evan, 2026-10-25): the
    reviewer's approve/deny verdict and the run's token measurements both
    require reading exactly what the worker wrote — "Do not cut out the
    middle." The old 240-char middle-cut stored holes while the full text
    only survived in task_events payloads (run 7: 10/10 summaries cut).

    This one function is the choke point for every summary write —
    ``advance`` (claim and proof paths), ``handoff``, and plan closure all
    route through it. Size is bounded at the tool door
    (``plan_limits.summary_text_error``: 1024 chars, refused never
    truncated); the choke re-checks so no future door can smuggle oversized
    text past it.
    """
    from hermes_cli.plan_limits import summary_text_error

    oversize = summary_text_error(summary)
    if oversize:
        raise ValueError(oversize)
    summary = summary or ""
    marker = f"[plan-step-summary:{step_no}] "
    row = conn.execute(
        "SELECT id FROM task_comments WHERE task_id = ? AND body LIKE ?",
        (task_id, f"{marker}%"),
    ).fetchone()
    body = marker + summary
    if row is None:
        conn.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) "
            "VALUES (?, ?, ?, ?)",
            (task_id, actor, body, now),
        )
    else:
        conn.execute(
            "UPDATE task_comments SET author = ?, body = ?, created_at = ? "
            "WHERE id = ?",
            (actor, body, now, row["id"]),
        )


def plan_step_summaries(conn: sqlite3.Connection, task_id: str) -> dict[int, str]:
    """Return the stored summary for each Plan step."""
    summaries = {}
    rows = conn.execute(
        "SELECT body FROM task_comments WHERE task_id = ? "
        "AND body LIKE '[plan-step-summary:%' ORDER BY id",
        (task_id,),
    ).fetchall()
    prefix = "[plan-step-summary:"
    for row in rows:
        marker, separator, summary = row["body"].partition("] ")
        step = marker.removeprefix(prefix)
        if separator and step.isdigit():
            summaries[int(step)] = summary
    return summaries


def plan_step_denials(conn: sqlite3.Connection, task_id: str) -> dict[int, str]:
    """Return the latest denial reason for each Plan step, keyed by step no.

    Denials are stored as ``[plan-step-denial:N] <reason>`` task comments —
    the same durable channel step summaries ride (Evan, 2026-10-09): an
    unanswered "why was my step rejected" must survive the full-compaction
    rewrite, and the plan block is the Protected region that does.
    """
    denials: dict[int, str] = {}
    rows = conn.execute(
        "SELECT body FROM task_comments WHERE task_id = ? "
        "AND body LIKE '[plan-step-denial:%' ORDER BY id",
        (task_id,),
    ).fetchall()
    prefix = "[plan-step-denial:"
    for row in rows:
        marker, separator, reason = row["body"].partition("] ")
        step = marker.removeprefix(prefix)
        if separator and step.isdigit():
            denials[int(step)] = reason  # later rows win: latest denial
    return denials


def _set_step_result(
    conn: sqlite3.Connection,
    task_id: str,
    step_no: int,
    result: str,
    *,
    actor: str,
    now: int,
) -> None:
    """Replace the stored result for one Plan step.

    ``result`` is the proof-bearing text (commit hashes, test counts,
    command output) and is stored WHOLE and verbatim — never truncated,
    never middle-cut. Unlike ``summary`` there is no 1024-char cap (the
    spec's use case is raw command output); the choke exists only to keep
    it off the summary channel so the reviewer-facing claim stays short.
    Mirrors ``_set_step_summary`` so it rides the same durable channel
    (task comments = the Protected plan block, survives full compaction).
    """
    result = result or ""
    if not result:
        return
    marker = f"[plan-step-result:{step_no}] "
    row = conn.execute(
        "SELECT id FROM task_comments WHERE task_id = ? AND body LIKE ?",
        (task_id, f"{marker}%"),
    ).fetchone()
    body = marker + result
    if row is None:
        conn.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) "
            "VALUES (?, ?, ?, ?)",
            (task_id, actor, body, now),
        )
    else:
        conn.execute(
            "UPDATE task_comments SET author = ?, body = ?, created_at = ? "
            "WHERE id = ?",
            (actor, body, now, row["id"]),
        )


def plan_step_results(conn: sqlite3.Connection, task_id: str) -> dict[int, str]:
    """Return the stored result for each Plan step, keyed by step no."""
    results: dict[int, str] = {}
    rows = conn.execute(
        "SELECT body FROM task_comments WHERE task_id = ? "
        "AND body LIKE '[plan-step-result:%' ORDER BY id",
        (task_id,),
    ).fetchall()
    prefix = "[plan-step-result:"
    for row in rows:
        marker, separator, result = row["body"].partition("] ")
        step = marker.removeprefix(prefix)
        if separator and step.isdigit():
            results[int(step)] = result
    return results


def _set_step_denial(
    conn: sqlite3.Connection,
    task_id: str,
    step_no: int,
    reason: str,
    *,
    actor: str,
    now: int,
) -> None:
    """Replace the stored denial reason for one Plan step.

    Mirrors ``_set_step_summary`` so a denial rides the same durable channel:
    a fresh denial REPLACES the previous one for the same step (latest wins).

    Stored VERBATIM, never cut (the run-7 forensics: a verdict truncated
    mid-directive made the worker re-derive the missing rules from memory
    every cycle). Input is bounded upstream by the review command's
    1024-char reason cap (``plan_binding_adapter.cmd_review``).
    """
    marker = f"[plan-step-denial:{step_no}] "
    row = conn.execute(
        "SELECT id FROM task_comments WHERE task_id = ? AND body LIKE ?",
        (task_id, f"{marker}%"),
    ).fetchone()
    body = marker + reason
    if row is None:
        conn.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) "
            "VALUES (?, ?, ?, ?)",
            (task_id, actor, body, now),
        )
    else:
        conn.execute(
            "UPDATE task_comments SET author = ?, body = ?, created_at = ? "
            "WHERE id = ?",
            (actor, body, now, row["id"]),
        )


def _clear_step_denial(
    conn: sqlite3.Connection, task_id: str, step_no: int
) -> None:
    """Drop the stored denial reason for one Plan step.

    Used by the review-approve path: the step passed review, so its denial
    no longer rides the Protected plan block.
    """
    marker = f"[plan-step-denial:{step_no}] "
    conn.execute(
        "DELETE FROM task_comments WHERE task_id = ? AND body LIKE ?",
        (task_id, f"{marker}%"),
    )


def bootstrap_worker_binding(
    conn: sqlite3.Connection,
    key: ExecutionKey,
    task_id: str,
) -> ExecutionBinding:
    """Persist one verified dispatcher assignment as the lineage binding.

    Repeating the exact bootstrap is idempotent.  A different existing task is
    a hard conflict: worker environment never overwrites durable state.
    """
    _validate_key(key)
    if not task_id:
        raise ValueError("task_id must not be empty")
    now = int(time.time())
    with write_txn(conn):
        task = _task_row(conn, task_id)
        if task["status"] not in _EXECUTABLE_BOOTSTRAP_STATUSES:
            raise InvalidTaskState(
                f"task {task_id} is not executable (status: {task['status']})"
            )
        existing_row = _get_binding_row(conn, key)
        if existing_row is not None:
            existing = _binding_from_row(existing_row)
            if existing.task_id == task_id:
                return existing
            raise ActiveTaskConflict(
                f"{key.profile}:{key.root_session_id} is already bound to "
                f"{existing.task_id}, not {task_id}"
            )
        conn.execute(
            "INSERT INTO execution_bindings "
            "(profile, root_session_id, task_id, revision, bound_at, updated_at) "
            "VALUES (?, ?, ?, 1, ?, ?)",
            (key.profile, key.root_session_id, task_id, now, now),
        )
        _append_event(
            conn,
            task_id,
            "execution-bound",
            payload={**_binding_payload(key, 1), "source": "worker-bootstrap"},
            now=now,
        )
        stored_row = _get_binding_row(conn, key)
        if stored_row is None:
            raise ExecutionBindingError("worker binding disappeared after insert")
        return _binding_from_row(stored_row)


def _authorization_is_valid(conn: sqlite3.Connection, task: sqlite3.Row) -> bool:
    if bool(task["pre_approved"]) and task["plan_kind"] == "debug":
        return True
    row = conn.execute(
        "SELECT state, execution_task_id FROM plan_authorizations WHERE plan_id = ?",
        (task["id"],),
    ).fetchone()
    return bool(
        row is not None
        and row["state"] == "approved"
        and row["execution_task_id"] == task["id"]
    )


def activate_plan(
    conn: sqlite3.Connection,
    key: ExecutionKey,
    plan_id: str,
    *,
    expected_parent_task_id: Optional[str],
    expected_revision: Optional[int],
) -> ExecutionBinding:
    """Activate one approved Plan and bind it atomically.

    Ambient state never implies nesting: when a binding exists, the caller must
    provide its exact task ID and revision as the expected parent.
    """
    _validate_key(key)
    if not plan_id:
        raise ValueError("plan_id must not be empty")
    now = int(time.time())
    with write_txn(conn):
        plan = _task_row(conn, plan_id)
        if not _authorization_is_valid(conn, plan):
            raise PlanAuthorizationRequired(
                f"plan {plan_id} has no approved durable authorization"
            )
        if plan["status"] not in {"blocked", "manual"}:
            raise InvalidTaskState(
                f"plan {plan_id} cannot activate from status {plan['status']}"
            )
        if plan["status"] == "blocked" and plan["block_kind"] not in {
            None,
            "approval",
        }:
            raise InvalidTaskState(
                f"plan {plan_id} is blocked for {plan['block_kind']}, not approval"
            )

        current_row = _get_binding_row(conn, key)
        current = _binding_from_row(current_row) if current_row is not None else None
        if current is not None and current.task_id == plan_id:
            if expected_parent_task_id not in {None, plan["previous_task"]}:
                raise ActiveTaskConflict(
                    f"plan {plan_id} is already active with a different parent"
                )
            if expected_revision is not None and expected_revision != current.revision:
                raise BindingRevisionConflict(
                    f"expected revision {expected_revision}, found {current.revision}"
                )
            return current

        if current is None:
            if expected_parent_task_id is not None:
                raise ActiveTaskConflict(
                    f"expected parent {expected_parent_task_id}, but no task is bound"
                )
            if expected_revision is not None:
                raise BindingRevisionConflict(
                    f"expected revision {expected_revision}, but no binding exists"
                )
            new_revision = 1
            conn.execute(
                "INSERT INTO execution_bindings "
                "(profile, root_session_id, task_id, revision, bound_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    key.profile,
                    key.root_session_id,
                    plan_id,
                    new_revision,
                    now,
                    now,
                ),
            )
        else:
            if expected_parent_task_id != current.task_id:
                raise ActiveTaskConflict(
                    f"active task is {current.task_id}; explicit parent was "
                    f"{expected_parent_task_id or 'not supplied'}"
                )
            if expected_revision != current.revision:
                raise BindingRevisionConflict(
                    f"expected revision {expected_revision}, found {current.revision}"
                )
            parent = _task_row(conn, current.task_id)
            if parent["status"] not in {"manual", "running", "blocked"}:
                raise InvalidTaskState(
                    f"parent {current.task_id} is not executable "
                    f"(status: {parent['status']})"
                )
            new_revision = current.revision + 1
            updated = conn.execute(
                "UPDATE execution_bindings SET task_id = ?, revision = ?, updated_at = ? "
                "WHERE profile = ? AND root_session_id = ? "
                "AND task_id = ? AND revision = ?",
                (
                    plan_id,
                    new_revision,
                    now,
                    key.profile,
                    key.root_session_id,
                    current.task_id,
                    current.revision,
                ),
            ).rowcount
            if updated != 1:
                raise BindingRevisionConflict("execution binding changed during activation")
            _append_event(
                conn,
                current.task_id,
                "execution-suspended",
                payload={
                    **_binding_payload(key, new_revision),
                    "child_task_id": plan_id,
                },
                now=now,
            )

        changed = conn.execute(
            "UPDATE tasks SET status = 'manual', block_kind = NULL, previous_task = ?, "
            "clarify_flag = NULL "
            "WHERE id = ? AND status IN ('blocked', 'manual')",
            (expected_parent_task_id, plan_id),
        ).rowcount
        if changed != 1:
            raise InvalidTaskState(f"plan {plan_id} changed during activation")
        _append_event(
            conn,
            plan_id,
            "plan-activated",
            payload={
                **_binding_payload(key, new_revision),
                "previous_task": expected_parent_task_id,
            },
            now=now,
        )
        stored_row = _get_binding_row(conn, key)
        if stored_row is None:
            raise ExecutionBindingError("plan binding disappeared after activation")
        return _binding_from_row(stored_row)


def _assert_expected_binding(
    conn: sqlite3.Connection,
    key: ExecutionKey,
    expected_task_id: str,
    expected_revision: int,
) -> ExecutionBinding:
    current = require_binding(conn, key)
    if current.task_id != expected_task_id:
        raise ActiveTaskConflict(
            f"active task is {current.task_id}, not {expected_task_id}"
        )
    if current.revision != expected_revision:
        raise BindingRevisionConflict(
            f"expected revision {expected_revision}, found {current.revision}"
        )
    return current


def _steps_for_task(task: sqlite3.Row) -> tuple[list[str], int]:
    try:
        steps = json.loads(task["task_steps"] or "[]")
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise InvalidTaskState(f"task {task['id']} has invalid task_steps") from exc
    if not isinstance(steps, list) or not steps or not all(
        isinstance(step, str) and step for step in steps
    ):
        raise InvalidTaskState(f"task {task['id']} has no valid steps")
    try:
        # NULL task_stepno = fresh/unstarted plan (e.g. a reviewer reset that
        # wiped progress): continue binds it and starts at step 1. The legacy
        # adapter path (`stepno or 1`) and cmd_remind's unbound message already
        # assume this semantics; t_a63a4220 (2026-10-09) wedged when the
        # binding layer instead treated NULL as fatal and the worker could
        # never claim the plan. A stepno only *ends* NULL via close_plan after
        # a done/failed/test-complete plan — and those statuses are rejected
        # by the caller before reaching here.
        start_at = 1 if task["task_stepno"] is None else int(task["task_stepno"])
    except (TypeError, ValueError) as exc:
        raise InvalidTaskState(f"task {task['id']} has invalid task_stepno {task['task_stepno']!r}") from exc
    if not 1 <= start_at <= len(steps):
        raise InvalidTaskState(
            f"task {task['id']} step {start_at} is outside 1..{len(steps)}"
        )
    return steps, start_at


def _close_plan_in_txn(
    conn: sqlite3.Connection,
    key: ExecutionKey,
    current: ExecutionBinding,
    *,
    outcome: PlanOutcome,
    reason: Optional[str],
    actor: str,
    status_note: Optional[str] = None,
    result_note: Optional[str] = None,
) -> PlanStepResult:
    task = _task_row(conn, current.task_id)
    if task["status"] != "manual":
        raise InvalidTaskState(
            f"plan {current.task_id} is not active (status: {task['status']})"
        )
    steps, step_no = _steps_for_task(task)
    step_title = steps[step_no - 1]
    now = int(time.time())

    if outcome == "done":
        terminal_status = "done"
        event_kind = "plan-completed"
        note = f"Step {step_no} complete"
    elif outcome == "failed":
        terminal_status = "archived"
        event_kind = "plan-failed"
        note = f"FAILED at Step {step_no}: {step_title}. {reason or 'unspecified'}"
    else:
        terminal_status = "archived"
        event_kind = "plan-test-complete"
        note = f"TEST COMPLETE at Step {step_no}: {step_title}."

    if outcome == "done" and status_note:
        _set_step_summary(
            conn,
            current.task_id,
            step_no,
            status_note,
            actor=actor,
            now=now,
        )
    if outcome == "done" and result_note:
        _set_step_result(
            conn,
            current.task_id,
            step_no,
            result_note,
            actor=actor,
            now=now,
        )
    conn.execute(
        "INSERT INTO task_comments (task_id, author, body, created_at) "
        "VALUES (?, ?, ?, ?)",
        (current.task_id, actor, note, now),
    )
    # NULL-tolerant CAS (bug 2026-10-25): NULL task_stepno reads as Step 1 per
    # _steps_for_task — a fail->continue plan reaches close in exactly that
    # state and must not wedge ("changed during closure").
    changed = conn.execute(
        "UPDATE tasks SET status = ?, completed_at = ?, task_stepno = NULL "
        "WHERE id = ? AND status = 'manual' "
        "AND (task_stepno = ? OR task_stepno IS NULL)",
        (terminal_status, now, current.task_id, step_no),
    ).rowcount
    if changed != 1:
        raise InvalidTaskState(f"plan {current.task_id} changed during closure")
    _append_event(
        conn,
        current.task_id,
        event_kind,
        payload={
            **_binding_payload(key, current.revision),
            "outcome": outcome,
            "step": step_no,
            "step_title": step_title,
            **({"reason": reason} if reason else {}),
        },
        now=now,
    )

    previous_task_id = task["previous_task"]
    if previous_task_id:
        parent = _task_row(conn, previous_task_id)
        # Ownership guard (Evan, 2026-09-29).  A parent Plan is restored onto
        # the WHOLE (profile, root_session_id) key, so restoring a parent the
        # closing task does not belong with hands that task to the wrong
        # agent.  Legacy rows created before delegated plans were barred from
        # nesting still carry a cross-agent `previous_task`; closing the child
        # would rebind the worker to the creator's plan (observed live:
        # ornith was restored onto a zephyr-assigned task).  Only an
        # unassigned parent (a pure container) may be adopted across agents.
        child_assignee = (task["assignee"] or "").strip().casefold()
        parent_assignee = (parent["assignee"] or "").strip().casefold()
        if parent_assignee and child_assignee and parent_assignee != child_assignee:
            raise InvalidTaskState(
                f"parent {previous_task_id} is assigned to "
                f"{parent['assignee']!r}, not {task['assignee']!r}; refusing to "
                f"restore another agent's plan onto this binding"
            )
        if parent["status"] == "blocked":
            if parent["block_kind"] not in {None, "approval"}:
                raise InvalidTaskState(
                    f"parent {previous_task_id} is blocked for "
                    f"{parent['block_kind']}, not child execution"
                )
            conn.execute(
                "UPDATE tasks SET status = 'running', block_kind = NULL "
                "WHERE id = ? AND status = 'blocked'",
                (previous_task_id,),
            )
        elif parent["status"] == "attention":
            # Parked parent (tool-limit park; t_cc772a4c addendum): a child
            # closing must restore its parent even while the parent is parked
            # in ``attention`` — refusing here deadlocked the nesting chain
            # (child can't close without review, parent can't advance without
            # the binding).  Same restore semantics as the parked continue:
            # the rebind lands the parent back in ``manual``.
            conn.execute(
                "UPDATE tasks SET status = 'manual' WHERE id = ? AND status = 'attention'",
                (previous_task_id,),
            )
        elif parent["status"] not in {"manual", "running"}:
            raise InvalidTaskState(
                f"parent {previous_task_id} is not executable "
                f"(status: {parent['status']})"
            )
        new_revision = current.revision + 1
        rebound = conn.execute(
            "UPDATE execution_bindings SET task_id = ?, revision = ?, updated_at = ? "
            "WHERE profile = ? AND root_session_id = ? "
            "AND task_id = ? AND revision = ?",
            (
                previous_task_id,
                new_revision,
                now,
                key.profile,
                key.root_session_id,
                current.task_id,
                current.revision,
            ),
        ).rowcount
        if rebound != 1:
            raise BindingRevisionConflict("execution binding changed during closure")

        # `repeat` hand-off (Evan, 2026-09-15): a corrective child carries
        # REPEAT-OF:<parent>:<step>.  Its completion summary becomes the parent
        # step's summary — the reason the step was re-opened is now on record,
        # and the parent resumes from the step it was on.
        repeat = _repeat_target(conn, current.task_id)
        if repeat is not None and outcome == "done":
            repeat_parent, repeat_step = repeat
            if repeat_parent == previous_task_id:
                _set_step_summary(
                    conn,
                    repeat_parent,
                    repeat_step,
                    f"Re-opened and corrected via {current.task_id}: "
                    f"{status_note or step_title}",
                    actor=actor,
                    now=now,
                )

        _append_event(
            conn,
            previous_task_id,
            "execution-restored",
            payload={
                **_binding_payload(key, new_revision),
                "closed_task_id": current.task_id,
                "outcome": outcome,
            },
            now=now,
        )
        return PlanStepResult(
            task_id=current.task_id,
            step_no=step_no,
            next_step=None,
            closed=True,
            restored_task_id=previous_task_id,
            binding_revision=new_revision,
        )

    deleted = conn.execute(
        "DELETE FROM execution_bindings "
        "WHERE profile = ? AND root_session_id = ? "
        "AND task_id = ? AND revision = ?",
        (
            key.profile,
            key.root_session_id,
            current.task_id,
            current.revision,
        ),
    ).rowcount
    if deleted != 1:
        raise BindingRevisionConflict("execution binding changed during closure")
    return PlanStepResult(
        task_id=current.task_id,
        step_no=step_no,
        next_step=None,
        closed=True,
        restored_task_id=None,
        binding_revision=None,
    )


def _clear_step_summary(
    conn: sqlite3.Connection, task_id: str, step_no: int
) -> None:
    """Drop the stored summary for one Plan step.

    Used by `repeat`: the claim the parent held for that step was wrong, so the
    step stands open until the corrective child's completion summary replaces it.
    """
    marker = f"[plan-step-summary:{step_no}] "
    conn.execute(
        "DELETE FROM task_comments WHERE task_id = ? AND body LIKE ?",
        (task_id, f"{marker}%"),
    )


def _notify_root_plan_closed(
    conn: sqlite3.Connection,
    result: PlanStepResult,
    *,
    outcome: PlanOutcome,
) -> None:
    """Notify the dispatcher after a root Plan close has committed."""
    if not result.closed or result.restored_task_id is not None:
        return

    prefixes = {
        "done": "Step % complete%",
        "failed": "FAILED at Step %",
        "test-complete": "TEST COMPLETE at Step %",
    }
    summary_row = conn.execute(
        "SELECT body FROM task_comments WHERE task_id = ? AND body LIKE ? "
        "ORDER BY id DESC LIMIT 1",
        (result.task_id, prefixes[outcome]),
    ).fetchone()
    task = _task_row(conn, result.task_id)

    # Import lazily to avoid the kanban -> execution_bindings cycle. The
    # notifier owns best-effort error handling; most importantly, it opens its
    # own Kanban connection only after the closing transaction has committed.
    from hermes_cli.kanban import _notify_kanban_status_change

    _notify_kanban_status_change(
        result.task_id,
        task["status"],
        summary=summary_row["body"] if summary_row else None,
        title=task["title"],
    )

    # Terminal plan close runs the SAME completion machinery as
    # kanban_complete: workspace auto-commit, scratch cleanup, and the
    # completed lifecycle hook. Before this, `_close_plan_in_txn` wrote
    # `status='done'` by hand and the side-effects never ran — a
    # plan-bound task closed via `plan advance`/`plan review` left its
    # worktree uncommitted and its scratch workspace undeleted (Evan,
    # 2026-12-16: "sounds like duplicate code for no reason").
    # Only a root `done` close owns completion side-effects: a parent
    # restore keeps the lineage alive (the parent will close later) and
    # failed/test-complete closures are not completions.
    if outcome != "done":
        return
    from hermes_cli.kanban_db import _run_completion_side_effects

    _run_completion_side_effects(
        conn,
        result.task_id,
        summary=summary_row["body"] if summary_row else None,
    )


def set_clarify_flag(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    kind: str,
    question: str,
    step_no: int,
) -> None:
    """Write the worker's durable ask to its dispatcher on the plan row.

    The F2 core (t_6a55f4d6): the flag IS the ask. It is written BEFORE any
    wake-ping is sent, so a dropped ping degrades to "the dispatcher sees the
    flag on next review/poll" instead of a worker deadlock. Touches only this
    annotation column — never status/steps/claims (HARD RULE).

    Raises ValueError on an unknown flag kind.
    """
    import json as _json
    import time as _time

    if kind not in ("needs_clarify", "tool_limit_hit"):
        raise ValueError(f"unknown clarify flag kind: {kind}")
    payload = {
        "kind": kind,
        "question": question,
        "step": int(step_no),
        "asked_at": int(_time.time()),
    }
    with write_txn(conn):
        changed = conn.execute(
            "UPDATE tasks SET clarify_flag = ? WHERE id = ?",
            (_json.dumps(payload, ensure_ascii=False), task_id),
        ).rowcount
        if changed != 1:
            raise InvalidTaskState(f"plan {task_id} not found for clarify flag")


def get_clarify_flag(conn: sqlite3.Connection, task_id: str) -> Optional[dict]:
    """Return the plan's pending clarify flag as a dict, or None."""
    import json as _json

    row = conn.execute(
        "SELECT clarify_flag FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    if row is None or not row["clarify_flag"]:
        return None
    try:
        payload = _json.loads(row["clarify_flag"])
        return payload if isinstance(payload, dict) else None
    except (ValueError, TypeError):
        return None


def clear_clarify_flag(conn: sqlite3.Connection, task_id: str) -> None:
    """Clear the plan's clarify flag once its response has been recorded."""

    with write_txn(conn):
        conn.execute(
            "UPDATE tasks SET clarify_flag = NULL WHERE id = ?", (task_id,)
        )


def release_parked_plan(
    conn: sqlite3.Connection, task_id: str, *, actor: str, via: str
) -> bool:
    """Restore a parked (``attention``) Plan to ``manual`` — the un-park half.

    Every documented restore channel must land the same transition the park
    made, in reverse: ``attention -> manual`` plus one auditable event. The
    2026-11-06 repro (t_ad4b4a96): the clarify answer reported "delivered to
    worker" while the task stayed ``attention`` for 8h — an answer that does
    not release the park leaves the plan dead-ended (``advance`` requires
    ``manual``, and the dispatcher is told not to unblock). Called from the
    answer channels (``plan review``/``/review``) and from ``continue``'s
    already-bound path so a still-bound worker can self-recover.

    Idempotent CAS: returns True only when this call made the transition.
    """
    with write_txn(conn):
        changed = conn.execute(
            "UPDATE tasks SET status='manual' WHERE id=? AND status='attention'",
            (task_id,),
        ).rowcount
        if changed != 1:
            return False
        _append_event(
            conn,
            task_id,
            "plan-unparked",
            payload={"actor": actor, "via": via},
        )
    return True


def _repeat_target(conn: sqlite3.Connection, task_id: str) -> Optional[tuple[str, int]]:
    """Return ``(parent_task_id, step_no)`` when this Plan is a `repeat` child.

    Written at creation as ``REPEAT-OF:<parent>:<step>``; the child's
    completion summary is handed back to that parent step.
    """
    row = conn.execute(
        "SELECT body FROM task_comments WHERE task_id = ? AND body LIKE 'REPEAT-OF:%' "
        "ORDER BY id LIMIT 1",
        (task_id,),
    ).fetchone()
    if row is None:
        return None
    body = row["body"] if isinstance(row, sqlite3.Row) else row[0]
    parts = str(body).split(":")
    if len(parts) < 3:
        return None
    try:
        return parts[1], int(parts[2])
    except ValueError:
        return None


def pending_step_review(
    conn: sqlite3.Connection, task_id: str
) -> Optional[PendingStepReview]:
    """Return the latest unresolved review request for ``task_id``."""
    rows = conn.execute(
        "SELECT id, kind, payload FROM task_events WHERE task_id = ? "
        "AND kind IN ('plan-step-review-pending', 'plan-step-review-approved', "
        "'plan-step-review-denied') ORDER BY id DESC",
        (task_id,),
    ).fetchall()
    if not rows or rows[0]["kind"] != "plan-step-review-pending":
        return None
    try:
        payload = json.loads(rows[0]["payload"] or "{}")
        return PendingStepReview(
            event_id=int(rows[0]["id"]),
            task_id=task_id,
            step_no=int(payload["step"]),
            summary=str(payload["summary"]),
            result=str(payload.get("result") or ""),
            worker=str(payload["worker"]),
            profile=str(payload["profile"]),
            root_session_id=str(payload["root_session_id"]),
            binding_revision=int(payload["binding_revision"]),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise InvalidTaskState(
            f"plan {task_id} has an invalid pending step review"
        ) from exc


def _advance_plan_transaction(
    conn: sqlite3.Connection,
    key: ExecutionKey,
    *,
    expected_task_id: str,
    expected_revision: int,
    summary: str,
    actor: str,
    step: Optional[int] = None,
    result: Optional[str] = None,
) -> PlanStepResult:
    """Record one summary and hold the active step for independent review."""
    _validate_key(key)
    with write_txn(conn):
        current = _assert_expected_binding(
            conn, key, expected_task_id, expected_revision
        )
        task = _task_row(conn, current.task_id)
        if task["status"] != "manual":
            raise InvalidTaskState(
                f"plan {current.task_id} is not active (status: {task['status']})"
            )
        steps, step_no = _steps_for_task(task)
        if step is not None and step != step_no:
            raise InvalidTaskState(
                f"step {step} is not the active step of plan {current.task_id} "
                f"(active: {step_no}) — call `remind` before advancing"
            )
        now = int(time.time())
        if pending_step_review(conn, current.task_id) is not None:
            # Evan 2026-09-29 (ornith t_e147304f): a repeat advance of the SAME
            # active step while its review is pending is the worker's only
            # escalation channel — the retry IS the signal.  It must re-notify,
            # not refuse: return the outstanding pending state unchanged so the
            # adapter's notify path re-sends the existing review request.
            # Mutates nothing: no second pending event, no step move, no
            # revision bump, held summary untouched.  A DIFFERENT step (or a
            # non-active plan) still raises via the guards above.
            return PlanStepResult(
                task_id=current.task_id,
                step_no=step_no,
                next_step=steps[step_no - 1],
                closed=False,
                restored_task_id=None,
                binding_revision=current.revision,
            )
        _set_step_summary(
            conn,
            current.task_id,
            step_no,
            summary,
            actor=actor,
            now=now,
        )
        if result:
            _set_step_result(
                conn,
                current.task_id,
                step_no,
                result,
                actor=actor,
                now=now,
            )
        _append_event(
            conn,
            current.task_id,
            "plan-step-review-pending",
            payload={
                **_binding_payload(key, current.revision),
                "step": step_no,
                "summary": summary,
                "result": result or "",
                "worker": actor,
            },
            now=now,
        )
        return PlanStepResult(
            task_id=current.task_id,
            step_no=step_no,
            next_step=steps[step_no - 1],
            closed=False,
            restored_task_id=None,
            binding_revision=current.revision,
        )


def advance_plan(
    conn: sqlite3.Connection,
    key: ExecutionKey,
    *,
    expected_task_id: str,
    expected_revision: int,
    summary: str,
    actor: str,
    step: Optional[int] = None,
    result: Optional[str] = None,
) -> PlanStepResult:
    """Submit one step summary for review without moving the Plan."""
    return _advance_plan_transaction(
        conn,
        key,
        expected_task_id=expected_task_id,
        expected_revision=expected_revision,
        summary=summary,
        actor=actor,
        step=step,
        result=result,
    )


def review_plan_step(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    decision: Literal["approved", "denied", "yolo"],
    reviewer: str,
    reason: Optional[str] = None,
) -> PlanReviewResult:
    """Resolve the current pending review and advance only on approval.

    ``reason`` is the denial message for a ``denied`` review — its own field
    end to end (Evan, 2026-10-26: decision and reason are separate fields and
    a decision is never derived from reason text).  An approved review
    carries no reason and a reason on one is refused here at the kernel so
    no caller can write one.  A denial's reason is stored VERBATIM; there is
    no refusal on its wording — approval-shaped prose on a denial is a
    legitimate reason.
    """
    if decision not in {"approved", "denied", "yolo"}:
        raise ValueError("decision must be 'approved', 'denied', or 'yolo'")
    # An APPROVED review carries no reason (approval needs no reason).
    if decision in {"approved", "yolo"} and reason:
        raise ValueError(
            "approval needs no reason — an approved review carries no reason; "
            "to require changes, deny the step with the reason"
        )
    with write_txn(conn):
        pending = pending_step_review(conn, task_id)
        if pending is None:
            raise InvalidTaskState(f"plan {task_id} has no pending review")
        key = ExecutionKey(pending.profile, pending.root_session_id)
        current = _assert_expected_binding(
            conn, key, task_id, pending.binding_revision
        )
        task = _task_row(conn, task_id)
        steps, step_no = _steps_for_task(task)
        if step_no != pending.step_no:
            raise InvalidTaskState(
                f"pending review is stale for plan {task_id}: "
                f"review Step {pending.step_no}, active Step {step_no}"
            )
        now = int(time.time())
        if decision == "yolo":
            changed = conn.execute(
                "UPDATE tasks SET plan_auto_approve = 1 WHERE id = ?",
                (task_id,),
            ).rowcount
            if changed != 1:
                raise InvalidTaskState(f"plan {task_id} changed during review")
        if decision == "denied":
            _append_event(
                conn,
                task_id,
                "plan-step-review-denied",
                payload={
                    **_binding_payload(key, current.revision),
                    "step": step_no,
                    "review_event_id": pending.event_id,
                    "reviewer": reviewer,
                    "reason": reason or "",
                },
                now=now,
            )
            # Persist the reason as a step denial so it renders in the plan
            # block (remind/continue/per-turn injection) and survives the
            # full-compaction rewrite — the event log alone is not rendered
            # anywhere (Evan, 2026-10-09).
            _set_step_denial(
                conn,
                task_id,
                step_no,
                reason or "",
                actor=reviewer,
                now=now,
            )
            return PlanReviewResult(
                task_id=task_id,
                reviewed_step=step_no,
                next_step_no=step_no,
                next_step=steps[step_no - 1],
                closed=False,
                restored_task_id=None,
                binding_revision=current.revision,
                decision="denied",
            )

        if step_no == len(steps):
            closed = _close_plan_in_txn(
                conn,
                key,
                current,
                outcome="done",
                reason=None,
                actor=pending.worker,
                status_note=pending.summary,
                result_note=pending.result,
            )
            # The step passed review: its denial no longer rides the
            # Protected plan block.
            _clear_step_denial(conn, task_id, step_no)
            _append_event(
                conn,
                task_id,
                "plan-step-review-approved",
                payload={
                    **_binding_payload(key, current.revision),
                    "step": step_no,
                    "review_event_id": pending.event_id,
                    "reviewer": reviewer,
                    "auto_approve_enabled": decision == "yolo",
                },
                now=now,
            )
            result = PlanReviewResult(
                task_id=task_id,
                reviewed_step=step_no,
                next_step_no=None,
                next_step=None,
                closed=True,
                restored_task_id=closed.restored_task_id,
                binding_revision=closed.binding_revision,
                decision="approved",
                auto_approve_enabled=decision == "yolo",
            )
        else:
            # NULL-tolerant CAS (bug 2026-10-25, zephyr's doc): _steps_for_task
            # documents NULL task_stepno as "fresh/unstarted -> Step 1", so the
            # guard must accept NULL as the current step or every review of a
            # fail->continue plan wedges here forever ("plan ... changed during
            # review") — NULL = 1 is never true in SQL.
            changed = conn.execute(
                "UPDATE tasks SET task_stepno = ? "
                "WHERE id = ? AND status = 'manual' "
                "AND (task_stepno = ? OR task_stepno IS NULL)",
                (step_no + 1, task_id, step_no),
            ).rowcount
            if changed != 1:
                raise InvalidTaskState(f"plan {task_id} changed during review")
            new_revision = current.revision + 1
            # The step passed review: its denial no longer rides the
            # Protected plan block.
            _clear_step_denial(conn, task_id, step_no)
            rebound = conn.execute(
                "UPDATE execution_bindings SET revision = ?, updated_at = ? "
                "WHERE profile = ? AND root_session_id = ? "
                "AND task_id = ? AND revision = ?",
                (
                    new_revision,
                    now,
                    key.profile,
                    key.root_session_id,
                    task_id,
                    current.revision,
                ),
            ).rowcount
            if rebound != 1:
                raise BindingRevisionConflict("execution binding changed during review")
            _append_event(
                conn,
                task_id,
                "plan-step-completed",
                payload={
                    **_binding_payload(key, new_revision),
                    "completed_step": step_no,
                    "next_step": step_no + 1,
                    "reviewer": reviewer,
                },
                now=now,
            )
            _append_event(
                conn,
                task_id,
                "plan-step-review-approved",
                payload={
                    **_binding_payload(key, new_revision),
                    "step": step_no,
                    "review_event_id": pending.event_id,
                    "reviewer": reviewer,
                    "auto_approve_enabled": decision == "yolo",
                },
                now=now,
            )
            result = PlanReviewResult(
                task_id=task_id,
                reviewed_step=step_no,
                next_step_no=step_no + 1,
                next_step=steps[step_no],
                closed=False,
                restored_task_id=None,
                binding_revision=new_revision,
                decision="approved",
                auto_approve_enabled=decision == "yolo",
            )
    if result.closed:
        _notify_root_plan_closed(
            conn,
            PlanStepResult(
                task_id=result.task_id,
                step_no=result.reviewed_step,
                next_step=None,
                closed=True,
                restored_task_id=result.restored_task_id,
                binding_revision=result.binding_revision,
            ),
            outcome="done",
        )
    return result


def handoff_plan(
    conn: sqlite3.Connection,
    key: ExecutionKey,
    *,
    expected_task_id: str,
    expected_revision: int,
    summary: str,
    actor: str,
) -> PlanStepResult:
    """Replace the scratch summary for the active step without advancing it."""
    _validate_key(key)
    with write_txn(conn):
        current = _assert_expected_binding(
            conn, key, expected_task_id, expected_revision
        )
        task = _task_row(conn, current.task_id)
        if task["status"] != "manual":
            raise InvalidTaskState(
                f"plan {current.task_id} is not active (status: {task['status']})"
            )
        steps, step_no = _steps_for_task(task)
        now = int(time.time())
        _set_step_summary(
            conn,
            current.task_id,
            step_no,
            summary,
            actor=actor,
            now=now,
        )
        return PlanStepResult(
            task_id=current.task_id,
            step_no=step_no,
            next_step=steps[step_no - 1],
            closed=False,
            restored_task_id=None,
            binding_revision=current.revision,
        )


def _plan_dead_run_facts(
    conn: sqlite3.Connection,
    plan_id: str,
    task: sqlite3.Row,
) -> Optional[dict]:
    """Classify a ``running`` plan's claim as dead (takeover facts) or live.

    This is the *operator-side* twin of the dispatcher's liveness model in
    ``kanban_db.detect_stale_running``: the two must never disagree about
    what "running" means.  All three facts must say dead for a takeover:

    1. **No fresh heartbeat** — ``last_heartbeat_at`` older than
       ``_STALE_HEARTBEAT_GAP_SECONDS`` (or NULL).  A heartbeat inside the
       gap means a worker is actively driving the turn.
    2. **No pending wake** — when ``worker_pid`` is NULL the claim may be a
       ``hermes send -t`` wake sitting in a busy agent's pickup window; the
       same ``_wake_fired_at`` guard the dispatcher uses applies here, or a
       double-fire race would hand the plan to two workers.
    3. **No live worker PID** —``_pid_alive`` (zombie-aware) on the claim's
       worker process.  A live process is never taken over even if its
       heartbeat is stale; the dispatcher reclaims it on its own schedule.

    Returns takeover facts for the audit trail when the run is dead, else
    ``None`` when any liveness signal is present (caller must refuse).
    """
    from hermes_cli.kanban_db import (
        WAKE_HEARTBEAT_MAX_STALE_SECONDS,
        WAKE_PICKUP_MAX_AGE_SECONDS,
        _STALE_HEARTBEAT_GAP_SECONDS,
        _pid_alive,
        _wake_fired_at,
    )

    now = int(time.time())
    pid = task["worker_pid"]
    run_id = task["current_run_id"]
    hb = task["last_heartbeat_at"]
    hb_age = (now - int(hb)) if hb is not None else None
    # Fact 1 — fresh heartbeat means someone is driving this plan right now.
    if hb_age is not None and hb_age < _STALE_HEARTBEAT_GAP_SECONDS:
        return None
    # Fact 2 — a wake inside its pickup/heartbeat window still owns the claim.
    if pid is None:
        wake_at = _wake_fired_at(conn, plan_id, run_id)
        if wake_at is not None and (
            (
                hb_age is not None
                and hb_age <= WAKE_HEARTBEAT_MAX_STALE_SECONDS
            )
            or (
                hb_age is None
                and (now - wake_at) <= WAKE_PICKUP_MAX_AGE_SECONDS
            )
        ):
            return None
    # No fresh heartbeat and no pending wake: only a live PID blocks now.
    # (A dead PID with a stale heartbeat is exactly the orphaned-run shape
    # continue exists to reset.)
    if pid is not None and _pid_alive(int(pid)):
        return None
    return {
        "run_id": int(run_id) if run_id else None,
        "worker_pid": int(pid) if pid else None,
        "last_heartbeat_at": int(hb) if hb is not None else None,
        "heartbeat_age_seconds": int(hb_age) if hb_age is not None else None,
    }


def _restamp_pending_review_binding(
    conn: sqlite3.Connection,
    plan_id: str,
    key: ExecutionKey,
    revision: int,
) -> None:
    """Re-stamp a pending review's binding payload after a re-bind.

    t_d8e4bfa8: a ``plan continue`` re-claim (fresh gateway restart, dead
    claim takeover) rewrites ``execution_bindings`` with a new revision
    (and possibly a new session key), but the ``plan-step-review-pending``
    event filed by the dead worker keeps the OLD payload.  ``advance``'s
    pending fast-path deliberately mutates nothing (Evan 2026-09-29), so
    the stale ``binding_revision`` never self-heals and ``review_plan_step``
    fails with ``BindingRevisionConflict`` forever — the review could not
    be resolved by any command (live deadlock: t_325c2300, expected 8,
    found 10).  Same task, same step — nothing about the review changed;
    only the binding identity under it moved.  Re-stamp the binding
    fields (profile / root_session_id / binding_revision) inside this
    same transaction so the reviewer's rebuild of the key resolves the
    NEW binding row.  Step and summary are preserved verbatim.
    """
    row = conn.execute(
        "SELECT id, payload FROM task_events WHERE task_id = ? "
        "AND kind = 'plan-step-review-pending' ORDER BY id DESC LIMIT 1",
        (plan_id,),
    ).fetchone()
    if row is None:
        return
    try:
        payload = json.loads(row["payload"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    stamp = {
        "profile": key.profile,
        "root_session_id": key.root_session_id,
        "binding_revision": revision,
    }
    if all(payload.get(k) == v for k, v in stamp.items()):
        return
    payload.update(stamp)
    conn.execute(
        "UPDATE task_events SET payload = ? WHERE id = ?",
        (json.dumps(payload), row["id"]),
    )


def continue_plan(
    conn: sqlite3.Connection,
    key: ExecutionKey,
    plan_id: str,
    *,
    actor: str,
    session_id: str,
) -> ExecutionBinding:
    """Transfer an active Plan to the caller's agent and current session.

    Continue is the reset (Evan, 2026-12-19, bug
    2026-12-19-plan-continue-refuses-running-but-unbound): a plan left in
    ``running`` by a gateway restart (binding dead, worker gone) would
    previously wedge forever because only ``manual``/``archived``/
    ``blocked``/``attention`` were continuable.  Now a ``running`` plan is
    taken over when — and only when — every liveness fact says the claim is
    dead (dead worker PID, no fresh heartbeat, no pending wake; see
    ``_plan_dead_run_facts``).  The dead run is closed as ``reclaimed``
    inside this transaction, so the dispatcher never double-fires a wake
    for a run this call has already reset.  A genuinely live worker
    (fresh heartbeat, pending wake, or living PID) is still refused —
    continue must not reach under a working claim.
    """
    _validate_key(key)
    if not plan_id:
        raise ValueError("plan_id must not be empty")
    if not session_id:
        raise PlanStateUnavailable("agent session is unavailable")
    now = int(time.time())
    with write_txn(conn):
        task = _task_row(conn, plan_id)
        from_status: str = task["status"]
        if from_status == "running":
            run_takeover = _plan_dead_run_facts(conn, plan_id, task)
            if run_takeover is None:
                raise InvalidTaskState(
                    f"plan {plan_id} is running with a live claim — continue "
                    "only takes over dead runs (dead worker pid, stale "
                    "heartbeat, no pending wake)"
                )
            # Continue IS the reset: close the orphaned run and release the
            # claim, then re-bind from 'manual'. Same reclaim shape the
            # dispatcher's detect_stale_running uses, scoped to this plan.
            from hermes_cli.kanban_db import _end_run

            _end_run(
                conn, plan_id,
                outcome="reclaimed", status="reclaimed",
                error=(
                    "run orphaned (worker gone without terminal output); "
                    "taken over by plan-continue"
                ),
                metadata=run_takeover,
            )
            conn.execute(
                "UPDATE tasks SET status = 'manual', claim_lock = NULL, "
                "claim_expires = NULL, worker_pid = NULL, "
                "last_heartbeat_at = NULL, current_run_id = NULL "
                "WHERE id = ? AND status = 'running'",
                (plan_id,),
            )
            _append_event(
                conn, plan_id, "reclaimed",
                payload={**run_takeover, "via": "plan-continue", "actor": actor},
                now=now,
            )
        # ``attention`` is the parked state for a plan task whose turn ended
        # at the tool-call limit with no submission (park_plan_task). It is
        # the state this function restores: continue re-binds the plan and
        # lands the task back in ``manual``.  ``running`` never reaches this
        # gate live — the takeover branch above either reset it to 'manual'
        # or raised.
        if from_status not in ("manual", "archived", "blocked", "attention", "running"):
            raise InvalidTaskState(
                f"plan {plan_id} cannot continue from status {from_status}"
            )
        # D5 (t_cc772a4c): the authorization gate must not fail open.  A plan
        # carrying a durable authorization may only continue when that
        # authorization is APPROVED (``_authorization_is_valid``: approved, or
        # the pre-approved debug shortcut) — a PENDING one is exactly how
        # t_b085ce41 ran unreviewed.  Rows with NO authorization row predate
        # the authorization system (legacy plans; 238 live rows at fix time)
        # and keep their existing continue behaviour.  This gates on
        # authorization STATE, not task status: the delegated flow
        # (780f7f99cc) deliberately continues a ``blocked`` plan whose
        # authorization the creator already resolved as approved.
        auth_row = conn.execute(
            "SELECT state FROM plan_authorizations WHERE plan_id = ?",
            (plan_id,),
        ).fetchone()
        if auth_row is not None and not _authorization_is_valid(conn, task):
            raise PlanAuthorizationRequired(
                f"plan {plan_id} authorization is "
                f"{str(auth_row['state'] or 'unknown')}, not approved"
            )
        from_status: str = task["status"]
        _steps_for_task(task)
        # D (t_ad4b4a96): continuing a parked plan is itself the restore
        # channel — the worker is proceeding on its own binding, so any ask
        # written at the park is moot. Clear it or a stale flag hijacks the
        # next step review (cmd_review would demand a response for a dead
        # ask). Covers both the re-bind flow below and the already-bound
        # early return.
        clear_clarify_flag(conn, plan_id)
        # Already bound to this exact session? No-op. Do NOT re-file the
        # binding — re-computing revision = max(...) + 1 bumps the counter and
        # races the step-review gate (`_assert_expected_binding` compares the
        # pending review's binding_revision against current.revision). A worker
        # that re-runs `continue` on an active plan must not change the
        # revision; the caller steers it to `advance` instead.
        already = _get_binding_row(conn, key)
        if already is not None and already["task_id"] == plan_id:
            # Still parked? Release it here too — the early return would
            # otherwise leave the task in `attention` with `advance` blocked.
            release_parked_plan(conn, plan_id, actor=actor, via="continue")
            return _binding_from_row(already)
        prior = conn.execute(
            "SELECT revision FROM execution_bindings "
            "WHERE task_id = ? OR (profile = ? AND root_session_id = ?)",
            (plan_id, key.profile, key.root_session_id),
        ).fetchall()
        revision = max((int(row["revision"]) for row in prior), default=0) + 1
        conn.execute(
            "DELETE FROM execution_bindings WHERE task_id = ? "
            "OR (profile = ? AND root_session_id = ?)",
            (plan_id, key.profile, key.root_session_id),
        )
        conn.execute(
            "INSERT INTO execution_bindings "
            "(profile, root_session_id, task_id, revision, bound_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (key.profile, key.root_session_id, plan_id, revision, now, now),
        )
        _restamp_pending_review_binding(conn, plan_id, key, revision)
        changed = conn.execute(
            "UPDATE tasks SET assignee = ?, session_id = ?, status = 'manual' "
            "WHERE id = ? AND status IN ('manual', 'archived', 'blocked', 'attention')",
            (actor, session_id, plan_id),
        ).rowcount
        if changed != 1:
            raise InvalidTaskState(f"plan {plan_id} changed during continuation")
        if from_status != "manual":
            _append_event(
                conn,
                plan_id,
                "plan-continued",
                payload={"actor": actor, "from_status": from_status, "session_id": session_id},
                now=now,
            )
        stored = _get_binding_row(conn, key)
        if stored is None:
            raise ExecutionBindingError("plan binding disappeared during continuation")
        return _binding_from_row(stored)


def close_plan(
    conn: sqlite3.Connection,
    key: ExecutionKey,
    *,
    expected_task_id: str,
    expected_revision: int,
    outcome: PlanOutcome,
    reason: Optional[str],
    actor: str,
) -> PlanStepResult:
    """Close the active Plan and restore its explicit parent or unbind root."""
    _validate_key(key)
    if outcome not in {"done", "failed", "test-complete"}:
        raise ValueError("outcome must be done, failed, or test-complete")
    with write_txn(conn):
        current = _assert_expected_binding(
            conn, key, expected_task_id, expected_revision
        )
        result = _close_plan_in_txn(
            conn,
            key,
            current,
            outcome=outcome,
            reason=reason,
            actor=actor,
        )

    _notify_root_plan_closed(conn, result, outcome=outcome)
    return result


# ── Detection: stalled plan workers (dispatcher tick) ─────────────────────
# The in-loop stop-guard only reaches a LIVE turn. Once the turn exits
# text-only (finish_reason=stop) nothing revives the worker — Ornith sat
# dead mid-step for 25 minutes on 2026-10-24 until a notification happened
# by. This sweep is the detection half: one bounded nudge per (task, step),
# recorded in ``task_events`` BEFORE the emit so it can never loop.

PLAN_STOP_NUDGE_KIND = "plan_stop_nudge"
PLAN_STOP_NUDGE_THRESHOLD_S = 600


def _worker_last_finish_reason(
    profile: str,
    root_session_id: str,
    *,
    state_db_path_fn=None,
) -> Optional[str]:
    """The finish_reason of the worker session family's newest message row.

    The family is the compression lineage of ``root_session_id`` (root plus
    children chained through ``end_reason='compression'`` sessions). Returns
    ``None`` on a missing/busy state.db or an empty family — callers treat
    that as "not a text-only stop" (fail-safe: no nudge).
    """
    try:
        if state_db_path_fn is not None:
            db_path = state_db_path_fn(profile)
        else:
            from hermes_cli.profiles import get_profile_dir

            db_path = get_profile_dir(profile) / "state.db"
        if db_path is None:
            return None
        from pathlib import Path

        if not Path(db_path).exists():
            return None
        state = sqlite3.connect(str(db_path))
    except (OSError, sqlite3.Error, ImportError, ValueError):
        return None
    try:
        row = state.execute(
            "WITH RECURSIVE fam(id) AS ("
            " SELECT id FROM sessions WHERE id = ?"
            " UNION"
            " SELECT s.id FROM sessions s JOIN fam f"
            "   ON s.parent_session_id = f.id"
            "  WHERE (SELECT end_reason FROM sessions WHERE id = f.id)"
            "        = 'compression'"
            ") "
            "SELECT finish_reason FROM messages "
            "WHERE session_id IN (SELECT id FROM fam) "
            "ORDER BY id DESC LIMIT 1",
            (root_session_id,),
        ).fetchone()
        return str(row[0]) if row and row[0] else None
    except sqlite3.Error:
        return None
    finally:
        state.close()


def _emit_plan_stop_nudge(
    conn: sqlite3.Connection, task_id: str, profile: str, text: str
) -> bool:
    """Wake the stalled worker with a VERIFIED ``hermes send -t``.

    L1 outcome truth (tests/dispatch/CONTRACT.md law 1): the old
    fire-and-forget ``spawn_detached`` reported success on process LAUNCH
    alone — the exact false-green class that left a stalled worker sitting
    with a "nudge fired" record and no wake turn. This runs the canonical
    verified wake (``cron.scheduler._bridge_cli_wake``: run to completion,
    require a delivery-confirmed result) and returns whether the wake
    actually landed. The caller records ``delivered: False`` when it did
    not — never a silent success.
    """
    from hermes_cli.kanban_db import wake_target_for
    from cron.scheduler import _bridge_cli_wake

    target = wake_target_for(conn, task_id, profile)
    # t_bbee3124: internal agent work wakes (nudges) carry no visible copy —
    # the copy would post to the target profile's home channel, which in the
    # shared-group topology is the human's chat.
    import os as _os

    env = dict(_os.environ)
    env["HERMES_SEND_SKIP_COPY"] = "1"
    try:
        return bool(_bridge_cli_wake(target, text, env=env))
    except (OSError, ValueError):  # pragma: no cover - defensive only
        return False


def _is_top_level_plan(task) -> bool:
    """True for a creator-owned plan (``assignee == created_by``).

    Top-level plans are driver plans whose active step's real work runs in
    delegated plans — advance/fail/block are all untruthful for the driver,
    so the stop-guard must not nudge them (Evan 2026-11-14). A missing
    ``created_by`` keeps the guard armed: only provably creator-owned plans
    are suppressed (fail-safe).
    """
    created_by = str(task[3] or "").strip()
    if not created_by:
        return False
    assignee = str(task[2] or "").strip()
    return not assignee or assignee == created_by


def sweep_stalled_plan_workers(
    conn: sqlite3.Connection,
    *,
    threshold_seconds: int = PLAN_STOP_NUDGE_THRESHOLD_S,
    now: Optional[int] = None,
    emit_fn=None,
    state_db_path_fn=None,
) -> list:
    """One dispatcher-tick detection pass over this board's plan bindings.

    A binding whose plan is actionable (``manual``/``running``) with a step
    open longer than ``threshold_seconds`` and no ``task_events`` row since
    the step opened is a stall candidate. It is nudged exactly once per
    (task, step) — and only when the worker's newest message really ended
    text-only (``finish_reason=stop``) and no step review is pending (the
    ball with the human is not a stall).
    """
    now_ts = int(time.time()) if now is None else int(now)
    nudged: list = []
    rows = conn.execute(
        "SELECT profile, root_session_id, task_id, updated_at"
        " FROM execution_bindings"
    ).fetchall()
    for profile, root_session_id, task_id, step_opened_at in rows:
        task = conn.execute(
            "SELECT status, task_stepno, assignee, created_by"
            " FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
        if task is None or task[0] not in {"manual", "running"}:
            continue
        # Top-level plans are creator-owned driver plans whose active step's
        # real work runs in delegated plans — advance/fail/block are all
        # untruthful for the driver; never nudge them (Evan 2026-11-14).
        if _is_top_level_plan(task):
            continue
        step_no = int(task[1] or 1)
        opened_at = int(step_opened_at or 0)
        if now_ts - opened_at < threshold_seconds:
            continue
        # Any event after the step opened (heartbeat, submission, clarify
        # flag, ...) is a sign of life — never nudge over one.
        if conn.execute(
            "SELECT 1 FROM task_events"
            " WHERE task_id = ? AND created_at > ? LIMIT 1",
            (task_id, opened_at),
        ).fetchone():
            continue
        # Waiting on the human reviewer is not a stall.
        if pending_step_review(conn, task_id) is not None:
            continue
        # One bounded nudge per (task, step) — recorded before emitting so
        # the sweep can never loop.
        if conn.execute(
            "SELECT 1 FROM task_events"
            " WHERE task_id = ? AND kind = ?"
            " AND json_extract(payload, '$.step_no') = ? LIMIT 1",
            (task_id, PLAN_STOP_NUDGE_KIND, step_no),
        ).fetchone():
            continue
        if _worker_last_finish_reason(
            profile, root_session_id, state_db_path_fn=state_db_path_fn
        ) != "stop":
            continue
        _append_event(
            conn,
            task_id,
            PLAN_STOP_NUDGE_KIND,
            payload={"step_no": step_no, "profile": profile},
            now=now_ts,
        )
        conn.commit()
        idle_min = max(1, (now_ts - opened_at) // 60)
        text = (
            f"[plan stop-guard] Task {task_id} step {step_no} has been idle "
            f"for {idle_min} minutes after a text-only turn end. If the step "
            f"is done, call `plan advance` with your summary; if it cannot be "
            f"done, call `plan fail`; if you are blocked, call `plan "
            f"block` (a manual plan task cannot be blocked — it only "
            f"notifies the user and stops). Do not narrate intent — act now."
        )
        emit = emit_fn if emit_fn is not None else _emit_plan_stop_nudge
        # L1 outcome truth: a detector that cannot reach the worker must not
        # report the nudge as fired. ``is False`` is the explicit drop signal
        # (``None`` from a test stub or a legacy emitter keeps the pre-existing
        # assume-delivered behavior, so no caller silently changes meaning).
        delivered = emit(conn, task_id, profile, text) is not False
        if not delivered:
            _record_nudge_delivery(conn, task_id, step_no, now_ts, delivered=False)
            continue
        _record_nudge_delivery(conn, task_id, step_no, now_ts, delivered=True)
        nudged.append(task_id)
    return nudged


def _record_nudge_delivery(
    conn: sqlite3.Connection,
    task_id: str,
    step_no: int,
    now_ts: int,
    *,
    delivered: bool,
) -> None:
    """Stamp the nudge event with its true delivery outcome.

    The event row is the one-per-(task, step) loop guard, so it stays either
    way; the payload says whether the wake landed. A dropped nudge is durable
    evidence for a human instead of a silent gap, and it is never counted in
    ``sweep_stalled_plan_workers``'s returned ``nudged`` list.
    """
    conn.execute(
        "UPDATE task_events SET payload = ?"
        " WHERE task_id = ? AND kind = ?"
        " AND json_extract(payload, '$.step_no') = ?",
        (
            json.dumps(
                {
                    "step_no": step_no,
                    "delivered": delivered,
                    "recorded_at": now_ts,
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            task_id,
            PLAN_STOP_NUDGE_KIND,
            step_no,
        ),
    )
    conn.commit()

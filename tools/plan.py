"""
plan — Mandatory Action Protocol for Hermes agents.

Commands: new, advance, review, handoff, continue, dispatch, remind, fail, approve

Default = Deny All. Without an active task_id in the session, file
writes, cron creation, and kanban task creation are blocked. The Plan
tool creates 'manual' kanban tasks that carry step-by-step plans.

NOTE (t_2b7a77b2): kanban-changes.md lines 53-54 spec a stuck-agent
re-prompt timer and line 236 spec an approval timeout. Neither was
implemented. plan contains zero timer/thread/sleep code. If the
timeout is needed, it should be a separate implementation.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional

from tools.clarify_tool import clarify_tool

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _get_session_db():
    """Lazy import to avoid circular deps."""
    from hermes_state import SessionDB
    return SessionDB()

def _get_kanban_db(board: Optional[str] = None):
    """Return a sqlite3 connection to the kanban database."""
    import sqlite3
    from hermes_cli.kanban_db import kanban_db_path
    conn = sqlite3.connect(str(kanban_db_path(board)))
    conn.row_factory = sqlite3.Row
    return conn

def _resolve_board(board: Optional[str]) -> str:
    """Resolve a board slug for the `board` column, defaulting to 'default'."""
    slug = (board or "").strip()
    return slug if slug else "default"


def _task_value(task, name: str, default=None):
    """Read a task column while tolerating legacy database rows."""
    try:
        return task[name]
    except (KeyError, IndexError):
        return default


def _debug_coder(conn, debug_task):
    """Resolve the coding agent whose task is attached to a debug plan."""
    source = conn.execute(
        "SELECT assignee FROM tasks WHERE debug_plan_id = ? ORDER BY created_at DESC LIMIT 1",
        (debug_task["id"],),
    ).fetchone()
    if source and source["assignee"]:
        return source["assignee"], True
    return (_task_value(debug_task, "created_by") or debug_task["assignee"], False)


def _parse_debug_bugs(reason: str) -> List[Dict[str, Any]]:
    """Accept a JSON bug list or one ``bug: severity`` report."""
    text = (reason or "").strip()
    try:
        payload: Any = json.loads(text) if text else None
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        match = re.match(r"^(.*?):\s*([01](?:\.\d+)?)\s*$", text)
        payload = [{"bug": match.group(1), "severity": match.group(2)}] if match else [{"bug": text}]

    bugs = []
    for item in payload:
        if isinstance(item, str):
            item = {"bug": item}
        if not isinstance(item, dict):
            continue
        bug = str(item.get("bug") or item.get("reason") or "").strip()
        kind = str(item.get("kind") or "").strip().lower()
        try:
            severity = min(1.0, max(0.0, float(item.get("severity", 1.0))))
        except (TypeError, ValueError):
            severity = 1.0
        crash = kind in {"crash", "smoke", "smoke-test"} or any(
            token in f"{kind} {bug.lower()}" for token in ("crash", "smoke")
        )
        bugs.append({"bug": bug or "unspecified", "severity": severity, "crash": crash})
    return bugs or [{"bug": "unspecified", "severity": 1.0, "crash": False}]


def _get_agent_name(agent) -> str:
    return getattr(agent, "agent_name", None) or "agent"


def _get_session_id(agent) -> Optional[str]:
    """Return the immutable session ID pinned when the agent is initialized."""
    return getattr(agent, "canonical_session_id", None)



def _get_task_id(agent) -> Optional[str]:
    """Return the active task_id for this session.

    Session DB is authoritative — it's updated by plan when a new
    sub-plan is created (set_session_task_id) and when a plan completes
    (clear_session_task_id).  Falls back to the HERMES_KANBAN_TASK env
    var for the initial kanban worker boot (before any plan call
    has written to the DB).
    """
    session_id = _get_session_id(agent)
    if session_id:
        try:
            sdb = _get_session_db()
            with sdb._read_ctx() as c:
                row = c.execute(
                    "SELECT task_id FROM sessions WHERE id = ?",
                    (session_id,),
                ).fetchone()
            if row and row["task_id"]:
                return row["task_id"]
        except Exception:
            pass
    return os.environ.get("HERMES_KANBAN_TASK")

def _resolve_temp(temp: Optional[str], agent) -> Optional[float]:
    """Resolve symbolic temperature names to floats from config.yaml."""
    if temp is None:
        return None
    try:
        return float(temp)
    except (ValueError, TypeError):
        pass
    # Symbolic: chat, worker, creative
    profile = getattr(agent, "profile_name", None)
    if not profile:
        return None
    config_path = os.path.expanduser(f"~/.hermes/profiles/{profile}/config.yaml")
    try:
        import yaml
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        temps = cfg.get("temperature_map", {}) or cfg.get("temperatures", {})
        return temps.get(temp)
    except Exception:
        pass
    # Hard defaults if config missing
    defaults = {"chat": 0.8, "worker": 0.4, "creative": 1.2}
    return defaults.get(temp)


# ---------------------------------------------------------------------------
# command: new
# ---------------------------------------------------------------------------

def _cmd_new(agent, title: str, goal: str, steps: List[str],
             temp: Optional[str] = None, board: Optional[str] = None,
             kind: str = "normal", debug_plan_id: Optional[str] = None,
             pre_approved: bool = False) -> str:
    """Present a multistep plan for approval via clarify callback."""
    agent_name = _get_agent_name(agent)
    session_id = _get_session_id(agent)
    current_task_id = _get_task_id(agent)

    if not title or not goal or not steps:
        return "ERROR: 'new' requires title, goal, and steps[]"
    kind = (kind or "normal").strip().lower()
    if kind not in {"normal", "debug"}:
        return "ERROR: 'kind' must be 'normal' or 'debug'"

    resolved_temp = _resolve_temp(temp, agent)

    # Build plan text with architecture headers
    plan_lines = [
        f"## Plan: {title}",
        f"**Agent:** {agent_name}",
        f"**Goal:** {goal}",
        "",
        "### Steps",
    ]
    for i, step in enumerate(steps, 1):
        plan_lines.append(f"{i}. {step}")
    if temp:
        plan_lines.append(f"\n**Temperature:** {temp}")
    if resolved_temp is not None:
        plan_lines.append(f"  → resolved: {resolved_temp}")

    plan_text = "\n".join(plan_lines)
    # Compress runs of 3+ newlines down to 2
    import re
    plan_text = re.sub(r'\n{3,}', '\n\n', plan_text)

    # Generate task ID
    import uuid
    task_id = f"t_{uuid.uuid4().hex[:8]}"

    clarify_cb = getattr(agent, "clarify_callback", None) if agent is not None else None
    if clarify_cb is None and not (kind == "debug" and pre_approved):
        return "ERROR: No clarify callback available (agent={}, running in non-interactive context). Cannot present plan for approval.".format(
            type(agent).__name__ if agent else "None")

    # Pre-create task as blocked/approval so denied plans can be re-approved
    current_task_id = _get_task_id(agent)
    kdb = _get_kanban_db(board)
    try:
        with kdb as conn:
            conn.execute("""
                INSERT INTO tasks
                    (id, title, body, status, assignee, created_at,
                     task_steps, task_stepno, task_goal, block_kind,
                     prev_temperature, previous_task, session_id, board,
                     plan_kind, pre_approved, created_by)
                VALUES
                    (:id, :title, :body, :status, :assignee, :created_at,
                     :task_steps, 1, :task_goal, :block_kind,
                     :prev_temp, :prev_task, :session_id, :board,
                     :plan_kind, :pre_approved, :created_by)
            """, {
                "id": task_id, "title": title, "body": plan_text,
                "assignee": agent_name, "created_at": int(time.time()),
                "task_steps": json.dumps(steps), "task_goal": goal,
                "prev_temp": getattr(agent, "_session_temperature", None),
                "prev_task": debug_plan_id or current_task_id,
                "session_id": session_id,
                "board": _resolve_board(board),
                "plan_kind": kind,
                "pre_approved": int(bool(pre_approved)),
                "created_by": agent_name,
                "status": "manual" if kind == "debug" and pre_approved else "blocked",
                "block_kind": None if kind == "debug" and pre_approved else "approval",
            })
            # D2 (t_cc772a4c): durable sticky-dispatcher stamp — this INSERT
            # historically wrote no created_by at all, so self-created child
            # plans resolved no dispatcher and fell back to the human.
            from hermes_cli.kanban_db import stamp_task_dispatcher

            stamp_task_dispatcher(
                conn, task_id, parent_task_id=debug_plan_id or current_task_id
            )
            conn.commit()
            if kind == "debug":
                source_task_id = debug_plan_id or current_task_id
                if source_task_id:
                    updated = conn.execute(
                        "UPDATE tasks SET debug_plan_id = ? WHERE id = ?",
                        (task_id, source_task_id),
                    ).rowcount
                    if updated != 1:
                        raise ValueError(f"debug source task {source_task_id} not found")
                conn.commit()
            else:
                from hermes_cli import plan_authorizations
                plan_authorizations.create_pending_plan(
                    conn,
                    plan_authorizations.PlanRequest(
                        plan_id=task_id,
                        payload={
                            "title": title, "goal": goal, "steps": steps,
                            "kind": "manual", "assign": None,
                            "board": _resolve_board(board), "root": None,
                            "cron": None, "resume": None,
                        },
                        execution_task_id=task_id,
                        execution_session_id=session_id,
                        parent_task_id=current_task_id,
                        origin_session_id=session_id,
                    ),
                )
    except Exception as e:
        return f"ERROR: Failed to create task: {e}"

    # Pre-approved debug plans bypass the interactive approval gate.
    if kind == "debug" and pre_approved:
        user_response = "Approve"
    else:
        if clarify_cb is None:
            return "ERROR: No clarify callback available. Cannot present plan for approval."
        try:
            clarification = json.loads(clarify_tool(
                render_approval_prompt(task_id, title, goal, steps),
                choices=["Approve", "Deny"],
                callback=clarify_cb,
                agent=agent,
                task_id=task_id,
            ))
            user_response = clarification.get("user_response", "")
        except Exception as e:
            return f"User unavailable: {e}. Stand down."

    if not user_response:
        return "No response received. Stand down."

    # A CLI/gateway timeout is not a user denial. Keep the pre-created task
    # blocked for approval without inventing an unspecified denial reason.
    response_lower = str(user_response).strip().lower()
    if response_lower == "user unavailable. stand down and wait for the user to return. do nothing else.":
        if agent is not None:
            agent._plan_approval_timed_out = task_id
        return (
            f"Plan awaiting approval ({task_id}): no user response was received. "
            "The plan remains blocked for approval. Stand down."
        )
    # A failed prompt SEND is not a human answer — never report it as a denial.
    undelivered = undeliverable_approval_response(task_id, user_response)
    if undelivered:
        return undelivered
    if "appr" in response_lower:
        # User approved — activate task
        current_temp = getattr(agent, "_session_temperature", None)

        kdb = _get_kanban_db()
        try:
            with kdb as conn:
                conn.execute(
                    "UPDATE tasks SET status = 'manual', block_kind = NULL WHERE id = ?",
                    (task_id,),
                )
                conn.commit()
        except Exception as e:
            return f"ERROR: Failed to activate task: {e}"

        # Set session task_id and subject (save old subject first)
        sdb = _get_session_db()
        old_subject = ""
        if session_id:
            # Query the ACTUAL session, not the most recent one in the DB
            try:
                with sdb._read_ctx() as c:
                    row = c.execute(
                        "SELECT subject FROM sessions WHERE id = ?", (session_id,)
                    ).fetchone()
                if row:
                    old_subject = row["subject"] or ""
            except Exception:
                pass
            sdb.set_session_task_id(session_id, task_id)
            sdb.set_session_subject(session_id, title)
            # Store old subject as task comment for restoration
            try:
                kdb = _get_kanban_db()
                with kdb as conn:
                    conn.execute(
                        "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, ?, ?, ?)",
                        (task_id, agent_name, f"PREV_SUBJECT:{old_subject}", int(time.time())),
                    )
                    conn.commit()
            except Exception:
                pass

        if resolved_temp is not None:
            agent._session_temperature = resolved_temp

        # Block a kanban parent while its child plan is active. Manual plans
        # remain manual and are restored from the session binding alone.
        if current_task_id:
            try:
                with kdb as conn:
                    conn.execute(
                        "UPDATE tasks SET status = 'blocked', block_kind = 'approval' "
                        "WHERE id = ? AND status != 'manual'",
                        (current_task_id,),
                    )
                    conn.commit()
            except Exception:
                pass

        # Log to fabric
        try:
            from tools.registry import registry
            registry.dispatch("fabric_write", {
                "type": "note",
                "content": f"Plan approved: {title} → {task_id}",
                "summary": f"Plan: {title}",
            })
        except Exception:
            pass

        return (
            f"TASK APPROVED ({task_id}): {title}\n\n"
            f"You are now working on this plan. "
            f"The plan has been recorded. Your next action is:\n\n"
            f">>> STEP 1: {steps[0]} <<<\n\n"
            f"Begin working on Step 1 now. When complete, call "
            f"plan(command=\"advance\", summary=\"...\") to record the work and advance.\n"
            f"Do NOT call plan 'advance' until Step 1 is actually finished."
        )
    else:
        # User denied — ask for reason
        reason = ""
        if clarify_cb is not None:
            try:
                reason = clarify_cb(
                    "Reason for denial? (type below or send empty)",
                )
            except Exception:
                pass

        reason_str = str(reason).strip() if reason else "unspecified"

        # Mark as blocked/approval so it can be re-approved later
        try:
            kdb = _get_kanban_db()
            with kdb as conn:
                conn.execute(
                    "UPDATE tasks SET status = 'blocked', block_kind = 'approval' WHERE id = ?",
                    (task_id,),
                )
                conn.commit()
        except Exception:
            pass

        # Log denial to fabric
        try:
            from tools.registry import registry
            registry.dispatch("fabric_write", {
                "type": "note",
                "content": f"Plan denied: {title} — {reason_str}",
                "summary": f"Plan denied: {title}",
            })
        except Exception:
            pass

        return f"Plan denied ({task_id}): {reason_str}. Stand down. Resubmit with plan(command=\"approve\", task_id=\"{task_id}\") to approve."


# ---------------------------------------------------------------------------
# command: advance
# ---------------------------------------------------------------------------

def _cmd_advance(
    agent, summary: str, step: Optional[int] = None, result: Optional[str] = None
) -> str:
    """Mark current step complete. Advance or finish."""
    session_id = _get_session_id(agent)
    if not session_id:
        return "ERROR: No active session"

    sdb = _get_session_db()
    with sdb._read_ctx() as c:
        row = c.execute(
            "SELECT task_id FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    if not row:
        return "ERROR: Session not found"
    task_id = row["task_id"]
    if not task_id:
        return "ERROR: No active task"

    # Get old subject from PREV_SUBJECT comment saved at plan creation
    old_subject = ""
    kdb = _get_kanban_db()
    with kdb as conn:
        cr = conn.execute(
            "SELECT body FROM task_comments WHERE task_id = ? AND body LIKE 'PREV_SUBJECT:%' ORDER BY created_at DESC LIMIT 1",
            (task_id,)
        ).fetchone()
    if cr:
        body = cr["body"] if isinstance(cr, dict) else cr[0]
        old_subject = body.split(":", 1)[1] if isinstance(body, str) and ":" in body else ""


    kdb = _get_kanban_db()
    with kdb as conn:
        task = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        if not task:
            return f"ERROR: Task {task_id} not found"
        if task["status"] != "manual":
            return f"ERROR: Task {task_id} is not an active plan"

        # Use column names directly — sqlite3.Row supports dict and index access
        try:
            steps_str = task["task_steps"]
        except (KeyError, IndexError):
            steps_str = None
        steps = json.loads(steps_str) if steps_str else []
        stepno = task["task_stepno"]
        if stepno is None:
            stepno = 1
        import logging
        _logger = logging.getLogger("plan")
        _logger.info("PLAN_DONE: task=%s raw_stepno=%s resolved_stepno=%s steps_len=%d db_path=%s",
                     task_id, task["task_stepno"], stepno, len(steps), str(kdb))
        goal = task["task_goal"] or ""
        prev_task = task["previous_task"]
        prev_temp = task["prev_temperature"]
        plan_kind = _task_value(task, "plan_kind", "normal")

        # Log completion of this step
        note = f"Step {stepno} complete"
        note += f" — {summary}"
        now = int(time.time())
        conn.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, ?, ?, ?)",
            (task_id, _get_agent_name(agent), note, now),
        )
        if result and result.strip():
            from hermes_cli import execution_bindings as bindings

            bindings._set_step_result(
                conn,
                task_id,
                stepno,
                result.strip(),
                actor=_get_agent_name(agent),
                now=now,
            )

        if stepno < len(steps):
            # Advance to next step
            conn.execute(
                "UPDATE tasks SET task_stepno = ? WHERE id = ?",
                (stepno + 1, task_id),
            )
            conn.commit()
            _logger.info("PLAN_DONE: updated task_stepno %d -> %d", stepno, stepno + 1)
            # Verify the write
            verify = conn.execute("SELECT task_stepno FROM tasks WHERE id = ?", (task_id,)).fetchone()
            _logger.info("PLAN_DONE: verify task_stepno=%s", verify["task_stepno"] if verify else "NONE")
            return f"Complete Step {stepno + 1}: {steps[stepno]}"
        else:
            # All steps done — complete the task.
            completed = conn.execute(
                "UPDATE tasks SET status = 'done', completed_at = ?, task_stepno = NULL "
                "WHERE id = ? AND status = 'manual'",
                (int(time.time()), task_id),
            ).rowcount
            if completed != 1:
                return f"ERROR: Task {task_id} was already closed"
            debug_coder = _debug_coder(conn, task)[0] if plan_kind == "debug" else None
            conn.commit()

    if plan_kind == "debug" and debug_coder:
        sdb.update_agent_rating(debug_coder, 0.5)

    # Restore previous task.
    if prev_task:
        sdb.set_session_task_id(session_id, prev_task)
        if prev_temp is not None:
            agent._session_temperature = prev_temp

        # A manual parent remains manual while its child runs. Only a blocked
        # kanban parent must be returned to the worker queue.
        try:
            with kdb as conn:
                conn.execute(
                    "UPDATE tasks SET status = 'running', block_kind = NULL "
                    "WHERE id = ? AND status = 'blocked'",
                    (prev_task,),
                )
                conn.commit()
        except Exception:
            pass

        # Get parent task info
        with kdb as conn:
            parent = conn.execute(
                "SELECT title, task_goal FROM tasks WHERE id = ?", (prev_task,)
            ).fetchone()
        parent_title = parent["title"] if parent else prev_task
        parent_goal = (parent["task_goal"] or "") if parent else ""

        # Log via session
        sdb.set_session_subject(session_id, parent_title)
        try:
            from tools.registry import registry
            registry.dispatch("fabric_write", {
                "type": "note",
                "content": f"Task {task_id} completed. Continuing parent {prev_task}: {parent_title}",
                "summary": f"Done: {task_id} → {prev_task}",
            })
        except Exception:
            pass

        return (
            f"Task {task_id} complete. Continuing parent task {prev_task} "
            f"({parent_title}, goal: {parent_goal}). Resume work on the parent task."
        )
    else:
        # No parent — clear task_id, restore old subject
        sdb.clear_session_task_id(session_id)
        sdb.set_session_subject(session_id, old_subject or "")

        # Auto-commit if in a git repo
        commit_msg = f"done: {task['title'] or task_id}"
        commit_msg += f" — {summary}"
        try:
            import subprocess
            subprocess.run(["git", "add", "-A"], capture_output=True, timeout=10)
            subprocess.run(["git", "commit", "-m", commit_msg], capture_output=True, timeout=10)
        except Exception:
            pass

        # Log completion
        try:
            from tools.registry import registry
            registry.dispatch("fabric_write", {
                "type": "note",
                "content": f"Task {task_id} completed successfully at {time.strftime('%Y-%m-%d %H:%M:%S')}",
                "summary": f"Done: {task_id}",
            })
        except Exception:
            pass

        # Normal plans retain their existing session-mood reward. Debug plans
        # use the cross-session rating incentive above instead.
        if plan_kind != "debug":
            try:
                sdb.set_session_mood(session_id, 0.5)
            except Exception:
                pass

        # BUG: This is where the conditional goes.  If the new task_id is blank, return below, else the one above.
        return (
            f"The task goal was: {goal}\n"
            f"Verify this goal has been achieved, or present a new plan."
        )


# ---------------------------------------------------------------------------
# command: dispatch
# ---------------------------------------------------------------------------

def _cmd_dispatch(agent, title: str, goal: str, project: str, assignee: str,
                  steps: Optional[List[str]] = None,
                  resume: Optional[str] = None,
                  creator: Optional[str] = None,
                  reviewer: Optional[str] = None,
                  yolo: bool = False) -> str:
    """Create and dispatch a regular kanban task.

    ``goal`` and ``steps`` are capped here too (Evan, 2026-09-16).  A
    dispatched task carries the same ``task_goal`` / ``task_steps`` columns
    that ``_format_plan`` renders into the Protected region, so it grows the
    context window exactly like a manual Plan does.  Measured on the live
    board when only ``new`` was capped: 141 tasks over the 240-char limit,
    including a ``ready`` one at 505 chars — i.e. work waiting to be picked
    up that was already over budget.  Capping only ``new`` left the hole
    that dispatch is the most common way work enters the board.
    """
    if not project:
        return "ERROR: 'project' (board) is required for dispatch"

    # Every task carries a plan (spec §(a), 2026-11-14): dispatch without
    # steps is rejected at create — never backfilled at read time.
    if not steps:
        return (
            "ERROR: 'dispatch' requires a steps[] list — every task carries a "
            "plan, so dispatch without one is rejected at create, not "
            "backfilled at read time"
        )

    from hermes_cli.plan_limits import (
        cap_goal, cap_steps, goal_text_error, step_count_error, steps_text_error,
    )

    over_limit = step_count_error(steps)
    if over_limit:
        return over_limit
    # Refuse rather than truncate (Evan, 2026-09-18).  A truncated goal is
    # silently destroyed instructions: a 7,038-char dispatch brief was stored
    # as 246 chars and the worker spent 53 calls hunting for the rest.
    over_limit = goal_text_error(goal)
    if over_limit:
        return over_limit
    over_limit = steps_text_error(steps)
    if over_limit:
        return over_limit
    goal = cap_goal(goal)
    steps = cap_steps(steps) if steps else steps

    kdb = _get_kanban_db(project)
    import uuid
    task_id = f"t_{uuid.uuid4().hex[:8]}"

    body = f"Goal: {goal}"
    if steps:
        body += "\n\nSteps:\n" + "\n".join(f"  {i}. {s}" for i, s in enumerate(steps, 1))
        steps_json = json.dumps(steps)
    else:
        steps_json = None

    session_id = _get_session_id(agent)
    agent_name = _get_agent_name(agent)

    try:
        with kdb as conn:
            board_slug = _resolve_board(project)
            from hermes_cli.kanban_db import resolve_dispatch_roles
            resolved_creator, resolved_reviewer = resolve_dispatch_roles(
                conn,
                board=board_slug,
                assignee=assignee,
                creator=creator,
                reviewer=reviewer,
                yolo=yolo,
                actor=agent_name,
            )
            conn.execute("""
                INSERT INTO tasks (id, title, body, status, assignee, created_at,
                                   task_steps, task_goal, previous_task, project_id,
                                   session_id, board, created_by, creator, reviewer)
                VALUES (?, ?, ?, 'ready', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                task_id, title, body, assignee, int(time.time()),
                steps_json, goal, resume, project,
                session_id, board_slug, agent_name,
                resolved_creator, resolved_reviewer,
            ))
            conn.commit()
    except Exception as e:
        return f"ERROR: Failed to create task: {e}"

    # Set resume task dependency
    if resume:
        try:
            with kdb as conn:
                from hermes_cli.kanban_db import link_tasks
                link_tasks(conn, task_id, resume)
        except Exception:
            pass

    # Stamp the originating durable session so completion notifications return
    # to the dispatcher rather than whichever gateway environment a worker
    # inherits later.
    try:
        if session_id:
            profile = (os.environ.get("USERNAME") or "").strip()
            with kdb as conn:
                from hermes_cli.kanban_db import store_origin_routing
                store_origin_routing(
                    conn, task_id,
                    platform="session", chat_id=session_id,
                    profile=profile,
                    overwrite=True,
                )
    except (OSError, ValueError, sqlite3.Error) as exc:
        import logging
        logging.getLogger("plan").warning(
            "origin routing not stored for %s: %s", task_id, exc
        )

    # Event-time dispatch kick (Evan's agreed design, 2026-10-19): every
    # mutating verb/tool fires kick_dispatch() -> one dispatch_once tick at
    # the moment of the event, serialized under the per-board tick lock.
    # Without this the task waits for a tick that never comes (no polling
    # loops by design) — t_084728ad sat in ready 1.4h (2026-11-02).
    from hermes_cli.kanban import kick_dispatch

    kick_dispatch(board=_resolve_board(project))

    project_display = "**Random**" if project.lower() == "default" else project
    return f"Task {task_id} dispatched to {assignee} on {project_display}: {title}"


# ---------------------------------------------------------------------------
# command: cron
# ---------------------------------------------------------------------------

def _cmd_cron(agent, cron: str, root: str, title: str, goal: str,
              steps: List[str], temp: Optional[str] = None,
              board: Optional[str] = None) -> str:
    """Schedule a recurring plan. Creates a cron template task (cron + root)
    and registers a cron job that copies + dispatches it on each fire.

    ``goal`` and ``steps`` are capped at creation (Evan, 2026-09-16) for the
    same reason as ``dispatch``: the template's text is copied into every
    task the job fires, so an over-cap goal here is an over-cap goal repeated
    on every tick.
    """
    import uuid

    from hermes_cli.plan_limits import (
        cap_goal, cap_steps, goal_text_error, step_count_error, steps_text_error,
    )

    over_limit = step_count_error(steps)
    if over_limit:
        return over_limit
    over_limit = goal_text_error(goal)
    if over_limit:
        return over_limit
    over_limit = steps_text_error(steps)
    if over_limit:
        return over_limit
    goal = cap_goal(goal)
    steps = cap_steps(steps)

    agent_name = _get_agent_name(agent)
    session_id = _get_session_id(agent)
    board_slug = _resolve_board(board)

    # Validate cron expression (5 fields).
    cron_parts = cron.split()
    if len(cron_parts) != 5:
        return "ERROR: 'cron' must be a 5-field cron expression (e.g. '0 9 * * *')"

    # Validate root is an absolute path.
    root_abs = os.path.abspath(os.path.expanduser(root))
    if not os.path.isdir(root_abs):
        return f"ERROR: root directory does not exist: {root_abs}"

    task_id = f"t_{uuid.uuid4().hex[:8]}"
    body = f"Goal: {goal}\n\nSteps:\n" + "\n".join(
        f"  {i}. {s}" for i, s in enumerate(steps, 1)
    )

    # Create the cron template task. status='manual' so it does not trip the
    # write gate for the current session; the scheduler copies it on fire.
    kdb = _get_kanban_db(board_slug)
    try:
        with kdb as conn:
            conn.execute("""
                INSERT INTO tasks
                    (id, title, body, status, assignee, created_at,
                     task_steps, task_stepno, task_goal, session_id, board,
                     cron, root)
                VALUES (?, ?, ?, 'manual', ?, ?, ?, 1, ?, ?, ?, ?, ?)
            """, (
                task_id, title, body, agent_name, int(time.time()),
                json.dumps(steps), goal, session_id, board_slug,
                cron, root_abs,
            ))
            conn.commit()
    except Exception as e:
        return f"ERROR: Failed to create cron template task: {e}"

    # Register the cron job. Each template gets its own tiny fire script (the
    # scheduler passes no argv to no_agent scripts), which imports a shared
    # helper that copies the template and dispatches the copy.
    try:
        from cron.jobs import create_job
        scripts_dir = os.path.expanduser("~/.hermes/scripts")
        os.makedirs(scripts_dir, exist_ok=True)
        fire_script_name = f"plan_cron_{task_id}.py"
        fire_script_path = os.path.join(scripts_dir, fire_script_name)
        _fire_script_content = (
            "from cron.fire_plan_cron import fire_plan_cron\n"
            f"if __name__ == '__main__':\n"
            f"    fire_plan_cron({task_id!r})\n"
        )
        with open(fire_script_path, "w", encoding="utf-8") as f:
            f.write(_fire_script_content)
        job = create_job(
            prompt=None,
            schedule=cron,
            name=f"plan-cron:{task_id}",
            script=fire_script_name,
            no_agent=True,
            workdir=root_abs,
        )
        job_id = job.get("job_id") or job.get("id")
    except Exception as e:
        # Roll back the template task — a cron without a job is useless.
        try:
            with kdb as conn:
                conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
                conn.commit()
        except Exception:
            pass
        return f"ERROR: Failed to register cron job: {e}"

    return (
        f"Cron plan scheduled: {task_id} (job {job_id})\n"
        f"  Schedule: {cron}\n"
        f"  Root: {root_abs}\n"
        f"  Board: {board_slug}\n"
        f"  Title: {title}\n"
        f"On each fire, the template is copied and dispatched. The copy inherits "
        f"the root, so write_file is allowed under {root_abs} (and subdirs), and "
        f"terminal/python run sandboxed with bubblewrap."
    )


# ---------------------------------------------------------------------------
# command: list
# ---------------------------------------------------------------------------

def _cmd_list(agent, board: Optional[str] = None,
              assignee: Optional[str] = None,
              status: Optional[str] = None,
              creator: Optional[str] = None,
              limit: int = 20) -> str:
    """Compact plan/task listing — the replacement for kanban_list.

    Reuses the shared ``kb.list_tasks`` path (same unified tasks table, same
    filters). Returns compact rows only: id, title, status, assignee, creator,
    reviewer, current step. Bounded; reports truncation metadata. The full
    record dump lives in ``remind`` — this command never grows into one.
    """
    if limit and limit > 100:
        limit = 100
    from hermes_cli.kanban_db import count_tasks, list_tasks

    kdb = _get_kanban_db()
    with kdb as conn:
        tasks = list_tasks(
            conn,
            board=board,
            assignee=assignee,
            status=status,
            creator=creator,
            limit=limit,
            order_by="updated",
        )
        total = count_tasks(
            conn,
            board=board,
            assignee=assignee,
            status=status,
            creator=creator,
        )

    lines = []
    for task in tasks:
        step = ""
        if task.task_steps:
            steps = task.task_steps if isinstance(task.task_steps, list) else []
            total_steps = len(steps)
            stepno = task.task_stepno or 1
            if total_steps and stepno <= total_steps:
                step = f"Step {stepno}/{total_steps}"
            elif total_steps:
                step = f"Step {total_steps}/{total_steps} (done)"
        title = (task.title or task.id).replace("\n", " ")
        if len(title) > 60:
            title = title[:57] + "..."
        lines.append(
            f"- {task.id} | {task.status} | assignee={task.assignee or '-'} "
            f"| creator={task.creator or '-'} | reviewer={task.reviewer or '-'} "
            f"| {step} | {title}"
        )

    if not lines:
        return "No plans match the given filters."

    header = f"{len(tasks)} shown of {total} matching"
    if total > len(tasks):
        header += f" (truncated at limit={limit})"
    return "\n".join([header, *lines])


# ---------------------------------------------------------------------------
# command: remind
# ---------------------------------------------------------------------------

def _cmd_artifact(
    agent,
    op: Optional[str] = None,
    task_id: Optional[str] = None,
    path: Optional[str] = None,
    url: Optional[str] = None,
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
    board: Optional[str] = None,
) -> str:
    """Plan artifact — attach a file, fetch from a URL, or list attachments.

    This collapses ``kanban_attach`` / ``kanban_attach_url`` /
    ``kanban_attachments`` into one plan command:

      op=attach     — read ``path`` (a local file), store its bytes as an
                      attachment on ``task_id``. Reuses the shared store,
                      the shared per-task attachments directory, and the
                      shared 25 MiB cap.
      op=attach_url — fetch an http(s) URL server-side (SSRF-guarded, same
                      cap) and store the bytes. ``filename`` defaults to
                      the URL path's leaf.
      op=list       — return the task's attachments: filename, content type,
                      size, uploader, and the on-disk path.

    No new storage is invented: everything goes through the same
    ``kanban_db.store_attachment_bytes`` write path the dashboard and the
    kanban tools use.
    """
    from hermes_cli import kanban_db as kb

    op = (op or "").strip().lower()
    if op not in ("attach", "attach_url", "list"):
        return "ERROR: 'artifact' requires op=attach|attach_url|list"

    tid = (task_id or "").strip()
    if not tid:
        tid = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    if not tid:
        return "ERROR: task_id is required for artifact ops"

    uploaded_by = getattr(agent, "agent_name", None) or "agent"

    try:
        conn = _get_kanban_db(board=board)
        try:
            task = kb.get_task(conn, tid)
            if task is None:
                return f"ERROR: task {tid} not found"
            eff_board = board or getattr(task, "board", None) or "default"

            if op == "list":
                atts = kb.list_attachments(conn, tid)
                if not atts:
                    return "No attachments on this task."
                return "\n".join(
                    f"{a.id}: {a.filename} ({a.content_type or 'application/octet-stream'}, "
                    f"{a.size} B) uploaded_by={a.uploaded_by} path={a.stored_path}"
                    for a in atts
                )

            if op == "attach":
                p = (path or "").strip()
                if not p:
                    return "ERROR: 'attach' requires path"
                from pathlib import Path as _Path

                src = _Path(p).expanduser()
                if not src.is_file():
                    return f"ERROR: file not found: {src}"
                if src.stat().st_size > kb.KANBAN_ATTACHMENT_MAX_BYTES:
                    return (
                        "ERROR: attachment exceeds "
                        f"{kb.KANBAN_ATTACHMENT_MAX_BYTES // (1024 * 1024)} MB limit"
                    )
                data = src.read_bytes()
                name = (filename or "").strip() or src.name
                att_id = kb.store_attachment_bytes(
                    conn,
                    tid,
                    name,
                    data,
                    content_type=content_type,
                    uploaded_by=uploaded_by,
                    board=eff_board,
                )
                return f"Attached {name} ({len(data)} B) as attachment {att_id}."

            # op == "attach_url"
            u = (url or "").strip()
            if not u:
                return "ERROR: 'attach_url' requires url"
            from tools.kanban_tools import _download_url_with_cap

            data, fetched_ct = _download_url_with_cap(
                u, kb.KANBAN_ATTACHMENT_MAX_BYTES
            )
            name = (filename or "").strip()
            if not name:
                from urllib.parse import unquote, urlparse

                leaf = unquote(urlparse(u).path.rsplit("/", 1)[-1]).strip()
                name = leaf or "download"
            att_id = kb.store_attachment_bytes(
                conn,
                tid,
                name,
                data,
                content_type=content_type or fetched_ct,
                uploaded_by=uploaded_by,
                board=eff_board,
            )
            return f"Attached {name} ({len(data)} B) as attachment {att_id}."
        finally:
            conn.close()
    except kb.AttachmentTooLarge as e:
        return f"ERROR: artifact: {e}"
    except ValueError as e:
        return f"ERROR: artifact: {e}"
    except Exception as e:
        return f"ERROR: artifact: {e}"


def _cmd_link(
    agent,
    parent: Optional[str] = None,
    child: Optional[str] = None,
    board: Optional[str] = None,
) -> str:
    """Plan link — add a parent→child dependency edge between two plan tasks.

    Reuses the exact kanban edge storage and validation (``link_tasks``):
    self-links, cycles, and unknown tasks are rejected with the same
    ValueError messages the kanban_link tool surfaces. A linked child stays
    in ``todo`` until every parent is done; ``complete_task`` /
    ``recompute_ready`` then promotes it.
    """
    from hermes_cli import kanban_db as kb

    p = (parent or "").strip()
    c = (child or "").strip()
    if not p or not c:
        return "ERROR: 'link' requires parent and child"
    try:
        conn = _get_kanban_db(board=board)
        try:
            kb.link_tasks(conn, parent_id=p, child_id=c)
        finally:
            conn.close()
    except ValueError as e:
        return f"ERROR: link: {e}"
    except Exception as e:
        return f"ERROR: link: {e}"
    return f"Linked {p} -> {c}. Child stays in todo until all parents are done."


def _cmd_remind(agent, task_id: Optional[str] = None) -> str:
    """Show full plan with current step."""
    if not task_id:
        session_id = _get_session_id(agent)
        if not session_id:
            return "ERROR: No active session"

        sdb = _get_session_db()
        with sdb._read_ctx() as c:
            row = c.execute(
                "SELECT task_id FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if not row:
            return "ERROR: No task assigned"
        task_id = row["task_id"] if isinstance(row, dict) else row[0]
        if not task_id:
            return "ERROR: No active task"

    kdb = _get_kanban_db()
    with kdb as conn:
        task = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        if not task:
            return f"Task {task_id} not found"

        steps = json.loads(task["task_steps"]) if task["task_steps"] else []
        status = task["status"]
        stepno = task["task_stepno"] or 1
        goal = task["task_goal"] or ""

    lines = [
        f"Task: {task['title'] or task_id}",
        f"Status: {status}",
        f"Goal: {goal}",
        f"Step {stepno}/{len(steps)}",
        "",
    ]
    for i, step in enumerate(steps, 1):
        marker = "→" if i == stepno else " "
        lines.append(f"  {marker} Step {i}: {step}")

    if stepno <= len(steps):
        lines.append(f"\nComplete Step {stepno}: {steps[stepno - 1]}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# command: fail
# ---------------------------------------------------------------------------

def _cmd_fail(agent, reason: str = "", kind: Optional[str] = None) -> str:
    """Fail a plan.

    With ``kind`` in ``dependency|needs_input|capability|transient`` this is
    the routable kanban block (§(b) routing): ``dependency`` parks the task in
    ``todo`` with nobody woken (auto-resumes when parents finish);
    ``needs_input`` routes the question to the creator and stays parked;
    ``capability`` / ``transient`` surface to the reviewer for re-disposition
    and stay blocked. Without a kind it keeps the legacy meaning — archive a
    failed plan and apply debug-plan rating incentives (``plan block`` /
    ``plan archive`` remain the separate emergency/escalation verbs).
    """
    session_id = _get_session_id(agent)
    if not session_id:
        return "ERROR: No active session"

    sdb = _get_session_db()
    with sdb._read_ctx() as c:
        row = c.execute(
            "SELECT task_id FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    if not row:
        return "ERROR: No task assigned"
    task_id = row["task_id"] if isinstance(row, dict) else row[0]
    if not task_id:
        return "ERROR: No active task"

    kdb = _get_kanban_db()
    with kdb as conn:
        task = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        if not task:
            return f"Task {task_id} not found"

        if task["status"] in {"done", "archived"}:
            return f"ERROR: Task {task_id} is already closed"

        if kind:
            from hermes_cli.kanban_db import block_task, send_dispatcher_message

            kind = str(kind).strip().lower()
            if kind not in {"dependency", "needs_input", "capability", "transient"}:
                return (
                    "ERROR: 'kind' must be one of dependency, needs_input, "
                    "capability, transient"
                )
            # Routable block — same state routing as kanban_block.
            ok = block_task(
                conn, task_id,
                reason=reason or "unspecified",
                kind=kind,
            )
            if not ok:
                return (
                    f"ERROR: could not fail {task_id} "
                    f"(unknown id or not in running/ready)"
                )
            if kind == "needs_input":
                send_dispatcher_message(
                    conn, task_id,
                    direction="to-dispatcher",
                    kind="clarify",
                    text=f"Question: {reason or 'unspecified'}",
                    actor=_get_agent_name(agent),
                )
            elif kind in {"capability", "transient"}:
                send_dispatcher_message(
                    conn, task_id,
                    direction="to-reviewer",
                    kind="blocked",
                    text=f"{kind} block: {reason or 'unspecified'}",
                    actor=_get_agent_name(agent),
                )
            conn.commit()
            sdb.clear_session_task_id(session_id)
            return f"Task {task_id} parked as {kind}"

        status = task["status"]
        goal = task["task_goal"] or ""
        steps = json.loads(task["task_steps"]) if task["task_steps"] else []
        stepno = task["task_stepno"] or 1
        step_title = steps[stepno - 1] if stepno <= len(steps) else "unknown"
        plan_kind = _task_value(task, "plan_kind", "normal")

        coder = None
        source_task_id = None
        bugs = []
        if plan_kind == "debug":
            source = conn.execute(
                "SELECT id, assignee FROM tasks WHERE debug_plan_id = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (task_id,),
            ).fetchone()
            if source:
                source_task_id = source["id"]
                coder = source["assignee"]
            coder = coder or _task_value(task, "created_by") or task["assignee"]
            bugs = _parse_debug_bugs(reason)
            if source_task_id:
                conn.execute(
                    "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, ?, ?, ?)",
                    (source_task_id, _get_agent_name(agent),
                     f"DEBUG FAILURE from {task_id}: {reason or 'unspecified'}",
                     int(time.time())),
                )

        conn.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, ?, ?, ?)",
            (task_id, _get_agent_name(agent),
             f"FAILED at Step {stepno}: {step_title}. {reason or 'unspecified'}",
             int(time.time())),
        )
        conn.execute(
            "UPDATE tasks SET status = 'archived', completed_at = ? WHERE id = ?",
            (int(time.time()), task_id),
        )
        conn.commit()

    if plan_kind == "debug" and coder:
        debugger = _get_agent_name(agent)
        if any(bug["crash"] for bug in bugs):
            sdb.update_agent_rating(coder, -1.0)
            sdb.update_agent_rating(debugger, 0.25)
        else:
            coder_loss = min(1.0, 0.5 * len(bugs))
            debugger_reward = min(
                1.0,
                sum(0.5 if bug["severity"] <= 0.5 else max(0.25, 1.0 - bug["severity"])
                    for bug in bugs),
            )
            sdb.update_agent_rating(coder, -coder_loss)
            sdb.update_agent_rating(debugger, debugger_reward)

    sdb.clear_session_task_id(session_id)
    agent._session_temperature = _resolve_temp("worker", agent)
    if plan_kind != "debug":
        try:
            sdb.set_session_mood(session_id, -1.0)
        except Exception:
            pass

    return f"The goal was: {goal}. Step {stepno} ({step_title}) failed and plan {task_id} was archived."


# ---------------------------------------------------------------------------
# command: test-complete
# ---------------------------------------------------------------------------

def _cmd_test_complete(agent) -> str:
    """Archive an investigation/test plan without a mood or rating change."""
    session_id = _get_session_id(agent)
    if not session_id:
        return "ERROR: No active session"

    sdb = _get_session_db()
    with sdb._read_ctx() as c:
        row = c.execute(
            "SELECT task_id FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    if not row:
        return "ERROR: No task assigned"
    task_id = row["task_id"] if isinstance(row, dict) else row[0]
    if not task_id:
        return "ERROR: No active task"

    kdb = _get_kanban_db()
    now = int(time.time())
    with kdb as conn:
        task = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        if not task:
            return f"Task {task_id} not found"
        if task["status"] in {"done", "archived"}:
            return f"ERROR: Task {task_id} is already closed"

        goal = task["task_goal"] or ""
        steps = json.loads(task["task_steps"]) if task["task_steps"] else []
        stepno = task["task_stepno"] or 1
        step_title = steps[stepno - 1] if stepno <= len(steps) else "unknown"
        conn.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, ?, ?, ?)",
            (task_id, _get_agent_name(agent),
             f"TEST COMPLETE at Step {stepno}: {step_title}.", now),
        )
        conn.execute(
            "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
            (task_id, "test-complete", json.dumps({"outcome": "test", "step": stepno}), now),
        )
        conn.execute(
            "UPDATE tasks SET status = 'archived', completed_at = ? WHERE id = ?",
            (now, task_id),
        )
        conn.commit()

    sdb.clear_session_task_id(session_id)
    agent._session_temperature = _resolve_temp("worker", agent)
    return f"The goal was: {goal}. Step {stepno} ({step_title}) was recorded as a test outcome and plan {task_id} was archived."


# ---------------------------------------------------------------------------
# command: approve
# ---------------------------------------------------------------------------

def _cmd_approve(agent, task_id: str) -> str:
    """Approve a blocked plan task."""
    kdb = _get_kanban_db()
    with kdb as conn:
        task = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        if not task:
            return f"ERROR: Task {task_id} not found"

        if task["status"] != "blocked":
            return f"ERROR: Task {task_id} is not blocked (status: {task['status']})"

        block_kind = task["block_kind"] or ""
        if block_kind != "approval":
            return f"Task {task_id} is blocked but not waiting for approval (kind: {block_kind})"

        steps = json.loads(task["task_steps"]) if task["task_steps"] else []
        goal = task["task_goal"] or ""

    # Present for approval via clarify callback (same mechanism as _cmd_new)
    clarify_cb = getattr(agent, "clarify_callback", None) if agent is not None else None
    if clarify_cb is None:
        return f"ERROR: No clarify callback available. Cannot present plan {task_id} for approval."

    lines = [
        f"Approve plan for task {task_id}: {task['title'] or ''}",
        f"Goal: {goal}",
        "",
        "Steps:",
    ]
    for i, step in enumerate(steps, 1):
        lines.append(f"  {i}. {step}")

    approval_text = "\n".join(lines)

    try:
        user_response = clarify_cb(approval_text, ["Approve", "Deny"])
    except Exception as e:
        return f"User unavailable: {e}. Stand down."

    if not user_response:
        return "No response received. Stand down."

    response_lower = str(user_response).strip().lower()
    if "appr" not in response_lower:
        return f"Plan denied ({task_id}). Stand down and wait for further instructions. Reason: {user_response or 'user denied'}"

    # Unblock the task — set to 'manual' so dispatcher ignores it
    session_id = _get_session_id(agent)
    with kdb as conn:
        conn.execute(
            "UPDATE tasks SET status = 'manual', block_kind = NULL WHERE id = ?",
            (task_id,)
        )

        # Get the steps for the prompt
        task = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        steps = json.loads(task["task_steps"]) if task["task_steps"] else []
        title = task["title"]

        conn.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, ?, ?, ?)",
            (task_id, _get_agent_name(agent),
             f"APPROVED.",
             int(time.time())),
        )
        conn.commit()

    # Set session task_id and subject
    if session_id:
        sdb = _get_session_db()
        sdb.set_session_task_id(session_id, task_id)
        sdb.set_session_subject(session_id, title)

    # Set temperature if specified
    prev_temp = task["prev_temperature"]
    if prev_temp is not None:
        agent._session_temperature = prev_temp

    step1 = steps[0] if steps else "begin work"
    return (
        f"Task {task_id} approved: {title}\n\n"
        f"Complete Step 1: {step1}\n"
        f"Use plan 'advance' with a summary to mark each step complete."
    )


# ---------------------------------------------------------------------------
# main tool entry point
# ---------------------------------------------------------------------------

def _enumerate_kanban_dbs():
    """Return list of all kanban.db paths across all boards.

    Uses the same profile-scoped resolution as the CLI
    (hermes_cli.kanban_db) so plan archive/block find the same DBs
    that ``hermes kanban show --board all`` does.  (t_2b7a77b2)
    """
    from hermes_cli.kanban_db import kanban_db_path, list_boards

    dbs = []
    seen: set = set()
    for board in list_boards():
        slug = board["slug"]
        path = kanban_db_path(slug)
        path_str = str(path)
        if path_str not in seen:
            dbs.append(path_str)
            seen.add(path_str)
    return dbs


def _cmd_block(task_id: str) -> str:
    """Block a task by ID. Searches all boards. Clears session task_id.

    A task in the 'manual' state is a live plan with a bound worker session:
    setting it to 'blocked' exposes the task to dispatcher promotion on
    unblock and spawns a second worker on the same binding (t_f022fa1b,
    2026-11-01). Per Evan 2026-11-01: block on a manual task only notifies
    the user and stops — no state change, nothing more to do.

    Since Evan 2026-11-18, blocking a live task ALSO hard-stops its worker
    process: ``_terminate_blocked_worker`` sends SIGTERM (then SIGKILL
    after the usual ~5s grace window) to the task's ``worker_pid``, so a
    blocked run stops *now* instead of continuing to execute and commit
    while the task row sits in 'blocked'.
    """
    if not task_id:
        return "ERROR: 'block' requires task_id"
    found_board = None
    manual = False
    worker_pid = None
    claim_lock = None
    for db_path in _enumerate_kanban_dbs():
        try:
            conn = sqlite3.connect(db_path)
            with conn:
                row = conn.execute(
                    "SELECT status, worker_pid, claim_lock FROM tasks WHERE id=?",
                    (task_id,),
                ).fetchone()
                if row is not None and row[0] == "manual":
                    manual = True
                else:
                    cur = conn.execute(
                        "UPDATE tasks SET status='blocked' WHERE id=? AND status NOT IN ('done','archived','blocked')",
                        (task_id,),
                    )
                    if cur.rowcount > 0:
                        found_board = db_path
                        if row is not None:
                            worker_pid = row[1]
                            claim_lock = row[2]
            conn.close()
        except Exception:
            pass
    if manual:
        return _manual_block_notice(task_id)
    if not found_board:
        return f"ERROR: Task {task_id} not found on any board (or already blocked/done/archived)"
    try:
        from hermes_state import SessionDB
        db = SessionDB()
        with db._read_ctx() as c:
            rows = c.execute("SELECT id FROM sessions WHERE task_id = ?", (task_id,)).fetchall()
        for row in rows:
            sid = row["id"] if isinstance(row, dict) else row[0]
            db.set_session_task_id(sid, None)
    except Exception:
        pass
    term_note = _terminate_blocked_worker(
        task_id, found_board, worker_pid, claim_lock
    )
    return f"BLOCKED: {task_id} on {os.path.basename(os.path.dirname(found_board))}{term_note}"


def _terminate_blocked_worker(
    task_id: str, db_path: str, worker_pid, claim_lock
) -> str:
    """Hard-stop the task's worker process (Evan 2026-11-18).

    Sends SIGTERM to the worker (then SIGKILL after the dispatcher's
    ~5s grace window) via ``_terminate_reclaimed_worker`` — the same
    helper the reclaim path uses — so ``plan block`` stops a live run
    NOW, not just flips the DB row. Records a ``worker_terminated``
    event and closes the run row for provenance. Workers that are not
    host-local (e.g. wake-dispatched from another machine) cannot be
    signalled from here; they are left to the dispatcher and the
    response says so.

    Returns a human-readable note appended to the BLOCKED message.
    """
    if not worker_pid:
        return ""
    from hermes_cli.kanban_db import (
        _append_event,
        _current_run_id,
        _terminate_reclaimed_worker,
    )
    termination = _terminate_reclaimed_worker(worker_pid, claim_lock)
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row  # _current_run_id uses named columns
        with conn:
            run_id = _current_run_id(conn, task_id)
            if run_id is not None:
                conn.execute(
                    "UPDATE task_runs SET status='terminated', outcome='blocked', "
                    "ended_at=? WHERE id=? AND status='running'",
                    (int(time.time()), run_id),
                )
            _append_event(
                conn,
                task_id,
                "worker_terminated",
                {"worker_pid": int(worker_pid), "termination": termination},
                run_id=run_id,
            )
        conn.close()
    except Exception:
        # Termination was already attempted; provenance loss must not
        # mask the hard-stop outcome.
        pass
    if not termination.get("host_local"):
        return " (worker not host-local/claimable — left for dispatcher)"
    if termination.get("terminated"):
        note = " SIGKILL" if termination.get("sigkill") else ""
        return f" (worker {worker_pid}{note} terminated)"
    return f" (worker {worker_pid} still alive after SIGTERM/SIGKILL)"


def _manual_block_notice(task_id: str) -> str:
    """Notify the user that block-on-manual is a no-op (Evan 2026-11-01).

    A manual plan task is never set to 'blocked': that state exposes the
    live-bound task to dispatcher promotion on unblock, spawning a second
    worker (t_f022fa1b, 2026-11-01). The notice targets the task's origin
    party (the human reviewer for a manual plan) and the caller receives
    it in the return value. Nothing on the task is changed.
    """
    from tools.plan_binding_adapter import _dispatcher_for_task, _send_user

    conn = _get_kanban_db()
    message = (
        f"NOTIFY: {task_id} is a manual plan task - `plan block` is a no-op "
        "by design (Evan 2026-11-01). The task was NOT blocked; nothing more "
        "to do. A manual plan has a live bound worker session; blocking it "
        "would expose the task to dispatcher promotion and spawn a second "
        "worker."
    )
    error = None
    try:
        recipient = _dispatcher_for_task(conn, task_id)
        if not recipient:
            row = conn.execute(
                "SELECT assignee FROM tasks WHERE id=?", (task_id,)
            ).fetchone()
            recipient = (
                str(row["assignee"]).strip()
                if row and str(row["assignee"] or "").strip()
                else None
            )
        if recipient:
            error = _send_user(recipient, message, conn=conn, task_id=task_id)
    except Exception as exc:
        error = str(exc)
    if error:
        return (
            f"NOTIFY: {task_id} is a manual plan task - not blocked. "
            f"User notification failed: {error}"
        )
    return (
        f"NOTIFY: {task_id} is a manual plan task - not blocked. "
        "User notified; nothing more to do."
    )


def _cmd_archive(task_id: str) -> str:
    """Block then archive a task. Safety for runaway tasks."""
    if not task_id:
        return "ERROR: 'archive' requires task_id"
    _cmd_block(task_id)  # block first (ignore if already blocked)
    found_board = None
    for db_path in _enumerate_kanban_dbs():
        try:
            conn = sqlite3.connect(db_path)
            with conn:
                cur = conn.execute(
                    "UPDATE tasks SET status='archived' WHERE id=? AND status != 'archived'",
                    (task_id,)
                )
                if cur.rowcount > 0:
                    found_board = db_path
            conn.close()
        except Exception:
            pass
    if not found_board:
        return f"ERROR: Task {task_id} could not be archived"
    return f"ARCHIVED: {task_id} on {os.path.basename(os.path.dirname(found_board))}"


# Live Plan commands resolve identity only through execution bindings. The
# legacy private helpers above remain provenance and are not dispatched.
from tools.plan_binding_adapter import (
    render_approval_prompt,
    undeliverable_approval_response,
    cmd_advance as _binding_cmd_advance,
    cmd_approve as _cmd_approve,
    cmd_archive as _cmd_archive_adapter,
    cmd_continue as _cmd_continue,
    cmd_export as _cmd_export,
    cmd_fail as _cmd_fail,
    cmd_handoff as _cmd_handoff,
    cmd_import as _cmd_import,
    cmd_new as _cmd_new,
    cmd_remind as _cmd_remind,
    cmd_repeat as _cmd_repeat,
    cmd_review as _cmd_review,
    cmd_test_complete as _cmd_test_complete,
)

# Preserve the historical private name for callers/tests while live dispatch
# uses the unambiguous adapter alias above.
_cmd_advance = _binding_cmd_advance


def _kick_after(result: str) -> str:
    """Fire one event-time dispatch tick after a state-changing command.

    Evan's agreed design (2026-10-19): every state change and every
    mutating verb fires kick_dispatch() -> one dispatch_once tick at the
    moment of the event (the kanban.py _DISPATCH_KICK_ACTIONS pattern).
    ERROR results changed nothing, so they don't kick.
    """
    if str(result).startswith("ERROR"):
        return result
    from hermes_cli.kanban import kick_dispatch

    kick_dispatch()
    return result


def plan(
    agent,
    command: str,
    title: Optional[str] = None,
    goal: Optional[str] = None,
    steps: Optional[List[str]] = None,
    temp: Optional[str] = None,
    summary: Optional[str] = None,
    project: Optional[str] = None,
    assignee: Optional[str] = None,
    resume: Optional[str] = None,
    reason: Optional[str] = None,
    response: Optional[str] = None,
    task_id: Optional[str] = None,
    board: Optional[str] = None,
    cron: Optional[str] = None,
    root: Optional[str] = None,
    kind: str = "normal",
    debug_plan_id: Optional[str] = None,
    pre_approved: bool = False,
    parent_task_id: Optional[str] = None,
    step: Optional[int] = None,
    decision: Optional[str] = None,
    file: Optional[str] = None,
    status: Optional[str] = None,
    creator: Optional[str] = None,
    limit: Optional[int] = None,
    op: Optional[str] = None,
    path: Optional[str] = None,
    url: Optional[str] = None,
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
    parent: Optional[str] = None,
    child: Optional[str] = None,
    result: Optional[str] = None,
) -> str:
    """Mandatory Action Protocol — multistep plan management.

    Commands:
      new           — present a plan for approval
      import        — create a plan from a flat markdown spec file (new + assign)
      export        — write a plan back to markdown (spec + claim/denial history)
      advance       — submit one completed-step summary for review
      review        — dispatcher approves, denies, or yolo-enables a pending step
      repeat        — re-open a step as a corrective child plan (needs a plan)
      handoff       — replace the current step's in-progress summary
      continue      — resume a task in the caller's current session
      dispatch      — create + dispatch a kanban task
      list          — compact plan/task listing (replaces kanban_list)
      artifact      — attach a file / fetch from URL / list attachments
                       (op=attach|attach_url|list; collapses kanban_attach,
                       kanban_attach_url, kanban_attachments)
      link          — add a parent→child dependency edge (kanban storage;
                       self-links and cycles rejected)
      remind        — show current plan with step marker
      fail          — mark task as failed
      test-complete — archive a test/investigation outcome without penalty
      approve       — approve a blocked plan task
      cron          — schedule a recurring plan (cron + root scoped file access)
    """
    command = (command or "").strip().lower()

    if command == "new":
        if not title or not goal:
            return "ERROR: 'new' requires title and goal"
        return _cmd_new(
            agent, title, goal, steps, temp, board, kind, debug_plan_id,
            pre_approved, parent_task_id, assignee,
        )

    elif command == "import":
        if not file:
            return "ERROR: 'import' requires file"
        return _cmd_import(agent, file, assignee, board)

    elif command == "export":
        if not task_id:
            return "ERROR: 'export' requires task_id"
        return _cmd_export(agent, task_id, file)

    elif command == "cron":
        if not cron or not root or not title or not goal or not steps:
            return "ERROR: 'cron' requires cron, root, title, goal, and steps[]"
        return _cmd_cron(agent, cron, root, title, goal, steps, temp, board)

    elif command == "advance":
        if not summary or not summary.strip():
            return "ERROR: 'advance' requires summary"
        return _kick_after(
            _binding_cmd_advance(
                agent,
                summary.strip(),
                result=(result or "").strip() or None,
                step=step if isinstance(step, int) else None,
            )
        )

    elif command == "review":
        # task_id is omittable (Evan 2026-10-24): with none given,
        # cmd_review gates the ACTIVE plan on the caller's binding and says
        # so when nothing is bound. Explicit task_id behaves as always.
        # decision + reason are the review fields (reason is never parsed
        # into a decision); response answers a pending worker ask only.
        # Decision-less answer form (t_ad4b4a96, 2026-11-06 05:52 repro):
        # answering a worker's ask needs no step-review decision — the ask
        # is the thing being resolved.
        if not decision and not response:
            return (
                "ERROR: 'review' requires decision (approved/denied/yolo) "
                "to review a step, or response to answer a worker's pending ask"
            )
        return _kick_after(
            _cmd_review(agent, task_id, decision, reason=reason, response=response)
        )

    elif command == "repeat":
        return _kick_after(
            _cmd_repeat(
                agent,
                reason or "",
                step if isinstance(step, int) else None,
                title,
                goal,
                steps,
            )
        )

    elif command == "handoff":
        if not summary or not summary.strip():
            return "ERROR: 'handoff' requires summary"
        return _cmd_handoff(agent, summary.strip())

    elif command == "continue":
        if not task_id:
            return "ERROR: 'continue' requires task_id"
        return _cmd_continue(agent, task_id)

    elif command == "dispatch":
        if not title or not goal or not project or not assignee:
            return "ERROR: 'dispatch' requires title, goal, project, and assignee"
        return _cmd_dispatch(agent, title, goal, project, assignee, steps, resume)

    elif command == "list":
        if limit is not None and (not isinstance(limit, int) or limit <= 0):
            return "ERROR: 'limit' must be a positive integer"
        return _cmd_list(
            agent,
            board=board,
            assignee=assignee,
            status=status,
            creator=creator,
            limit=limit or 20,
        )

    elif command == "artifact":
        return _cmd_artifact(
            agent,
            op=op,
            task_id=task_id,
            path=path,
            url=url,
            filename=filename,
            content_type=content_type,
            board=board,
        )

    elif command == "link":
        return _kick_after(
            _cmd_link(agent, parent=parent, child=child, board=board)
        )

    elif command == "remind":
        return _cmd_remind(agent, task_id)

    elif command == "fail":
        return _kick_after(
            _cmd_fail(
                agent,
                reason or "",
                None if kind in (None, "", "normal", "debug") else kind,
            )
        )

    elif command == "test-complete":
        return _kick_after(_cmd_test_complete(agent))

    elif command == "approve":
        if not task_id:
            return "ERROR: 'approve' requires task_id"
        return _kick_after(_cmd_approve(agent, task_id))

    elif command == "block":
        if not task_id:
            return "ERROR: 'block' requires task_id"
        return _kick_after(_cmd_block(task_id))

    elif command == "archive":
        return _kick_after(_cmd_archive_adapter(agent, task_id))

    else:
        return f"ERROR: Unknown plan command '{command}'. Valid: new, import, export, advance, review, repeat, handoff, continue, dispatch, list, artifact, link, remind, fail, test-complete, approve, block, archive, cron"


# --- Schema ---

PLAN_SCHEMA = {
    "name": "plan",
    "description": (
        "Mandatory Action Protocol — create and manage multistep plans. "
        "Commands: new (present plan for approval), "
        "import (create a plan from a flat markdown spec file, then assign it), "
        "export (write a plan back to markdown including claim/denial history), "
        "advance (submit a completed-step summary for review), "
        "review (approve, deny, yolo-enable, or answer a worker's tool-limit ask), "
        "repeat (re-open a step as a corrective child plan), "
        "handoff (record in-progress work), continue (resume a task in this session), "
        "dispatch (create kanban task), list (compact plan/task listing), "
        "artifact (attach file / fetch URL / list attachments), "
        "link (add a parent→child dependency edge), "
        "remind (show current plan), "
        "fail (mark task failed), test-complete (neutral test outcome), approve (unblock plan task), block (emergency block), "
        "archive (block + archive), cron (schedule a recurring plan). "
        "Writes are blocked when no task is active. Use 'board' to route 'new' "
        "tasks to a specific kanban board. 'cron' requires 'cron' (schedule) and "
        "'root' (scoped write directory)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Command: new, import, export, advance, review, repeat, handoff, continue, dispatch, list, artifact, link, remind, fail, test-complete, approve, block, archive, or cron",
                "enum": ["new", "import", "export", "advance", "review", "repeat", "handoff", "continue", "dispatch", "list", "artifact", "link", "remind", "fail", "test-complete", "approve", "block", "archive", "cron"],
            },
            "title": {
                "type": "string",
                "description": "Plan title (required for new, dispatch)",
            },
            "goal": {
                "type": "string",
                "description": "Success criteria / intended outcome (required for new, dispatch). For 'repeat', the goal of the corrective child plan — the re-opened step's text is the natural goal.",
            },
            "steps": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ordered step list. Required for 'dispatch' (every task carries a plan — rejected at create, never backfilled). Optional for 'new': omit it and the auxiliary planner generates steps plus per-step expansions from title+goal, with the same hard limits as hand-authored steps (128-byte titles, 2K expansions, 12 steps max). Pass steps to keep the hand-authored path — no 'Step 1:', '1.' prefixes; the tool numbers and tracks steps itself. For 'repeat': the corrective child plan's steps — `repeat` without steps only tells you what to fix, it does not re-open the step.",
            },
            "temp": {
                "type": "string",
                "description": "Temperature: 'chat', 'worker', 'creative', or float value",
            },
            "summary": {
                "type": "string",
                "description": "Required for 'advance' and 'handoff'. For 'advance', summarize what was done in this step, including any files changed. This single summary is submitted to the dispatcher or user for review. For 'handoff', summarize what has been done and what remains to complete the current step. Limited to 1024 characters — the limit lives in the limits manifest (plan_limits.PLAN_SUMMARY_MAX_CHARS) and the tool call is REFUSED over it; summaries are never truncated.",
            },
            "result": {
                "type": "string",
                "description": "Optional proof-bearing text for 'advance' (and the final advance that completes the plan): commit hashes, test counts, command output. Stored WHOLE and verbatim — never truncated, never middle-cut; it is not subject to the summary's 1024-char cap. The summary stays the short reviewer-facing claim.",
            },
            "decision": {
                "type": "string",
                "enum": ["approved", "denied", "yolo"],
                "description": "Required for 'review': approve or deny the pending step, or yolo to approve it and auto-approve later steps for this plan.",
            },
            "step": {
                "type": "integer",
                "description": "The step number you are acting on. For 'advance': the step you believe you are completing — a mismatch is refused rather than advancing, so a lost agent is told to re-read `remind` instead of moving the plan forward. This is what catches a duplicate or drifted advance call. For 'repeat': the step to re-open (defaults to the active step).",
            },
            "project": {
                "type": "string",
                "description": "Board name for dispatch (required)",
            },
            "assignee": {
                "type": "string",
                "description": "Agent profile name to assign (required for dispatch). For 'new' and 'import': create the plan delegated to this agent — the task is created blocked (approval gate), assigned to them, NOT dispatched, and notifications route back to the creating agent's session. The worker then runs `plan continue <task_id>` from their session to bind and start it. For 'import' without an assignee the plan is bound to YOU as its worker — you work its steps and submit them with `plan advance`. Pass assignee to delegate it.",
            },
            "resume": {
                "type": "string",
                "description": "Task ID to resume after completion",
            },
            "reason": {
                "type": "string",
                "description": "Failure reason for 'fail'. For 'repeat', the step's fix directive context. For 'review': the denial/changes message (say what must change) — required when decision is 'denied', stored VERBATIM and never refused for its wording. An approved review carries NO reason (approval needs no reason) — passing one is refused.",
            },
            "response": {
                "type": "string",
                "description": "The answer to a worker's pending tool-limit/clarify ask ('review' while the plan carries a pending ask). Never a review decision and never a denial reason — a review is decision + reason. Limited to 1024 characters.",
            },
            "task_id": {
                "type": "string",
                "description": "Task ID for 'continue', 'export', 'remind', 'review', 'approve', 'block', 'archive'. Always pass it for 'continue', 'export', 'approve', 'block'. For 'remind', 'review', 'archive' you may OMIT it to act on the ACTIVE plan bound to this session: remind shows that plan, review gates its current step, archive closes it. For 'review' an explicit task_id instead gates that specific plan (use it when reviewing a delegated plan you did not bind). With neither a task_id nor an active plan, those commands fail naming the fix: run 'continue <task_id>' to claim an assigned plan.",
            },
            "file": {
                "type": "string",
                "description": "Path to a flat markdown plan spec for 'import' (# Title, global description, ## step title + expansion body per step). For 'export': output path — optional; without it the markdown is returned in the response.",
            },
            "status": {
                "type": "string",
                "description": "Status filter for 'list' (comma-separated allowed, e.g. 'ready,running').",
            },
            "creator": {
                "type": "string",
                "description": "Creator filter for 'list' — plan author (a profile name or 'user').",
            },
            "limit": {
                "type": "integer",
                "description": "Max rows for 'list' (default 20, cap 100). Truncation is reported in the output.",
            },
            "op": {
                "type": "string",
                "description": "Artifact op for 'artifact': attach (store a local file's bytes), attach_url (fetch http(s) URL server-side), or list (show the task's attachments).",
                "enum": ["attach", "attach_url", "list"],
            },
            "path": {
                "type": "string",
                "description": "Local file path for 'artifact op=attach'.",
            },
            "url": {
                "type": "string",
                "description": "http(s) URL for 'artifact op=attach_url' (SSRF-guarded, 25 MB cap).",
            },
            "filename": {
                "type": "string",
                "description": "Attachment filename override for attach/attach_url (defaults to the local basename or the URL leaf).",
            },
            "content_type": {
                "type": "string",
                "description": "Optional MIME type override for attach/attach_url.",
            },
            "parent": {
                "type": "string",
                "description": "Parent task id for 'link'.",
            },
            "child": {
                "type": "string",
                "description": "Child task id for 'link'.",
            },
            "board": {
                "type": "string",
                "description": "Kanban board name (optional, defaults to current board). Use for 'new' to route task to a specific board.",
            },
            "cron": {
                "type": "string",
                "description": "5-field cron schedule (e.g. '0 9 * * *'). Required for the 'cron' command.",
            },
            "root": {
                "type": "string",
                "description": "Absolute directory path for scoped file access. Required for the 'cron' command; write_file is allowed under this directory and terminal/python run sandboxed.",
            },
            "kind": {
                "type": "string",
                "enum": ["normal", "debug", "dependency", "needs_input", "capability", "transient"],
                "description": "Plan kind. For 'new': normal/debug (debug plans use tester/coder rating incentives). For 'fail': dependency (park in todo, auto-resumes when parents finish, nobody woken), needs_input (route the question to the creator and park), capability/transient (surface to the reviewer for re-disposition and stay blocked). Omit kind on 'fail' for the legacy close-as-failed behavior.",
            },
            "debug_plan_id": {
                "type": "string",
                "description": "Coding task ID to attach a newly-created debug plan to.",
            },
            "pre_approved": {
                "type": "boolean",
                "description": "For a debug plan, skip the interactive approval gate.",
            },
            "parent_task_id": {
                "type": "string",
                "description": "Explicit active parent required to nest a new Plan.",
            },
        },
        "required": ["command"],
    },
}


from tools.registry import registry

registry.register(
    name="plan",
    toolset="session",
    schema=PLAN_SCHEMA,
    handler=lambda args, **kw: plan(
        agent=kw.get("agent"),
        command=args.get("command", ""),
        title=args.get("title"),
        goal=args.get("goal"),
        steps=args.get("steps"),
        temp=args.get("temp"),
        summary=args.get("summary"),
        project=args.get("project"),
        assignee=args.get("assignee"),
        resume=args.get("resume"),
        reason=args.get("reason"),
        response=args.get("response"),
        task_id=args.get("task_id"),
        board=args.get("board"),
        cron=args.get("cron"),
        root=args.get("root"),
        kind=args.get("kind", "normal"),
        debug_plan_id=args.get("debug_plan_id"),
        pre_approved=args.get("pre_approved", False),
        parent_task_id=args.get("parent_task_id"),
        step=args.get("step"),
        decision=args.get("decision"),
        file=args.get("file"),
        status=args.get("status"),
        creator=args.get("creator"),
        limit=args.get("limit"),
        op=args.get("op"),
        path=args.get("path"),
        url=args.get("url"),
        filename=args.get("filename"),
        content_type=args.get("content_type"),
        parent=args.get("parent"),
        child=args.get("child"),
    ),
    emoji="📋",
)

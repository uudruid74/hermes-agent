"""CLI for the Hermes Kanban board — ``hermes kanban …`` subcommand.

Exposes the full Kanban command surface documented in the design spec
(``docs/hermes-kanban-v1-spec.pdf``).  All DB work is delegated to
``kanban_db``.  This module adds:

  * Argparse subcommand construction (``build_parser``).
  * Argument dispatch (``kanban_command``).
  * Output formatting (plain text + ``--json``).
  * A short shared helper that parses a single slash-style string
    (used by ``/kanban …`` in CLI and gateway) and forwards it to the
    argparse surface.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shlex
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_swarm as ks


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------

_STATUS_ICONS = {
    "todo":     "◻",
    "ready":    "▶",
    "running":  "●",
    "scheduled":"⏱",
    "blocked":  "⊘",
    "attention":"⚑",
    "done":     "✓",
    "archived": "—",
}


def _fmt_ts(ts: Optional[int]) -> str:
    if not ts:
        return ""
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _fmt_task_line(t: kb.Task, *, board: Optional[str] = None) -> str:
    icon = _STATUS_ICONS.get(t.status, "?")
    assignee = t.assignee or "(unassigned)"
    tenant = f" [{t.tenant}]" if t.tenant else ""
    board_tag = f"  [{board}]" if board else ""
    return f"{icon} {t.id}  {t.status:8s}  {assignee:20s}{tenant}  {t.title}{board_tag}"


def _task_to_dict(t: kb.Task) -> dict[str, Any]:
    return {
        "id": t.id,
        "title": t.title,
        "body": t.body,
        "assignee": t.assignee,
        "status": t.status,
        "priority": t.priority,
        "tenant": t.tenant,
        "workspace_kind": t.workspace_kind,
        "workspace_path": t.workspace_path,
        "branch_name": t.branch_name,
        "project_id": t.project_id,
        "created_by": t.created_by,
        "created_at": t.created_at,
        "started_at": t.started_at,
        "completed_at": t.completed_at,
        "result": t.result,
        "skills": list(t.skills) if t.skills else [],
        "max_retries": t.max_retries,
        "model_override": t.model_override,
        "provider_override": t.provider_override,
        "session_id": t.session_id,
        "workflow_template_id": t.workflow_template_id,
        "current_step_key": t.current_step_key,
    }


def _run_state_kwargs(args: argparse.Namespace) -> Optional[dict[str, str]]:
    st = getattr(args, "state_type", None)
    sn = getattr(args, "state_name", None)
    if (st is None) != (sn is None):
        return None
    if st is None:
        return {}
    return {"state_type": st, "state_name": sn}


def _parse_workspace_flag(value: str) -> tuple[str, Optional[str]]:
    """Parse ``--workspace`` into ``(kind, path|None)``.

    Accepts: ``scratch``, ``worktree``, ``worktree:<path>``, ``dir:<path>``.
    """
    if not value:
        return ("scratch", None)
    v = value.strip()
    if v in {"scratch", "worktree"}:
        return (v, None)
    for prefix, kind in (("dir:", "dir"), ("worktree:", "worktree")):
        if not v.startswith(prefix):
            continue
        path = v[len(prefix):].strip()
        if not path:
            raise argparse.ArgumentTypeError(
                f"--workspace {prefix} requires a path after the colon"
            )
        return (kind, os.path.expanduser(path))
    raise argparse.ArgumentTypeError(
        f"unknown --workspace value {value!r}: use scratch, worktree, "
        "worktree:<path>, or dir:<path>"
    )


def _parse_branch_flag(value: Optional[str]) -> Optional[str]:
    """Normalize an optional branch name from ``kanban create --branch``."""
    if value is None:
        return None
    branch = value.strip()
    if not branch:
        raise argparse.ArgumentTypeError("--branch requires a non-empty name")
    if branch.startswith("-"):
        raise argparse.ArgumentTypeError("--branch must not start with '-'")
    if any(ch.isspace() for ch in branch):
        raise argparse.ArgumentTypeError("--branch must not contain whitespace")
    return branch


def _check_dispatcher_presence(
    hermes_home: Optional[Path] = None,
) -> tuple[bool, str]:
    """Return ``(running, message)``.

    - ``running=True``: a gateway is alive for this HERMES_HOME and its
      config has ``kanban.dispatch_in_gateway`` on (default). Message
      is a short status line.
    - ``running=False``: either no gateway is running, or the gateway
      is running but the config flag is off. Message is human guidance
      explaining the next step.

    Used by ``hermes kanban create`` (and callers) to warn when a task
    will sit in ``ready`` because nothing is there to pick it up.
    Defensive against import failures and config-read errors — if the
    probe itself errors, we return ``(True, "")`` so we don't spam
    false warnings (better to miss a warning than to cry wolf).

    ``hermes_home`` scopes the probe to a named profile's directory. The
    dashboard plugin API passes it because the dashboard backend process can
    be running under a different HERMES_HOME than the profile the request
    targets, which otherwise produced a "no gateway is running" warning
    against a perfectly healthy profile gateway (#71211). CLI callers leave
    it ``None`` and keep the existing process-level behavior.
    """
    try:
        from gateway.status import resolve_gateway_liveness  # type: ignore
    except Exception:
        return (True, "")  # can't probe — silent
    try:
        # Same shared ladder the dashboard status endpoints use, so a
        # PID-file-less (launch-service-managed) or cross-container gateway
        # is not misreported as absent. use_cache=False: this is a one-shot
        # CLI/create-time probe, not a polling loop, and it must observe the
        # gateway's state right now rather than a cached snapshot.
        liveness = resolve_gateway_liveness(
            profile_dir=hermes_home, use_cache=False
        )
    except Exception:
        return (True, "")  # probe errored — silent
    if liveness.probe_error:
        # The resolver swallows per-rung failures so status endpoints never
        # 500. This caller must still fail OPEN: an unreadable probe means
        # "can't tell", not "no gateway", and warning on it cries wolf.
        return (True, "")
    pid = liveness.pid

    # Even if the gateway is up, dispatch_in_gateway may be off.
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        dispatch_on = bool(cfg.get("kanban", {}).get("dispatch_in_gateway", True))
    except Exception:
        dispatch_on = True  # can't tell — assume default

    if pid and dispatch_on:
        return (True, f"gateway pid={pid}, dispatch enabled")
    if pid and not dispatch_on:
        return (
            False,
            "Gateway is running but kanban.dispatch_in_gateway=false in "
            "config.yaml — the task will sit in 'ready' until you flip it "
            "back on and restart the gateway, OR run the legacy "
            "standalone daemon (`hermes kanban daemon --force`)."
        )
    return (
        False,
        "No gateway is running — the task will sit in 'ready' until you "
        "start it. Run:\n"
        "    hermes gateway start\n"
        "The gateway hosts an embedded dispatcher (tick interval 60s by "
        "default); your task will be picked up on the next tick after "
        "the gateway comes up."
    )


# ---------------------------------------------------------------------------
# Argparse builder
# ---------------------------------------------------------------------------

def build_parser(parent_subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Attach the ``kanban`` subcommand tree under an existing subparsers.

    Returns the top-level ``kanban`` parser so caller can ``set_defaults``.
    """
    kanban_parser = parent_subparsers.add_parser(
        "kanban",
        help="Multi-profile collaboration board (tasks, links, comments)",
        description=(
            "Durable SQLite-backed task board shared across Hermes profiles. "
            "Tasks are claimed atomically, can depend on other tasks, and "
            "are executed by a named profile in an isolated workspace. "
            "See https://hermes-agent.nousresearch.com/docs/user-guide/features/kanban "
            "or docs/hermes-kanban-v1-spec.pdf for the full design."
        ),
    )
    # --- global --board flag ---
    # Applies to every subcommand below. When set, scopes all reads and
    # writes to that board. When omitted, commands that need a board
    # default to the 'default' board — there is NO ambient "current
    # board" pointer anymore (ripped out 2026-11-16: it silently routed
    # wakes, workspaces, and task creation to whatever board someone
    # last "switched" to). Name the board explicitly.
    kanban_parser.add_argument(
        "--board",
        default=None,
        metavar="<slug>",
        help=(
            "Board slug to operate on. Defaults to the 'default' board "
            "when omitted. Use `hermes kanban boards list` to see all "
            "boards."
        ),
    )
    sub = kanban_parser.add_subparsers(dest="kanban_action")

    # --- init ---
    sub.add_parser("init", help="Create kanban.db if missing (idempotent)")

    # --- boards (new in v2: multi-project support) ---
    p_boards = sub.add_parser(
        "boards",
        help="Manage kanban boards (one board per project / workstream)",
        description=(
            "Boards let you separate unrelated streams of work "
            "(projects, repos, domains) into isolated queues. Each "
            "board has its own DB, workspaces directory, and dispatcher "
            "loop — tasks on one board cannot collide with tasks on "
            "another. The first board is 'default' and always exists."
        ),
    )
    boards_sub = p_boards.add_subparsers(dest="boards_action")

    b_list = boards_sub.add_parser(
        "list", aliases=["ls"],
        help="List all boards with task counts",
    )
    b_list.add_argument("--json", action="store_true")
    b_list.add_argument("--all", action="store_true",
                        help="Include archived boards too")

    b_create = boards_sub.add_parser(
        "create", aliases=["new"],
        help="Create a new board",
    )
    b_create.add_argument("slug",
                          help="Board slug (kebab-case, e.g. atm10-server)")
    b_create.add_argument("--name", default=None,
                          help="Human-readable display name (defaults to Title Case of slug)")
    b_create.add_argument("--description", default=None,
                          help="Optional description")
    b_create.add_argument("--icon", default=None,
                          help="Optional emoji or single-character icon for the dashboard")
    b_create.add_argument("--color", default=None,
                          help="Optional hex color (e.g. '#8b5cf6') for the dashboard")
    b_create.add_argument("--switch", action="store_true",
                          help="Switch to the new board after creating it")
    b_create.add_argument("--default-workdir", default=None,
                          help="Default workspace path for tasks created on this board")

    b_rm = boards_sub.add_parser(
        "rm", aliases=["remove", "delete"],
        help="Archive (default) or delete a board",
    )
    b_rm.add_argument("slug")
    b_rm.add_argument("--delete", action="store_true",
                      help="Hard-delete the board directory instead of archiving it. "
                           "Default is to move it to boards/_archived/ so it's recoverable.")

    b_switch = boards_sub.add_parser(
        "switch", aliases=["use"],
        help="REMOVED: there is no ambient 'current board'; pass --board instead",
    )
    b_switch.add_argument("slug")

    b_show = boards_sub.add_parser(
        "show", aliases=[],
        help="Print one board's metadata (name, counts, paths)",
    )
    b_show.add_argument("slug", nargs="?", default=None)

    b_rename = boards_sub.add_parser(
        "rename",
        help="Change a board's human-readable display name (slug is immutable)",
    )
    b_rename.add_argument("slug")
    b_rename.add_argument("name", help="New display name")

    b_set_wd = boards_sub.add_parser(
        "set-default-workdir",
        help="Set the default workspace path for tasks on a board",
    )
    b_set_wd.add_argument("slug")
    b_set_wd.add_argument("path", nargs="?", default=None,
                          help="Absolute path to use as default workdir. Omit to clear.")

    # --- create ---
    p_create = sub.add_parser("create", help="Create a new task")
    p_create.add_argument("title", help="Task title")
    p_create.add_argument("--body", default=None, help="Optional opening post")
    p_create.add_argument("--assignee", default=None, help="Profile name to assign")
    p_create.add_argument("--parent", action="append", default=[],
                          help="Parent task id (repeatable)")
    p_create.add_argument("--workspace", default="scratch",
                          help="scratch | worktree | worktree:<path> | dir:<path> "
                               "(default: scratch)")
    p_create.add_argument("--branch", default=None,
                          help="Branch name for worktree tasks, e.g. wt/t6-wire")
    p_create.add_argument("--project", default=None,
                          help="Link to a project (id or slug). Anchors the task's "
                               "worktree under the project's primary repo with a "
                               "deterministic branch. See `hermes project list`.")
    p_create.add_argument("--tenant", default=None, help="Tenant namespace")
    p_create.add_argument("--priority", type=int, default=0, help="Priority tiebreaker")
    p_create.add_argument("--triage", action="store_true",
                          help="Park in triage — a specifier will flesh out the spec and promote to todo")
    p_create.add_argument("--idempotency-key", default=None,
                          help="Dedup key. If a non-archived task with this key exists, "
                               "its id is returned instead of creating a duplicate.")
    p_create.add_argument("--channel", default=None,
                          help="Explicit origin routing for CLI-created tasks: "
                               "platform:chat_id[:thread_id] or session:<session_id>. "
                               "Only an explicit user-provided destination may store "
                               "a non-session origin (Evan's origin-routing rule).")
    p_create.add_argument("--max-runtime", default=None,
                          help="Per-task runtime cap. Accepts seconds (300) or "
                               "durations (90s, 30m, 2h, 1d). When exceeded, "
                               "the dispatcher SIGTERMs (then SIGKILLs) the worker "
                               "and re-queues the task.")
    p_create.add_argument("--created-by", default="user",
                          help="Author name recorded on the task (default: user)")
    p_create.add_argument("--skill", action="append", default=[], dest="skills",
                          help="Skill to force-load into the worker "
                               "(repeatable). The kanban lifecycle is already "
                               "injected automatically. Example: "
                               "--skill translation --skill github-code-review")
    p_create.add_argument("--max-retries", type=int, default=None,
                          metavar="N",
                          help="Per-task override for the consecutive-failure "
                               "circuit breaker. Trip on the Nth failure — "
                               "e.g. --max-retries 1 blocks on the first "
                               "failure (no retries), --max-retries 3 allows "
                               "two retries. Omit to use the dispatcher's "
                               "kanban.failure_limit config "
                               f"(default {kb.DEFAULT_FAILURE_LIMIT}).")
    p_create.add_argument("--model", default=None, dest="model_override",
                          help="Pin the worker to this model (passed as "
                               "-m <model>) without changing the profile's "
                               "configured model. Combine with --provider "
                               "when the model belongs to a different "
                               "backend than the profile's default.")
    p_create.add_argument("--provider", default=None, dest="provider_override",
                          help="Provider the --model belongs to (passed as "
                               "--provider <name> to the worker). Requires "
                               "--model.")
    p_create.add_argument("--goal", action="store_true", dest="goal_mode",
                          help="Run the worker in a goal loop: after each "
                               "turn a judge checks the response against the "
                               "card title/body and, if not done, the worker "
                               "keeps going in the same session until the "
                               "judge agrees it's complete (or the turn "
                               "budget runs out, which blocks the card for "
                               "review). Best for open-ended cards one shot "
                               "rarely finishes.")
    p_create.add_argument("--goal-max-turns", type=int, default=None,
                          metavar="N", dest="goal_max_turns",
                          help="Turn budget for --goal workers (default 20). "
                               "Ignored without --goal.")
    p_create.add_argument("--initial-status",
                          choices=sorted(kb.VALID_INITIAL_STATUSES),
                          default="running",
                          help="Initial card status. Use 'blocked' for cards "
                               "that require immediate human ops (R3 gate) "
                               "to skip the brief running-to-blocked transition.")
    p_create.add_argument("--json", action="store_true", help="Emit JSON output")

    # --- swarm ---
    p_swarm = sub.add_parser(
        "swarm",
        help="Create a Kanban Swarm v1 graph (parallel workers → verifier → synthesizer)",
    )
    p_swarm.add_argument("goal", help="Swarm goal / final outcome")
    p_swarm.add_argument(
        "--worker",
        action="append",
        default=[],
        metavar="PROFILE:TITLE[:SKILL,SKILL]",
        help="Parallel worker card (repeatable)",
    )
    p_swarm.add_argument("--verifier", required=True, help="Verifier profile")
    p_swarm.add_argument("--synthesizer", required=True, help="Synthesizer/writer profile")
    p_swarm.add_argument("--tenant", default=None, help="Tenant namespace")
    p_swarm.add_argument("--priority", type=int, default=0, help="Priority tiebreaker")
    p_swarm.add_argument("--created-by", default=None, help="Creator/anchor profile")
    p_swarm.add_argument("--idempotency-key", default=None, help="Dedup key for the root card")
    p_swarm.add_argument("--json", action="store_true", help="Emit JSON output")

    # --- list ---
    p_list = sub.add_parser("list", aliases=["ls"], help="List tasks")
    # default=argparse.SUPPRESS: the kanban-level --board flag (line ~246)
    # already parsed a global value into this dest. A subparser default of
    # None would CLOBBER it (argparse applies subparser defaults after the
    # parent parse) — the classic argparse double-definition trap. SUPPRESS
    # leaves the parent value untouched when the subcommand's own flag is
    # absent. <slug|all> 'all' routing lives in kanban_command.
    p_list.add_argument("--board", default=argparse.SUPPRESS, metavar="<slug|all>",
                        help="Board slug, or 'all' to search across all boards")
    p_list.add_argument("--mine", action="store_true",
                        help="Filter by $USERNAME as assignee")
    p_list.add_argument("--assignee", default=None)
    p_list.add_argument("--status", default=None, metavar="<status>",
                        help="Filter by task status. Accepts comma-separated "
                             "values, e.g. --status=running,blocked. "
                             f"Valid: {', '.join(sorted(kb.VALID_STATUSES))}")
    p_list.add_argument("--tenant", default=None)
    p_list.add_argument("--session", default=None,
                        help="Filter by originating chat/agent session id "
                             "(set on tasks created from inside an ACP loop)")
    p_list.add_argument("--archived", action="store_true",
                        help="Include archived tasks")
    p_list.add_argument("--json", action="store_true")
    p_list.add_argument(
        "--sort",
        default=None,
        choices=sorted(kb.VALID_SORT_ORDERS.keys()),
        help="Sort order for listed tasks (default: priority)",
    )
    p_list.add_argument(
        "--workflow-template-id",
        default=None,
        metavar="ID",
        help="Restrict to tasks with this workflow_template_id",
    )
    p_list.add_argument(
        "--step-key",
        default=None,
        dest="current_step_key",
        metavar="KEY",
        help="Restrict to tasks with this current_step_key",
    )

    # --- show ---
    p_show = sub.add_parser("show", help="Show a task with comments + events")
    p_show.add_argument("task_id")
    # default=argparse.SUPPRESS — same clobber guard as list's --board above.
    p_show.add_argument("--board", default=argparse.SUPPRESS, metavar="<slug|all>",
                        help="Board slug, or 'all' to search across all boards")
    p_show.add_argument("--json", action="store_true")
    p_show.add_argument(
        "--state-type",
        choices=("status", "outcome"),
        default=None,
        help="With --state-name: filter listed runs by task_runs column",
    )
    p_show.add_argument(
        "--state-name",
        default=None,
        metavar="VALUE",
        help="With --state-type: keep runs whose column equals this value",
    )

    # --- assign ---
    p_assign = sub.add_parser("assign", help="Assign or reassign a task")
    p_assign.add_argument("task_id")
    p_assign.add_argument("profile", help="Profile name (or 'none' to unassign)")

    # --- set-model (per-task model/provider override) ---
    p_set_model = sub.add_parser(
        "set-model",
        help="Set or clear a task's model/provider override "
             "(takes effect on the next dispatch)",
    )
    p_set_model.add_argument("task_id")
    p_set_model.add_argument(
        "model", nargs="?", default=None,
        help="Model to pin the worker to (or 'none' to clear the override)",
    )
    p_set_model.add_argument(
        "--provider", default=None,
        help="Provider the model belongs to (worker is spawned with "
             "--provider <name>). Cleared together with the model.",
    )

    # --- reclaim / reassign (recovery) ---
    p_reclaim = sub.add_parser(
        "reclaim",
        help="Release an active worker claim on a running task",
    )
    p_reclaim.add_argument("task_id")
    p_reclaim.add_argument(
        "--reason", default=None,
        help="Human-readable reason (recorded on the reclaimed event)",
    )

    p_reassign = sub.add_parser(
        "reassign",
        help="Reassign a task to a different profile, optionally reclaiming first",
    )
    p_reassign.add_argument("task_id")
    p_reassign.add_argument(
        "profile",
        help="New profile name (or 'none' to unassign)",
    )
    p_reassign.add_argument(
        "--reclaim", action="store_true",
        help="Release any active claim before reassigning (required if task is running)",
    )
    p_reassign.add_argument(
        "--reason", default=None,
        help="Human-readable reason (recorded on the reclaimed event)",
    )

    # --- diagnostics (board-wide health) ---
    p_diag = sub.add_parser(
        "diagnostics",
        aliases=["diag"],
        help="List active diagnostics on the current board",
    )
    p_diag.add_argument(
        "--severity",
        choices=["warning", "error", "critical"],
        default=None,
        help="Only show diagnostics at or above this severity",
    )
    p_diag.add_argument(
        "--task",
        default=None,
        help="Only show diagnostics for one task id",
    )
    p_diag.add_argument(
        "--json", action="store_true",
        help="Emit JSON (structured) instead of the default human table",
    )

    # --- link / unlink ---
    p_link = sub.add_parser("link", help="Add a parent->child dependency")
    p_link.add_argument("parent_id")
    p_link.add_argument("child_id")
    p_unlink = sub.add_parser("unlink", help="Remove a parent->child dependency")
    p_unlink.add_argument("parent_id")
    p_unlink.add_argument("child_id")

    # --- claim ---
    p_claim = sub.add_parser(
        "claim",
        help="Atomically claim a ready task (prints resolved workspace path)",
    )
    p_claim.add_argument("task_id")
    p_claim.add_argument("--ttl", type=int, default=kb.DEFAULT_CLAIM_TTL_SECONDS,
                         help="Claim TTL in seconds (default: 900)")

    # --- comment / complete / block / unblock / archive ---
    p_comment = sub.add_parser("comment", help="Append a comment")
    p_comment.add_argument("task_id")
    p_comment.add_argument("text", nargs="+", help="Comment body")
    p_comment.add_argument("--author", default=None,
                           help="Author name (default: $USERNAME or 'user')")
    p_comment.add_argument("--max-len", type=int, default=None,
                           help="Trim the stored comment body to this many characters")

    # --- attach / attachments / attach-rm ---
    p_attach = sub.add_parser("attach", help="Attach a local file to a task")
    p_attach.add_argument("task_id")
    p_attach.add_argument("path", help="Path to the local file to attach")
    p_attach.add_argument("--content-type", default=None,
                          help="MIME type (default: guessed from the file extension)")
    p_attach.add_argument("--name", default=None,
                          help="Stored filename (default: the source file's basename)")
    p_attach.add_argument("--author", default=None,
                          help="uploaded_by label (default: $USERNAME or 'user')")

    p_attachments = sub.add_parser("attachments", help="List a task's attachments")
    p_attachments.add_argument("task_id")
    p_attachments.add_argument("--json", action="store_true")

    p_attach_rm = sub.add_parser("attach-rm", help="Delete an attachment by id")
    p_attach_rm.add_argument("attachment_id", type=int)

    p_complete = sub.add_parser("complete", help="Mark one or more tasks done")
    p_complete.add_argument("task_ids", nargs="+",
                            help="One or more task ids (only --result applies to all of them)")
    p_complete.add_argument("--result", default=None, help="Result summary")
    p_complete.add_argument("--summary", default=None,
                            help="Structured handoff summary for downstream tasks. "
                                 "Falls back to --result if omitted.")
    p_complete.add_argument("--metadata", default=None,
                            help='JSON dict of structured facts (e.g. \'{"changed_files": [...], '
                                 '"tests_run": 12}\'). Stored on the closing run.')

    p_edit = sub.add_parser(
        "edit",
        help="Edit recovery fields on an already-completed task",
    )
    p_edit.add_argument("task_id")
    p_edit.add_argument(
        "--result",
        required=True,
        help="Backfilled task result text for a done task",
    )
    p_edit.add_argument(
        "--summary",
        default=None,
        help="Structured handoff summary. Falls back to --result if omitted.",
    )
    p_edit.add_argument(
        "--metadata",
        default=None,
        help="JSON dict of structured facts to store on the latest completed run.",
    )

    p_block = sub.add_parser("block", help="Mark one or more tasks blocked")
    p_block.add_argument("task_id")
    p_block.add_argument("reason", nargs="*", help="Reason (also appended as a comment)")
    p_block.add_argument("--ids", nargs="+", default=None,
                         help="Additional task ids to block with the same reason (bulk mode)")
    p_block.add_argument(
        "--kind", default=None, choices=sorted(kb.VALID_BLOCK_KINDS),
        help=(
            "Typed block reason. 'dependency' waits in todo (auto-promoted "
            "when parents finish, no human); 'needs_input'/'capability' go to "
            "blocked for a human; 'transient' marks a maybe-flaky failure. "
            "Repeated same-kind re-blocks after unblock route the task to "
            "triage to break unblock loops. Omit for a generic block."
        ),
    )

    p_schedule = sub.add_parser("schedule", help="Park one or more tasks in Scheduled (waiting on time, not human input)")
    p_schedule.add_argument("task_id")
    p_schedule.add_argument("reason", nargs="*", help="Reason/timing note (also appended as a comment)")
    p_schedule.add_argument("--ids", nargs="+", default=None,
                            help="Additional task ids to schedule with the same reason (bulk mode)")

    p_unblock = sub.add_parser(
        "unblock",
        help="Return blocked/scheduled tasks to ready, or todo while parents remain open",
    )
    p_unblock.add_argument(
        "--reason",
        default=None,
        help="Optional reason/note — recorded as a comment before unblocking. Quote multi-word reasons.",
    )
    p_unblock.add_argument("task_ids", nargs="+")

    p_reopen_review = sub.add_parser(
        "reopen-review",
        help="Re-open review on a done/reviewed task — re-wakes the reviewer with the handoff",
    )
    p_reopen_review.add_argument("task_id")
    p_reopen_review.add_argument(
        "reason", nargs="*", help="Why review must run again (recorded on the ask)"
    )

    p_promote = sub.add_parser(
        "promote",
        help="Manually move one or more todo/blocked tasks to ready (recovery path)",
    )
    p_promote.add_argument("task_id")
    p_promote.add_argument(
        "reason",
        nargs="*",
        help="Audit-trail reason (recorded on the task_events row)",
    )
    p_promote.add_argument(
        "--ids",
        nargs="+",
        default=None,
        help="Additional task ids to promote with the same reason (bulk mode)",
    )
    p_promote.add_argument(
        "--force",
        action="store_true",
        help="Promote even if parent dependencies are not yet done/archived",
    )
    p_promote.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the promotion without mutating state",
    )
    p_promote.add_argument(
        "--json",
        dest="json",
        action="store_true",
        help="Emit machine-readable JSON result",
    )

    p_archive = sub.add_parser("archive", help="Archive one or more tasks")
    p_archive.add_argument("task_ids", nargs="*",
                           help="Task ids to archive (default mode)")
    p_archive.add_argument(
        "--rm",
        dest="purge_ids",
        nargs="+",
        default=None,
        help="Permanently delete already-archived task ids from the board",
    )

    # --- tail ---
    p_tail = sub.add_parser("tail", help="Follow a task's event stream")
    p_tail.add_argument("task_id")
    p_tail.add_argument("--interval", type=float, default=1.0)

    # --- dispatch ---
    p_disp = sub.add_parser(
        "dispatch",
        help="One dispatcher pass: reclaim stale, promote ready, spawn workers",
    )
    p_disp.add_argument("--dry-run", action="store_true",
                        help="Don't actually spawn processes; just print what would happen")
    p_disp.add_argument("--max", type=int, default=None,
                        help="Cap number of spawns this pass")
    p_disp.add_argument("--failure-limit", type=int,
                        default=kb.DEFAULT_SPAWN_FAILURE_LIMIT,
                        help=f"Auto-block a task after this many consecutive non-success attempts "
                             f"(spawn_failed, timed_out, or crashed; default: {kb.DEFAULT_SPAWN_FAILURE_LIMIT})")
    p_disp.add_argument("--json", action="store_true")

    # --- daemon (deprecated) ---
    p_daemon = sub.add_parser(
        "daemon",
        help="DEPRECATED — dispatcher now runs in the gateway. Use `hermes gateway start`.",
    )
    p_daemon.add_argument("--interval", type=float, default=60.0,
                          help="Seconds between dispatch ticks (default: 60)")
    p_daemon.add_argument("--max", type=int, default=None,
                          help="Cap number of spawns per tick")
    p_daemon.add_argument("--failure-limit", type=int,
                          default=kb.DEFAULT_SPAWN_FAILURE_LIMIT)
    p_daemon.add_argument("--pidfile", default=None,
                          help="Write the daemon's PID to this file on start")
    p_daemon.add_argument("--verbose", "-v", action="store_true",
                          help="Log each tick's outcome to stdout")
    # Undocumented escape hatch for users who truly cannot run the gateway.
    # Intentionally excluded from --help so nobody discovers it casually and
    # keeps the old double-dispatcher pattern alive.
    p_daemon.add_argument("--force", action="store_true",
                          help=argparse.SUPPRESS)

    # --- watch ---
    p_watch = sub.add_parser(
        "watch",
        help="Live-stream task_events to the terminal (Ctrl+C to exit)",
    )
    p_watch.add_argument("--assignee", default=None,
                         help="Only show events for tasks assigned to this profile")
    p_watch.add_argument("--tenant", default=None,
                         help="Only show events from tasks in this tenant")
    p_watch.add_argument("--kinds", default=None,
                         help="Comma-separated event kinds to include "
                              "(e.g. 'completed,blocked,gave_up,crashed,timed_out')")
    p_watch.add_argument("--interval", type=float, default=0.5,
                         help="Poll interval in seconds (default: 0.5)")

    # --- stats ---
    p_stats = sub.add_parser(
        "stats", help="Per-status + per-assignee counts + oldest-ready age",
    )
    p_stats.add_argument("--json", action="store_true")


    # --- log ---
    p_log = sub.add_parser(
        "log",
        help="Print the worker log for a task (from <kanban-root>/kanban/logs/)",
    )
    p_log.add_argument("task_id")
    p_log.add_argument("--tail", type=int, default=None,
                       help="Only print the last N bytes")

    # --- runs (per-attempt history for a task) ---
    p_runs = sub.add_parser(
        "runs",
        help="Show attempt history for a task (one row per run: profile, "
             "outcome, elapsed, summary)",
    )
    p_runs.add_argument("task_id")
    p_runs.add_argument("--json", action="store_true")
    p_runs.add_argument(
        "--state-type",
        choices=("status", "outcome"),
        default=None,
        help="With --state-name: filter runs by task_runs column",
    )
    p_runs.add_argument(
        "--state-name",
        default=None,
        metavar="VALUE",
        help="With --state-type: keep runs whose column equals this value",
    )

    # --- heartbeat (worker liveness signal) ---
    p_hb = sub.add_parser(
        "heartbeat",
        help="Emit a heartbeat event for a running task (worker liveness signal)",
    )
    p_hb.add_argument("task_id")
    p_hb.add_argument("--note", default=None,
                      help="Optional short note attached to the heartbeat event")

    # --- assignees ---
    p_asg = sub.add_parser(
        "assignees",
        help="List known profiles + per-profile task counts "
             "(union of ~/.hermes/profiles/ and current assignees on the board)",
    )
    p_asg.add_argument("--json", action="store_true")

    # --- context --- (for spawned workers)
    p_ctx = sub.add_parser(
        "context",
        help="Print the full context a worker sees for a task "
             "(title + body + parent results + comments).",
    )
    p_ctx.add_argument("task_id")

    # --- specify --- (triage → todo via auxiliary LLM)
    p_specify = sub.add_parser(
        "specify",
        help="Flesh out a triage-column task into a concrete spec "
             "(title + body) and promote it to todo. Uses the auxiliary "
             "LLM configured under auxiliary.triage_specifier.",
    )
    p_specify.add_argument(
        "task_id",
        nargs="?",
        default=None,
        help="Task id to specify (required unless --all is given)",
    )
    p_specify.add_argument(
        "--all",
        dest="all_triage",
        action="store_true",
        help="Specify every task currently in the triage column",
    )
    p_specify.add_argument(
        "--tenant",
        default=None,
        help="When used with --all, restrict the sweep to this tenant",
    )
    p_specify.add_argument(
        "--author",
        default=None,
        help="Author name recorded on the audit comment "
             "(default: $USERNAME or 'specifier')",
    )
    p_specify.add_argument(
        "--json",
        action="store_true",
        help="Emit one JSON object per task on stdout",
    )

    # --- decompose --- (triage → fan-out via auxiliary LLM + orchestrator)
    p_decompose = sub.add_parser(
        "decompose",
        help="Decompose a triage-column task into a graph of child tasks "
             "routed to specialist profiles by description. Falls back to "
             "specify-style single-task promotion when the task doesn't "
             "benefit from fan-out. Uses auxiliary.kanban_decomposer.",
    )
    p_decompose.add_argument(
        "task_id",
        nargs="?",
        default=None,
        help="Task id to decompose (required unless --all is given)",
    )
    p_decompose.add_argument(
        "--all",
        dest="all_triage",
        action="store_true",
        help="Decompose every task currently in the triage column",
    )
    p_decompose.add_argument(
        "--tenant",
        default=None,
        help="When used with --all, restrict the sweep to this tenant",
    )
    p_decompose.add_argument(
        "--author",
        default=None,
        help="Author name recorded on the audit comment "
             "(default: $USERNAME or 'decomposer')",
    )
    p_decompose.add_argument(
        "--json",
        action="store_true",
        help="Emit one JSON object per task on stdout",
    )

    # --- gc ---
    p_gc = sub.add_parser(
        "gc", help="Garbage-collect archived-task workspaces, old events, and old logs",
    )
    p_gc.add_argument("--event-retention-days", type=int, default=30,
                      help="Delete task_events older than N days for terminal tasks (default: 30)")
    p_gc.add_argument("--log-retention-days", type=int, default=30,
                      help="Delete worker log files older than N days (default: 30)")

    # --- repair ---
    p_repair = sub.add_parser(
        "repair",
        help="Check kanban.db integrity and auto-repair index-only corruption",
        description=(
            "Runs PRAGMA integrity_check on the board's DB and reports the "
            "result. When the failure consists only of index-scoped errors "
            "('wrong # of entries in index <name>' / 'row N missing from "
            "index <name>'), the corrupt file is quarantined to a "
            ".corrupt.<hash>.bak sibling first and the damaged indexes are "
            "rebuilt with REINDEX — the same narrow auto-repair the "
            "connect-time guard applies. Any other corruption class is "
            "reported and left untouched (fail-closed). Exits 0 when the DB "
            "is healthy or was repaired, non-zero when it is still corrupt."
        ),
    )
    p_repair.add_argument("--json", action="store_true",
                          help="Emit the repair report as JSON")

    kanban_parser.set_defaults(_kanban_parser=kanban_parser)
    return kanban_parser


# ---------------------------------------------------------------------------
# Command dispatch
# ---------------------------------------------------------------------------

def kanban_command(args: argparse.Namespace) -> int:
    """Entry point from ``hermes kanban …`` argparse dispatch.

    Returns a shell-style exit code (0 on success, non-zero on error).
    """
    action = getattr(args, "kanban_action", None)
    if not action:
        # No subaction given: print help via the stored parser reference.
        parser = getattr(args, "_kanban_parser", None)
        if parser is not None:
            parser.print_help()
        else:
            print(
                "usage: hermes kanban <action> [options]\n"
                "Run 'hermes kanban --help' for the full list of actions.",
                file=sys.stderr,
            )
        return 0

    # Fast-fail for clearer CLI UX only. The durable trust boundary is lower in
    # hermes_cli.kanban_db, because children can import DB mutators directly.
    if _is_delegated_child_cli_mutation(args):
        print(
            "kanban: delegate_task child contexts cannot mutate Kanban tasks via the CLI",
            file=sys.stderr,
        )
        return 1

    # Board-management commands operate on board metadata and the persisted
    # current-board pointer itself. They must ignore the shared `--board`
    # task-routing override; otherwise `/kanban --board beta boards show`
    # reports beta as the current board even when the on-disk pointer is
    # alpha.
    if action == "boards":
        return _dispatch_boards(args)

    # `--board <slug>` applies to every subcommand below by way of an
    # env-var pin for the duration of this call. Using HERMES_KANBAN_BOARD
    # (rather than threading `board=` through 50+ kb.connect() sites)
    # keeps the patch small and inherits the exact same resolution the
    # dispatcher uses for workers — consistency is a feature here.
    board_override = getattr(args, "board", None)
    board_scope = contextlib.nullcontext()
    if board_override:
        # --board=all is a cross-board search, handled separately for
        # list and show commands.
        if board_override.strip().lower() == "all":
            _all_handlers = {
                "list": _cmd_list_all,
                "ls": _cmd_list_all,
                "show": _cmd_show_all,
            }
            _all_h = _all_handlers.get(action)
            if _all_h:
                return int(_all_h(args) or 0)
            print(
                f"kanban: --board=all is only supported for 'list' and 'show'",
                file=sys.stderr,
            )
            return 2
        try:
            normed = kb._normalize_board_slug(board_override)
        except ValueError as exc:
            print(f"kanban: {exc}", file=sys.stderr)
            return 2
        if not normed:
            print("kanban: --board requires a slug", file=sys.stderr)
            return 2
        # Boards other than 'default' must already exist — typoed slugs
        # would otherwise silently create an empty board.
        if normed != kb.DEFAULT_BOARD and not kb.board_exists(normed):
            print(
                f"kanban: board {normed!r} does not exist. "
                f"Create it with `hermes kanban boards create {normed}`.",
                file=sys.stderr,
            )
            return 1
        board_scope = kb.scoped_current_board(normed)

    # Auto-initialize the DB before dispatching any subcommand. init_db
    # is idempotent, so running it every invocation is cheap (one
    # SELECT against sqlite_master when tables already exist) and
    # prevents "no such table: tasks" on first use from a fresh
    # HERMES_HOME. Previously only `init` and `daemon` triggered
    # schema creation; `create` / `list` / every other command would
    # error out on a fresh install.
    with board_scope:
        # `repair` must dispatch BEFORE the auto-init below: on a corrupt DB
        # init_db() itself raises KanbanDbCorruptError, which would turn
        # every `hermes kanban repair` into "could not initialize database"
        # without ever reaching the repair path.
        if action == "repair":
            return _cmd_repair(args)
        try:
            kb.init_db()
        except Exception as exc:
            print(f"kanban: could not initialize database: {exc}", file=sys.stderr)
            return 1

        handlers = {
            "init":     _cmd_init,
            "create":   _cmd_create,
            "swarm":    _cmd_swarm,
            "list":     _cmd_list,
            "ls":       _cmd_list,
            "show":     _cmd_show,
            "assign":   _cmd_assign,
            "set-model": _cmd_set_model,
            "reclaim":  _cmd_reclaim,
            "reassign": _cmd_reassign,
            "diagnostics": _cmd_diagnostics,
            "diag":     _cmd_diagnostics,
            "link":     _cmd_link,
            "unlink":   _cmd_unlink,
            "claim":    _cmd_claim,
            "comment":  _cmd_comment,
            "attach":   _cmd_attach,
            "attachments": _cmd_attachments,
            "attach-rm": _cmd_attach_rm,
            "complete": _cmd_complete,
            "edit":     _cmd_edit,
            "block":    _cmd_block,
            "schedule": _cmd_schedule,
            "unblock":  _cmd_unblock,
            "promote":  _cmd_promote,
            "reopen-review": _cmd_reopen_review,
            "archive":  _cmd_archive,
            "tail":     _cmd_tail,
            "dispatch": _cmd_dispatch,
            "daemon":   _cmd_daemon,
            "watch":    _cmd_watch,
            "stats":    _cmd_stats,
            "log":      _cmd_log,
            "runs":     _cmd_runs,
            "heartbeat": _cmd_heartbeat,
            "assignees": _cmd_assignees,
            "context":  _cmd_context,
            "specify":  _cmd_specify,
            "decompose":  _cmd_decompose,
            "gc":       _cmd_gc,
        }
        handler = handlers.get(action)
        if not handler:
            print(f"kanban: unknown action {action!r}", file=sys.stderr)
            return 2
        try:
            rc = int(handler(args) or 0)
        except (ValueError, RuntimeError) as exc:
            print(f"kanban: {exc}", file=sys.stderr)
            return 1
        if action in _DISPATCH_KICK_ACTIONS:
            # Event-driven dispatch (no polling): a mutating command just
            # changed what work can run — kick one dispatch tick now.
            kick_dispatch()
        return rc


# CLI actions whose success can enable dispatch work (create/claim/release/
# promote/unblock/decompose/...). Read-only actions never kick.
_DISPATCH_KICK_ACTIONS = frozenset({
    "create", "assign", "set-model", "reclaim", "reassign", "link", "unlink",
    "claim", "complete", "edit", "block", "schedule", "unblock", "promote",
    "reopen-review", "archive", "decompose", "specify",
})


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def _profile_author() -> str:
    """Return the fleet identity for an interactive CLI call."""
    return (os.environ.get("USERNAME") or "").strip() or "user"


_DELEGATED_CHILD_DENIED_ACTIONS: frozenset[str] = frozenset({
    "init",
    "create",
    "swarm",
    "assign",
    "reclaim",
    "reassign",
    "link",
    "unlink",
    "claim",
    "comment",
    "attach",
    "attach-rm",
    "complete",
    "edit",
    "block",
    "schedule",
    "unblock",
    "promote",
    "archive",
    "dispatch",
    "daemon",
    "repair",
    "heartbeat",
    "specify",
    "decompose",
    "gc",
})

_DELEGATED_CHILD_DENIED_BOARD_ACTIONS: frozenset[str] = frozenset({
    "create",
    "new",
    "rm",
    "remove",
    "delete",
    "switch",
    "use",
    "rename",
    "set-default-workdir",
})


def _is_delegated_child_cli_mutation(args: argparse.Namespace) -> bool:
    action = getattr(args, "kanban_action", None)
    if action == "boards":
        boards_action = getattr(args, "boards_action", None) or "list"
        if boards_action not in _DELEGATED_CHILD_DENIED_BOARD_ACTIONS:
            return False
    elif action not in _DELEGATED_CHILD_DENIED_ACTIONS:
        return False
    try:
        from agent.delegation_context import is_delegated_child_process_context

        return is_delegated_child_process_context()
    except Exception:
        return bool(os.environ.get("HERMES_DELEGATED_CHILD_CONTEXT"))


# ---------------------------------------------------------------------------
# Boards management (hermes kanban boards …)
# ---------------------------------------------------------------------------

def _dispatch_boards(args: argparse.Namespace) -> int:
    """Handle ``hermes kanban boards <action>``.

    Boards management is deliberately separate from the task-level
    commands: it operates on the filesystem (board directories,
    ``current`` pointer, ``board.json``), not on the per-board SQLite
    DB, so a fresh HERMES_HOME that has never called ``kanban init``
    can still run ``boards create`` / ``boards list``.
    """
    sub = getattr(args, "boards_action", None) or "list"
    if sub in {"list", "ls"}:
        return _cmd_boards_list(args)
    if sub in {"create", "new"}:
        return _cmd_boards_create(args)
    if sub in {"rm", "remove", "delete"}:
        return _cmd_boards_rm(args)
    if sub in {"switch", "use"}:
        return _cmd_boards_switch(args)
    if sub in {"show", "current"}:
        return _cmd_boards_show(args)
    if sub == "rename":
        return _cmd_boards_rename(args)
    if sub == "set-default-workdir":
        return _cmd_boards_set_default_workdir(args)
    print(f"kanban boards: unknown action {sub!r}", file=sys.stderr)
    return 2


def _board_task_counts(slug: str) -> dict[str, int]:
    """Return ``{status: count}`` for a board. Safe to call on an empty DB."""
    try:
        path = kb.kanban_db_path(board=slug)
        if not path.exists():
            return {}
        with kb.connect_closing(board=slug) as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM tasks "
                "WHERE board=? GROUP BY status",
                (slug,),
            ).fetchall()
        return {r["status"]: int(r["n"]) for r in rows}
    except Exception:
        return {}



_NOTIFY_EMOJI = {
    "todo":     "⬜",
    "ready":    "▶️",
    "running":  "🔄",
    "scheduled":"⏳",
    "blocked":  "🔴",
    "attention":"⚠️",
    "done":     "✅",
    "archived": "📦",
}

def _load_user_profile_env(env: dict, profile: Optional[str]) -> None:
    """Load the origin profile's config and identity into ``env``."""
    if not profile:
        return
    try:
        from hermes_cli.profiles import get_profile_dir

        user_home = get_profile_dir(profile)
    except (ImportError, ValueError) as exc:
        logger.warning(
            "kanban notify could not resolve origin profile=%s: %s",
            profile,
            exc,
        )
        return

    env_path = user_home / ".env"
    env["HERMES_HOME"] = str(user_home)
    env["HERMES_PROFILE"] = profile
    if not env_path.exists():
        return
    try:
        from dotenv import dotenv_values

        for key, val in dotenv_values(str(env_path)).items():
            if val is not None:
                # The origin profile is authoritative. Inherited worker or
                # dispatcher credentials must never win notification routing.
                env[key] = val
    except (ImportError, OSError) as exc:
        logger.warning(
            "kanban notify could not load origin profile=%s env: %s",
            profile,
            exc,
        )


def _signal_cli_wake(session_db: Any, session_id: str) -> bool:
    """SIGUSR1 the live CLI process registered for ``session_id``, if any.

    Signal half of the session wake (t_8140688e): without it the enqueued
    notice just sits in ``session_notices`` until someone drains it by hand.
    Returns True when the signal was delivered.
    """
    if not hasattr(signal, "SIGUSR1"):
        return False
    pid = session_db.get_cli_wake_pid(session_id)
    if pid is None:
        return False
    try:
        os.kill(pid, signal.SIGUSR1)  # windows-footgun: ok — POSIX signal, guarded by hasattr(signal, 'SIGUSR1') above
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _enqueue_kanban_session_notice(task: Any, human_msg: str) -> bool:
    """Queue a notice for the creator's CLI session and wake it (real turn)."""
    if not (task and task.session_id):
        return False

    from hermes_cli.profiles import get_profile_dir
    from hermes_state import SessionDB

    profile_home = get_profile_dir(task.created_by or "default")
    session_db = SessionDB(db_path=profile_home / "state.db")
    try:
        queued = session_db.enqueue_session_notice(task.session_id, human_msg)
        woken = _signal_cli_wake(session_db, task.session_id) if queued else False
    finally:
        session_db.close()

    logger.info(
        "kanban notify target=cli:%s profile=%s adapter=session_notice result=%s woken=%s",
        task.session_id,
        task.created_by or "default",
        "queued" if queued else "session-not-found",
        woken,
    )
    return queued


def _assignee_is_agent_profile(name: str) -> bool:
    """True when *name* is a real agent profile (wakeable via ``-t``)."""
    if not name or name.strip().lower() in ("user", "human", "cli", "system"):
        return False
    try:
        from hermes_cli.profiles import profile_exists
        return bool(profile_exists(name))
    except Exception:
        return False


def _wake_assignee_agent(assignee: str, task_id: str, message: str) -> bool:
    """Wake *assignee*'s agent session via ``hermes send -t`` (fire-and-forget).

    Detached so a slow network can never stall the notification hook; the
    subprocess resolves the bare profile name to the agent's DM wake. The
    ``--task-id`` carry binds the wake to the task so intake scopes the
    woken agent to it. Returns True when the send was launched.
    """
    from hermes_cli._subprocess_compat import spawn_detached

    try:
        proc = spawn_detached(
            ["hermes", "send", "--task-id", task_id, "-t", assignee, message]
        )
    except (OSError, ValueError):
        logger.exception(
            "kanban notify task=%s assignee=%s agent wake failed",
            task_id, assignee,
        )
        return False
    if proc is None:
        logger.warning(
            "kanban notify task=%s assignee=%s agent wake failed to spawn",
            task_id, assignee,
        )
        return False
    logger.info(
        "kanban notify task=%s status change woke assignee=%s adapter=agent_wake result=launched",
        task_id, assignee,
    )
    return True


def _resolve_worker_session(task: Any) -> Optional[tuple[Path, str]]:
    """Resolve the task's live worker session as ``(profile_home, session_id)``.

    Kanban workers bind their session to the claimed task at boot
    (``sessions.task_id`` via ``HERMES_KANBAN_TASK``); that binding is the
    ``cli:<session_id>`` wake target for notifications while the worker runs.
    Returns ``None`` when the task has no live worker session (unstarted,
    finished, or crashed-and-reclaimed without a bound session).
    """
    if task is None:
        return None
    task_id = str(getattr(task, "id", "") or "").strip()
    if not task_id:
        return None
    assignee = str(getattr(task, "assignee", "") or "").strip() or "default"
    try:
        from hermes_cli.profiles import get_profile_dir
        from hermes_state import SessionDB

        profile_home = get_profile_dir(assignee)
    except (ImportError, ValueError) as exc:
        logger.warning(
            "kanban notify could not resolve worker profile=%s: %s",
            assignee,
            exc,
        )
        return None
    session_db = SessionDB(db_path=profile_home / "state.db")
    try:
        session_id = session_db.find_task_session_id(task_id)
    finally:
        session_db.close()
    return (profile_home, session_id) if session_id else None


def _strip_lane_suffix(session_id: str) -> str:
    """Strip a ``:sub-lane`` suffix from a session id (e.g.
    ``20261130_031553_249a6e73:bg-review`` → ``20261130_031553_249a6e73``).

    Executor lanes fork a parent session id with a ``:lane`` suffix
    (t_13a75d38). Identity comparisons against real session rows must use
    the base id — the parent session is the authoritative row.
    """
    if not session_id:
        return ""
    base = session_id.strip()
    while ":" in base:
        base = base.rsplit(":", 1)[0]
    return base


def _wake_task_worker_session(task: Any, payload: str, status: str) -> Optional[str]:
    """Wake the task's live worker session (``cli:<session_id>``) if any.

    Returns the worker session id when the wake was GENUINELY delivered (a
    notice was queued AND the CLI wake signal was sent) — truthy, and usable
    for target-identity dedupe. Returns ``None`` when:

    - there is no live bound worker session,
    - the notice would land in the acting session itself (self-echo,
      t_0bae723b), or
    - the notice was queued but no signal could be delivered (a queued-but-
      unsignalled notice is NOT a wake — it just sits in the queue and must
      never suppress the creator/dispatcher wake).
    """
    worker = _resolve_worker_session(task)
    if worker is None:
        return None
    profile_home, session_id = worker
    actor_session = _acting_session_identity()["HERMES_SESSION_ID"].strip()
    if not actor_session:
        # ContextVar UNSET (bg lane / dispatcher tick): the session
        # authoring this action cannot be read from ContextVars. Fall back
        # to the task's own session binding — if the bound worker session IS
        # the task's originating session, queueing a notice there is a
        # self-echo regardless of the unreadable ContextVar.
        actor_session = _strip_lane_suffix(
            str(getattr(task, "session_id", "") or "").strip()
        )
    if actor_session and actor_session == session_id:
        logger.info(
            "kanban notify task=%s status=%s target=cli:%s suppressed "
            "self-wake (actor session is the worker session)",
            getattr(task, "id", ""),
            status,
            session_id,
        )
        return None
    from hermes_state import SessionDB

    session_db = SessionDB(db_path=profile_home / "state.db")
    try:
        queued = session_db.enqueue_session_notice(session_id, payload)
        # Signal half (t_8140688e): without the SIGUSR1 the notice would sit in
        # the queue until the worker happened to drain it by hand.
        woken = _signal_cli_wake(session_db, session_id) if queued else False
    finally:
        session_db.close()
    logger.info(
        "kanban notify task=%s status=%s target=cli:%s profile=%s "
        "adapter=session_notice result=%s woken=%s",
        getattr(task, "id", ""),
        status,
        session_id,
        getattr(task, "assignee", "") or "default",
        "queued" if queued else "session-not-found",
        woken,
    )
    # A queued-but-unsignalled notice is not a wake (bug 2026-12-02): it
    # returns None so the caller continues to the creator/dispatcher wake.
    return session_id if woken else None


def _worker_wake_covers_creator(
    origin: Optional[dict],
    task: Any,
    worker_session_id: str,
) -> bool:
    """True when the creator/dispatcher wake target IS the worker session that
    was just woken — the same session would receive both wakes, so the bridge
    wake would double-fire the same event.

    Dedupe by REAL target identity (bug 2026-12-02): distinct creator ≠
    worker must always get its wake. Only an origin that resolves to the very
    session woken above suppresses the bridge wake.
    """
    base = _strip_lane_suffix(worker_session_id)
    if not base:
        return False
    # Session-origin task: origin.chat_id IS the creator's session id.
    if origin is not None and str(origin.get("platform") or "").lower() == "session":
        ochat = str(origin.get("chat_id") or "").strip()
        if ochat and _strip_lane_suffix(ochat) == base:
            return True
    # The task's session_id binding stamps the originating session.
    tses = str(getattr(task, "session_id", "") or "").strip()
    if tses and _strip_lane_suffix(tses) == base:
        return True
    return False


def _send_kanban_wake(
    *,
    target: str,
    platform: str,
    chat_id: str,
    thread_id: str,
    chat_type: str,
    payload: str,
    notify_env: dict,
) -> tuple[str, dict]:
    """Inject a Kanban wake through the origin profile's gateway bridge."""
    from gateway.config import Platform
    from gateway.mcp_bridge import bridge_socket_path
    from model_tools import _run_async
    from tools.send_message_tool import _send_via_bridge

    telegram_id = (
        notify_env.get("HERMES_SESSION_TELEGRAM_ID", "").strip()
        or notify_env.get("TELEGRAM_ALLOWED_USERS", "").split(",")[0].strip()
    )
    user_id = (
        notify_env.get("HERMES_SESSION_USER_ID", "").strip()
        or telegram_id
        or "cli"
    )
    user_context = {
        "user_id": user_id,
        "platform_user_id": telegram_id or user_id,
        # USERNAME is the one identity variable (Evan 2026-12-02: no fallback
        # chains, no fabricated "CLI User").
        "sender_name": (
            notify_env.get("HERMES_SESSION_USER_NAME", "").strip()
            or (notify_env.get("USERNAME") or "").strip()
        ),
        "chat_type": chat_type,
    }
    profile_home = notify_env.get("HERMES_HOME")
    bridge_path = bridge_socket_path(profile_home) if profile_home else bridge_socket_path()
    result = _run_async(
        _send_via_bridge(
            Platform(platform),
            chat_id,
            payload,
            thread_id=thread_id or None,
            user_context=user_context,
            bridge_path=bridge_path,
        )
    )
    # L1 law 1 (tests/dispatch/CONTRACT.md): DROPPED IS NEVER SUCCESS.
    # ``_send_via_bridge`` returns the bridge's raw envelope — ``success`` is
    # the transport ack, and post-537a10306c the *intake* outcome rides in
    # ``status``. A wake the gateway dropped (inject accepted, no processing
    # task started) is a hard sender-side error here, otherwise the caller
    # records a wake it never made and skips its session-notice fallback.
    if isinstance(result, dict) and result.get("status") == "dropped":
        return f"mcp_bridge:{bridge_path}", {
            "success": False,
            "status": "dropped",
            "error": result.get("error")
            or f"gateway dropped the wake for {platform}:{chat_id} — no turn spawned",
        }
    return f"mcp_bridge:{bridge_path}", result


def _send_kanban_human_notification(
    *,
    platform: str,
    chat_id: str,
    thread_id: str,
    message: str,
    notify_env: dict,
    ordering: Optional[dict] = None,
) -> tuple[str, dict]:
    """Queue a human notice on the origin profile's live gateway adapter.

    ``ordering`` (optional) stamps the delivery with the task's monotonic
    transition seq so the gateway can drop stale/out-of-order notifications
    (t_d979ec8d).
    """
    from gateway.config import Platform
    from gateway.mcp_bridge import bridge_socket_path
    from model_tools import _run_async
    from tools.send_message_tool import _send_delivery_via_bridge

    profile_home = notify_env.get("HERMES_HOME")
    bridge_path = bridge_socket_path(profile_home) if profile_home else bridge_socket_path()
    ordering_kw = {"ordering": ordering} if ordering else {}
    result = _run_async(
        _send_delivery_via_bridge(
            Platform(platform),
            chat_id,
            message,
            thread_id=thread_id or None,
            bridge_path=bridge_path,
            **ordering_kw,
        )
    )
    return f"mcp_bridge:{bridge_path}", result


def _resolve_session_chat(
    profile: Optional[str], session_id: str
) -> Optional[tuple[str, str, str, str]]:
    """Resolve a session-origin id to (platform, chat_id, chat_type, thread_id).

    Looks up the session row in the origin profile's state.db and parses its
    ``session_key`` (format: agent:<agent>:<platform>:<chat_type>:<chat>).
    The chat_id column is the authoritative chat destination; the key supplies
    the platform. Returns None when the profile or session row can't be read.

    Sub-lane suffix handling (t_13a75d38): a session id may carry an
    executor-lane suffix (e.g. ``20261130_031553_249a6e73:bg-review`` for a
    background-review fork). The suffix is stripped one segment at a time
    until a session row is found — the PARENT session is the authoritative
    coordinate source, never the env mirror (stale-env leak guard).
    """
    if not session_id:
        return None
    try:
        import sqlite3

        from hermes_cli.profiles import get_profile_dir
    except (ImportError, ValueError):
        return None
    try:
        profile_home = get_profile_dir(profile) if profile else None
        if not profile_home:
            return None
        db_path = Path(profile_home) / "state.db"
        if not db_path.exists():
            return None
        # Progressive suffix stripping: try the full id, then drop one
        # `:segment` at a time until a row is found.
        candidate_ids = [session_id]
        base = session_id
        while ":" in base:
            base = base.rsplit(":", 1)[0]
            candidate_ids.append(base)
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            row = None
            for candidate in candidate_ids:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE id = ?",
                    (candidate,),
                ).fetchone()
                if row is not None:
                    break
        finally:
            conn.close()
        if row is None:
            return None
        session_key, chat_id_col = row["session_key"], row["chat_id"]
        thread_col = (
            str(row["thread_id"] or "").strip() if "thread_id" in row.keys() else ""
        )
        # session_key format: agent:<agent>:<platform>:<chat_type>:<chat>[:<thread>]
        parts = (session_key or "").split(":")
        if len(parts) < 5:
            return None
        platform = parts[2]
        chat_type = parts[3] if len(parts) > 4 else "dm"
        chat_id = (chat_id_col or (parts[4] if len(parts) > 4 else "") or "").strip()
        if not platform or not chat_id:
            return None
        # The thread_id column is authoritative; the key's tail is the
        # fallback (topic/group sessions carry the thread there too).
        thread_id = thread_col or (parts[5] if len(parts) > 5 else "")
        return platform, chat_id, chat_type, thread_id
    except (OSError, sqlite3.Error, ImportError, ValueError):
        return None


_WAKE_SELF_ACTOR_VARS = (
    "HERMES_SESSION_ID",
    "HERMES_SESSION_PLATFORM",
    "HERMES_SESSION_CHAT_ID",
    "HERMES_SESSION_THREAD_ID",
    "HERMES_SESSION_PROFILE",
)


def _acting_session_identity() -> dict[str, str]:
    """Best-effort session identity of whatever process/coroutine is driving
    a kanban action, used to suppress self-wakes (t_0bae723b).

    Reads the session ContextVars (gateway-authoritative) with an
    ``os.environ`` fallback for plain CLI processes. When the session-context
    machinery is engaged but a var is ``_UNSET`` — the background dispatcher
    tick inside the gateway, or any concurrent-host task that never bound —
    the process-global ``os.environ`` mirror is stale, so that identity is
    treated as UNKNOWN instead of trusted. Same leak-guard rule as
    ``tools/environments/local.py::_inject_session_context_env``.
    """
    identity: dict[str, str] = {}
    try:
        from gateway.session_context import (
            _UNSET,
            _VAR_MAP,
            session_context_engaged,
        )
        engaged = bool(session_context_engaged())
    except ImportError:
        # No session-context module (unit tests, stripped env): pure
        # os.environ fallback — the legacy single-process CLI case.
        engaged = False
        _VAR_MAP = None
        _UNSET = object()
    for name in _WAKE_SELF_ACTOR_VARS:
        value = None
        var = _VAR_MAP.get(name) if _VAR_MAP else None
        if var is not None:
            value = var.get()
        if value is not None and value is not _UNSET:
            identity[name] = "" if value is None else str(value)
        elif engaged:
            # Engaged but unbound for THIS task: the os.environ mirror
            # belongs to whichever turn wrote it last — unreadable here.
            identity[name] = ""
        else:
            identity[name] = os.environ.get(name, "")
    return identity


def _wake_targets_acting_session(
    origin: Optional[dict],
    platform: str,
    chat_id: str,
    thread_id: str,
    task: Any,
) -> bool:
    """Whether the wake target resolves to the session performing the action.

    A kanban notification wake is injected through the origin profile's
    bridge as a synthetic inbound user message, which STARTS AN AGENT TURN
    in the target session. When the actor and the target are the same
    session, that injection is a self-echo: the agent receives wake events
    for its own claims/comments/completions and can spiral into
    self-reply loops (t_0bae723b). Exact-match only — an unknown actor
    (dispatcher-spawned worker, dispatcher tick) suppresses nothing.
    """
    actor = _acting_session_identity()
    actor_session = actor["HERMES_SESSION_ID"].strip()
    actor_chat = actor["HERMES_SESSION_CHAT_ID"].strip()
    if not actor_session and not actor_chat:
        return False  # unknown actor → never suppress

    origin_platform = str((origin or {}).get("platform") or "").strip().lower()
    origin_session = str((origin or {}).get("chat_id") or "").strip()
    origin_profile = str((origin or {}).get("profile") or "").strip()

    # (a) Session-origin task whose origin session IS the acting session
    # (worker-/CLI-created tasks stamp HERMES_SESSION_ID as the origin).
    if origin_platform == "session" and actor_session and origin_session:
        if actor_session == origin_session:
            return True

    # (a2) The tasks.session_id column stamps the originating session that
    # created the task. Acting from that same session is self-authored,
    # regardless of what the origin comment says (it can be overwritten on
    # re-dispatch while the creation stamp stays put).
    if actor_session and task is not None:
        task_session = str(getattr(task, "session_id", None) or "").strip()
        if task_session and actor_session == task_session:
            return True

    # (b) Actor bound to the exact delivery destination of the wake.
    actor_platform = actor["HERMES_SESSION_PLATFORM"].strip().lower()
    if actor_platform and actor_chat and (
        actor_platform == str(platform or "").strip().lower()
        and actor_chat == str(chat_id or "").strip()
        and (actor["HERMES_SESSION_THREAD_ID"].strip() or "") == (thread_id or "").strip()
    ):
        # Same chat across profiles must still wake: the bridge delivers on
        # the ORIGIN profile's adapter, so a different profile acting in a
        # shared group chat is not the wake target. Empty origin profile
        # (legacy rows) keeps the chat match authoritative.
        if not origin_profile or (
            actor["HERMES_SESSION_PROFILE"].strip() or ""
        ) == origin_profile:
            return True

    # (c) api_server sessions bind chat_id to the RAW session id (see
    # tools/async_delegation.py::_current_origin_session_id), so the
    # actor's chat binding doubles as its session id there.
    actor_profile = actor["HERMES_SESSION_PROFILE"].strip()
    if actor_platform == "api_server" and actor_chat:
        if origin_platform == "session" and actor_chat == origin_session:
            return True
        task_session = str(getattr(task, "session_id", None) or "").strip()
        if task_session and actor_chat == task_session and (
            not origin_profile or actor_profile == origin_profile
        ):
            return True

    return False


def dispatch_settings_from_config() -> dict:
    """Coerce the ``kanban.*`` dispatch settings for :func:`kb.dispatch_once`.

    One implementation of the config plumbing that the gateway startup sync
    and the event kick share. Validation mirrors the historical gateway
    reader: out-of-range values fall back to the library defaults.
    """
    from hermes_cli.config import load_config

    def _pos(value) -> Optional[int]:
        if value is None:
            return None
        try:
            ival = int(value)
        except (TypeError, ValueError):
            return None
        return ival if ival >= 1 else None

    try:
        cfg = load_config()
        k = cfg.get("kanban", {}) if isinstance(cfg, dict) else {}
    except (OSError, ValueError, TypeError):
        k = {}
    try:
        failure_limit = int(k.get("failure_limit", kb.DEFAULT_FAILURE_LIMIT))
    except (TypeError, ValueError):
        failure_limit = kb.DEFAULT_FAILURE_LIMIT
    if failure_limit < 1:
        failure_limit = kb.DEFAULT_FAILURE_LIMIT
    try:
        stale_timeout = int(k.get("dispatch_stale_timeout_seconds", 0) or 0)
    except (TypeError, ValueError):
        stale_timeout = 0
    return {
        "max_spawn": _pos(k.get("max_spawn")),
        "max_in_progress": _pos(k.get("max_in_progress")),
        "failure_limit": failure_limit,
        "stale_timeout_seconds": stale_timeout,
        "default_assignee": (str(k.get("default_assignee") or "") or "").strip() or None,
        "max_in_progress_per_profile": _pos(k.get("max_in_progress_per_profile")),
    }


# Re-entrancy guard for kick_dispatch: a dispatch tick claims/completes tasks,
# which fires _notify_kanban_status_change, which would kick ANOTHER tick
# (per-board tick locks only serialize same-board recursion).
_kick_state = threading.local()

_DISPATCH_KICK_ENV = "HERMES_KANBAN_DISPATCH_KICKS"


def _resolve_auto_decompose_settings(
    load_config: Callable[[], Any],
) -> "tuple[bool, int]":
    """Resolve ``(enabled, per_pass)`` for the auto-decomposer from config.

    ``kanban.auto_decompose`` (default True) gates the decomposer;
    ``kanban.auto_decompose_per_tick`` (default 3) caps how many triage
    tasks one pass may decompose so a bulk load can't burst-spend the aux
    LLM (the Aug-2026 runaway-fanout guard, #49638). Read fresh at every
    wake so flipping ``kanban.auto_decompose: false`` stops it immediately.
    """
    try:
        cfg = load_config()
    except Exception:
        return (True, 3)
    kanban_cfg = cfg.get("kanban", {}) if isinstance(cfg, dict) else {}
    enabled = bool(kanban_cfg.get("auto_decompose", True))
    try:
        per_tick = int(kanban_cfg.get("auto_decompose_per_tick", 3))
    except (TypeError, ValueError):
        per_tick = 3
    if per_tick < 1:
        per_tick = 3
    return (enabled, per_tick)


def kick_dispatch(board: Optional[str] = None, *, reconcile_only: bool = False) -> None:
    """Run one dispatch tick NOW — the event-driven dispatcher (no polling).

    Called at state-change time (the notification hook below, mutating CLI
    actions and tool commands) and once at gateway startup (the reality
    check that syncs whatever changed while nothing was listening).
    ``dispatch_once`` takes the per-board tick lock (issue #35240), so kicks
    from any process serialize safely — a concurrent holder means this kick
    is a no-op and the holder is already doing the work.

    Set ``HERMES_KANBAN_DISPATCH_KICKS=0`` to disable (the test suite does;
    dispatch tests exercise ``dispatch_once`` with stub spawn functions).

    ``reconcile_only`` (t_6750fa2f, Evan's rule): reclaim dead runs and
    promote dependents but NEVER claim+spawn — a gateway restart must not
    launch agents. Event-time kicks keep the default spawn behaviour.
    """
    if os.environ.get(_DISPATCH_KICK_ENV, "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    if getattr(_kick_state, "active", False):
        return
    _kick_state.active = True
    try:
        settings = dispatch_settings_from_config()
        conn = kb.connect(board=board)
        try:
            kb.dispatch_once(conn, board=board, reconcile_only=reconcile_only, **settings)
        finally:
            conn.close()
    except Exception as exc:
        detail = str(exc).lower()
        corrupt = getattr(kb, "KanbanDbCorruptError", None)
        if (corrupt is not None and isinstance(exc, corrupt)) or (
            isinstance(exc, sqlite3.Error)
            and ("not a database" in detail or "malformed" in detail)
        ):
            logger.error(
                "kanban dispatch kick: board %s is not a valid SQLite database; "
                "dispatch is paused for it until the file is fixed — move or "
                "restore the file, then run `hermes kanban init` if you need a "
                "fresh board",
                board or "default",
            )
        else:
            logger.exception("kanban dispatch kick failed (board=%s)", board)
    finally:
        _kick_state.active = False


def spawn_triage_decompose(task_id: str, board: Optional[str] = None) -> None:
    """Wake the auto-decomposer for one just-created triage task (event-driven).

    ``decompose_task`` promotes the task out of triage, so the per-task
    trigger is idempotent — a duplicate spawn is a no-op. Runs detached so
    the aux-LLM decomposition never blocks the creating command. Gated by
    ``HERMES_KANBAN_DISPATCH_KICKS`` with the dispatch kick AND by the live
    ``kanban.auto_decompose`` flag — flipping it off stops fan-out at once
    (#49638), it never requires a restart.
    """
    if os.environ.get(_DISPATCH_KICK_ENV, "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    try:
        from hermes_cli.config import load_config

        enabled, _per_pass = _resolve_auto_decompose_settings(load_config)
    except (OSError, ValueError, TypeError):
        enabled = True
    if not enabled:
        return
    try:
        from hermes_cli._subprocess_compat import spawn_detached

        argv = ["hermes", "kanban"]
        if board:
            argv += ["--board", str(board)]
        argv += ["decompose", str(task_id)]
        proc = spawn_detached(argv)
        if proc is None:
            logger.warning(
                "kanban auto-decompose: failed to spawn decomposer for %s", task_id
            )
    except (OSError, ValueError):
        logger.exception(
            "kanban auto-decompose: spawn failed for task=%s", task_id
        )


def _notify_kanban_status_change(
    task_id: str,
    new_status: str,
    *,
    summary: Optional[str] = None,
    title: Optional[str] = None,
    assignee: Optional[str] = None,
    artifacts: Optional[list[str]] = None,
    event_id: Optional[int] = None,
) -> None:
    """Best-effort human delivery and LLM wake for a Kanban state change.

    This function is THE state-change choke point (CLI, tools, dispatcher and
    plan bindings all land here), so it also kicks the event-driven
    dispatcher — AFTER delivery, never before (t_d979ec8d). Kicking first
    ran a whole dispatch tick before this transition's own notification went
    out; the tick's claims/reclaims fire their own (newer) notifications
    mid-tick, so subscribers saw newer states before older ones (running
    before ready) and every notification carried the tick's latency.
    Deliver first, kick after: the subscriber stream follows event order.

    ``event_id`` is the ``task_events.id`` of the transition being notified
    — the monotonic per-task sequence stamped on the delivery so the gateway
    can drop stale/out-of-order notifications.
    """
    try:
        _deliver_kanban_notification(
            task_id,
            new_status,
            summary=summary,
            title=title,
            assignee=assignee,
            artifacts=artifacts,
            event_id=event_id,
        )
    finally:
        kick_dispatch()


def _deliver_kanban_notification(
    task_id: str,
    new_status: str,
    *,
    summary: Optional[str] = None,
    title: Optional[str] = None,
    assignee: Optional[str] = None,
    artifacts: Optional[list[str]] = None,
    event_id: Optional[int] = None,
) -> None:
    """Delivery half of the state-change hook (the wrapper owns the dispatch
    kick so this runs strictly before any nested notification).

    Both delivery paths resolve the task's origin profile once, then queue on
    that profile's live gateway bridge. ``artifacts`` (completed-task
    deliverables) ride the same wake event: the paths go into the wake
    payload for the agent, and each existing file is delivered to the origin
    chat as a native ``MEDIA:`` upload via ``hermes send -u`` — one fire-and-
    forget subprocess per file (the bridge delivery path is text-only).
    Missing paths are skipped silently — they may have been referenced by
    name only. Delivery failures are logged and fall back to a
    creator-session notice.
    """
    try:
        conn = kb.connect()
        try:
            origin = kb.get_origin_routing(conn, task_id)
            task = kb.get_task(conn, task_id)
            # Delivery ordering seq: the transition's own event id when the
            # caller has it; otherwise the task's newest event row (the exact
            # id unless another event slipped in first). A failed fallback
            # must never cost the user the notification — it goes out
            # unstamped (no gateway ordering guard) instead.
            seq = int(event_id) if event_id is not None else None
            if seq is None:
                try:
                    seq = kb.latest_task_event_id(conn, task_id)
                except (OSError, sqlite3.Error, AttributeError, TypeError, ValueError):
                    logger.warning(
                        "kanban notify task=%s status=%s seq fallback failed",
                        task_id,
                        new_status,
                        exc_info=True,
                    )
        finally:
            conn.close()
    except Exception:
        # connect() + origin + task read all land here. Attributing every
        # failure to origin routing sent the t_7fed417c diagnosis to the
        # wrong door (the real failure was a migration lock under the park's
        # uncommitted write) — name the block, not one suspect.
        logger.exception(
            "kanban notify task=%s status=%s could not load task/origin state",
            task_id,
            new_status,
        )
        return

    icon = _NOTIFY_EMOJI.get(new_status, "❓")
    task_label = title or task_id
    summary_line = summary.splitlines()[0][:300] if summary else ""

    human_parts = [f"{icon} {task_label} → {new_status}"]
    if summary_line:
        human_parts.append(f" — {summary_line}")
    if new_status == "blocked":
        human_parts.append(" — Investigate this blocked task")
    elif new_status == "attention":
        # Parked plan task. The detailed prompt (goal / plan / resume steps)
        # goes to the plan's dispatcher agent from the park site; this line is
        # the human-visible notification that steers any reader to plan.
        human_parts.append(
            " — Plan-bound task: investigate with plan, not kanban tools"
        )
    human_msg = "".join(human_parts)

    # Artifact wake (completed-task deliverables): keep only paths that
    # exist — missing ones may have been referenced by name only.
    artifact_files = [
        str(p).strip()
        for p in (artifacts or [])
        if str(p).strip() and os.path.isfile(str(p).strip())
    ]

    json_payload = json.dumps({
        "source": "kanban",
        "type": new_status,
        "task_id": task_id,
        "title": title or task_id,
        "summary": summary_line or None,
        "assignee": assignee or "unassigned",
        "artifacts": artifact_files or None,
        "seq": seq,
    })

    # Wake the task's live worker session (cli:<session_id>) when bound — the
    # notification reaches the session where the work happens. When this
    # succeeds it replaces the chat-DM bridge wake below ("instead of the
    # hardcoded telegram DM"); with no bound worker session the configured
    # notification routing below is unchanged.
    worker_woken = False
    try:
        worker_woken = _wake_task_worker_session(task, json_payload, new_status)
    except Exception:
        logger.exception(
            "kanban notify task=%s status=%s worker session wake failed",
            task_id, new_status,
        )

    if not (origin and origin.get("platform") and origin.get("chat_id")):
        # Chatless / CLI-created task — no origin thread to honor. Wake the
        # ASSIGNEE agent directly (``-t``) when the assignee is a real
        # profile, instead of falling through to home-channel / session
        # delivery (Evan 2026-11-30, routed via Gopher). The worker-session
        # wake above runs first; this is the agent-level wake for tasks with
        # no live bound worker session.
        if not worker_woken:
            assignee = str(getattr(task, "assignee", "") or "").strip()
            if assignee and _assignee_is_agent_profile(assignee):
                if _wake_assignee_agent(assignee, task_id, human_msg):
                    return
        try:
            _enqueue_kanban_session_notice(task, human_msg)
        except Exception:
            logger.exception(
                "kanban notify task=%s status=%s session fallback failed",
                task_id,
                new_status,
            )
        return

    platform = origin["platform"].lower()
    chat_id = origin["chat_id"]
    thread_id = origin.get("thread_id", "")
    chat_type = origin.get("chat_type", "group")

    # Session origins are not deliverable directly — "session" is not a
    # Platform. Resolve the originating session's live chat from the origin
    # profile's state.db (sessions.session_key carries platform/chat_type/chat)
    # and deliver via that real platform. Unresolvable → session-notice fallback.
    if platform == "session":
        resolved = _resolve_session_chat(origin.get("profile"), chat_id)
        if resolved is None:
            logger.warning(
                "kanban notify task=%s status=%s session origin %s could not be "
                "resolved to a live chat — falling back to session notice",
                task_id, new_status, chat_id,
            )
            try:
                _enqueue_kanban_session_notice(task, human_msg)
            except Exception:
                logger.exception(
                    "kanban notify task=%s status=%s session fallback failed",
                    task_id, new_status,
                )
            return
        platform, chat_id, chat_type, thread_id = resolved

    target = f"{platform}:{chat_id}"
    if thread_id:
        target = f"{target}:{thread_id}"

    notify_env = os.environ.copy()
    notify_env["HERMES_NOTIFY_CHAT_TYPE"] = chat_type
    _load_user_profile_env(notify_env, origin.get("profile"))
    profile = notify_env.get("HERMES_PROFILE", "inherited")

    # A failed human delivery must not vanish: the subscriber still has to
    # learn the task reached this state. The wake path below already falls
    # back to the creator's session notice; the human notice needs the same
    # guarantee (2026-11-17 cell 5 — notify-complete delivery contract).
    session_notice_sent = False

    try:
        human_adapter, human_result = _send_kanban_human_notification(
            platform=platform,
            chat_id=chat_id,
            thread_id=thread_id,
            message=human_msg,
            notify_env=notify_env,
            ordering=(
                {"task_id": task_id, "seq": seq, "status": new_status}
                if seq is not None
                else None
            ),
        )
        human_ok = bool(human_result.get("success"))
        log = logger.info if human_ok else logger.warning
        log(
            "kanban notify task=%s status=%s target=%s profile=%s "
            "adapter=%s result=%s",
            task_id,
            new_status,
            target,
            profile,
            human_adapter,
            "queued" if human_ok else human_result.get("error", "error"),
        )
        if not human_ok:
            # The chat notice never reached the subscriber. Queue the
            # creator-session notice so the completion is not silently lost.
            try:
                _enqueue_kanban_session_notice(task, human_msg)
                session_notice_sent = True
            except Exception:
                logger.exception(
                    "kanban notify task=%s status=%s target=%s human-notice "
                    "fallback session notice failed",
                    task_id,
                    new_status,
                    target,
                )
    except (RuntimeError, ValueError):
        logger.exception(
            "kanban notify task=%s status=%s target=%s profile=%s "
            "adapter=internal-delivery result=error",
            task_id,
            new_status,
            target,
            profile,
        )
        try:
            _enqueue_kanban_session_notice(task, human_msg)
            session_notice_sent = True
        except Exception:
            logger.exception(
                "kanban notify task=%s status=%s target=%s human-notice "
                "fallback session notice failed",
                task_id,
                new_status,
                target,
            )

    # Artifact wake delivery: each existing deliverable rides the same event
    # into the origin chat as a native MEDIA: upload. `hermes send -u` is the
    # media-aware delivery primitive (the bridge delivery above is text-only)
    # — one fire-and-forget subprocess per file. The upload in the chat IS
    # the artifact notification.
    if artifact_files:
        from hermes_cli._subprocess_compat import spawn_detached

        for _path in artifact_files:
            try:
                proc = spawn_detached(
                    ["hermes", "send", "-u", target, f"MEDIA:{_path}"],
                    env=notify_env,
                )
                if proc is None:
                    logger.warning(
                        "kanban notify task=%s artifact %s failed to spawn send",
                        task_id, _path,
                    )
            except (OSError, ValueError):
                logger.exception(
                    "kanban notify task=%s artifact %s delivery failed",
                    task_id, _path,
                )

    try:
        if worker_woken and _worker_wake_covers_creator(origin, task, worker_woken):
            # The worker wake delivered into the very session the creator
            # wake would target — the bridge inject would double-fire the
            # same event into the same session. Dedupe by real target
            # identity only; a distinct creator (≠ worker) always gets its
            # wake below (bug 2026-12-02).
            return
        if _wake_targets_acting_session(origin, platform, chat_id, thread_id, task):
            # The wake would inject a synthetic user message into the very
            # session that authored this action (its own claim/comment/
            # completion) — a self-echo that starts a wasted agent turn and
            # risks a self-reply loop (t_0bae723b). The human notice above
            # already went out; drop only the wake.
            logger.info(
                "kanban notify task=%s status=%s target=%s suppressed "
                "self-wake (actor session authored this event)",
                task_id, new_status, target,
            )
            return
        adapter, wake_result = _send_kanban_wake(
            target=target,
            platform=platform,
            chat_id=chat_id,
            thread_id=thread_id,
            chat_type=chat_type,
            payload=json_payload,
            notify_env=notify_env,
        )
        wake_ok = bool(wake_result.get("success"))
        log = logger.info if wake_ok else logger.warning
        log(
            "kanban notify task=%s status=%s target=%s profile=%s "
            "adapter=%s result=%s",
            task_id,
            new_status,
            target,
            profile,
            adapter,
            "success" if wake_ok else wake_result.get("error", "error"),
        )
        if not wake_ok:
            if session_notice_sent:
                logger.info(
                    "kanban notify task=%s status=%s target=%s wake failed but "
                    "the creator-session notice was already queued",
                    task_id,
                    new_status,
                    target,
                )
            else:
                _enqueue_kanban_session_notice(task, human_msg)
    except Exception:
        logger.exception(
            "kanban notify task=%s status=%s target=%s profile=%s "
            "adapter=internal-wake result=error",
            task_id,
            new_status,
            target,
            profile,
        )
        if not session_notice_sent:
            try:
                _enqueue_kanban_session_notice(task, human_msg)
            except Exception:
                logger.exception(
                    "kanban notify task=%s status=%s target=%s profile=%s "
                    "adapter=session_notice result=error",
                    task_id,
                    new_status,
                    target,
                    profile,
                )

def _notify_via_gateway(message: str) -> None:
    """Send *message* to every enabled gateway platform's home channel.

    Falls back to direct Telegram send via ``TELEGRAM_BOT_TOKEN`` +
    ``TELEGRAM_HOME_CHANNEL`` env vars when the gateway config does not
    have Telegram enabled (e.g. the bot token lives on another profile).
    """
    try:
        from gateway.config import load_gateway_config
        cfg = load_gateway_config()
    except Exception:
        cfg = None

    sent_any = False
    if cfg is not None:
        for platform, pconfig in cfg.platforms.items():
            if not pconfig or not pconfig.enabled:
                continue
            home = cfg.get_home_channel(platform)
            if not home:
                continue
            try:
                _notify_one_platform(platform, pconfig, home.chat_id, message)
                sent_any = True
            except Exception:
                pass

    if not sent_any:
        # Fallback — direct Telegram send without the gateway.
        _notify_via_env_telegram(message)

def _notify_via_env_telegram(message: str) -> None:
    """Send via ``TELEGRAM_BOT_TOKEN`` + ``TELEGRAM_HOME_CHANNEL`` env vars."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_HOME_CHANNEL", "").strip()
    if not token or not chat_id:
        return
    # Build a minimal synthetic PlatformConfig so _send_to_platform works.
    from gateway.config import PlatformConfig
    pconfig = PlatformConfig(enabled=True, token=token)
    from gateway.config import Platform
    try:
        _notify_one_platform(Platform.TELEGRAM, pconfig, chat_id, message)
    except Exception:
        pass
def _cmd_boards_list(args: argparse.Namespace) -> int:
    include_archived = bool(getattr(args, "all", False))
    boards = kb.list_boards(include_archived=include_archived)
    # Enrich each entry with task counts. There is no "current board"
    # marker anymore — the ambient pointer was ripped out (2026-11-16);
    # boards are named explicitly per command via --board.
    for b in boards:
        b["counts"] = _board_task_counts(b["slug"])
        b["total"] = sum(b["counts"].values())
    if getattr(args, "json", False):
        print(json.dumps(boards, indent=2, ensure_ascii=False))
        return 0
    # Human table: slug, display name, counts.
    if not boards:
        print("(no boards — create one with `hermes kanban boards create <slug>`)")
        return 0
    print(f"  {'SLUG':24s}  {'NAME':28s}  COUNTS")
    for b in boards:
        counts = b["counts"] or {}
        counts_str = (
            ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            or "(empty)"
        )
        name = b.get("name") or ""
        if b.get("archived"):
            name += " [archived]"
        print(f"  {b['slug']:24s}  {name:28s}  {counts_str}")
    print()
    print("Pass --board <slug> to any kanban command to operate on a board.")
    return 0


def _cmd_boards_create(args: argparse.Namespace) -> int:
    try:
        normed = kb._normalize_board_slug(args.slug)
    except ValueError as exc:
        print(f"kanban boards create: {exc}", file=sys.stderr)
        return 2
    if not normed:
        print("kanban boards create: slug is required", file=sys.stderr)
        return 2
    already = kb.board_exists(normed) and normed != kb.DEFAULT_BOARD
    meta = kb.create_board(
        normed,
        name=args.name,
        description=args.description,
        icon=args.icon,
        color=args.color,
        default_workdir=args.default_workdir,
    )
    verb = "already exists" if already else "created"
    print(f"Board {meta['slug']!r} {verb}.")
    print(f"  Display name: {meta.get('name', '')}")
    print(f"  DB path:      {meta['db_path']}")
    if getattr(args, "switch", False):
        print(
            "  Note: --switch is a no-op — there is no ambient 'current "
            "board' anymore. Pass --board <slug> to commands instead.",
            file=sys.stderr,
        )
    print(f"  Use --board {meta['slug']} on kanban commands to operate on it.")
    return 0


def _cmd_boards_rm(args: argparse.Namespace) -> int:
    # When the user runs `hermes kanban boards delete <slug>` (alias), the
    # boards_action is 'delete' but args.delete is never set to True because
    # the --delete flag belongs to the 'rm' subparser only.  Detect the alias
    # and treat it identically to `boards rm --delete` (fixes #23139).
    force_delete = getattr(args, "delete", False) or getattr(args, "boards_action", "") == "delete"
    try:
        res = kb.remove_board(args.slug, archive=not force_delete)
    except ValueError as exc:
        print(f"kanban boards rm: {exc}", file=sys.stderr)
        return 1
    if res["action"] == "archived":
        print(f"Board {res['slug']!r} archived → {res['new_path']}")
        print("Recover by moving the directory back to "
              "<root>/kanban/boards/<slug>/.")
    else:
        print(f"Board {res['slug']!r} deleted.")
    return 0


def _cmd_boards_switch(args: argparse.Namespace) -> int:
    # The ambient "current board" was ripped out (2026-11-16, Evan's
    # order): `boards switch` silently rerouted wakes, workspaces, and
    # task creation to whatever board was last "switched" to. Keep the
    # verb as an explicit deprecation so scripts fail loudly, not subtly.
    print(
        "kanban boards switch: removed — there is no 'current board' "
        "anymore. Pass --board <slug> to each kanban command instead.",
        file=sys.stderr,
    )
    return 2


def _cmd_boards_show(args: argparse.Namespace) -> int:
    slug = getattr(args, "slug", None) or kb.DEFAULT_BOARD
    try:
        normed = kb._normalize_board_slug(slug)
    except ValueError as exc:
        print(f"kanban boards show: {exc}", file=sys.stderr)
        return 2
    if not normed or not kb.board_exists(normed):
        print(f"kanban boards show: board {slug!r} does not exist", file=sys.stderr)
        return 1
    meta = kb.read_board_metadata(normed)
    counts = _board_task_counts(normed)
    total = sum(counts.values())
    print(f"Board: {normed}")
    print(f"  Display name: {meta.get('name', '')}")
    if meta.get("description"):
        print(f"  Description:  {meta['description']}")
    print(f"  DB path:      {meta['db_path']}")
    print(f"  Tasks:        {total} total"
          + (f" ({', '.join(f'{k}={v}' for k, v in sorted(counts.items()))})"
             if counts else ""))
    return 0


def _cmd_boards_rename(args: argparse.Namespace) -> int:
    try:
        normed = kb._normalize_board_slug(args.slug)
    except ValueError as exc:
        print(f"kanban boards rename: {exc}", file=sys.stderr)
        return 2
    if not normed or not kb.board_exists(normed):
        print(f"kanban boards rename: board {args.slug!r} does not exist",
              file=sys.stderr)
        return 1
    meta = kb.write_board_metadata(normed, name=args.name)
    print(f"Board {normed!r} renamed to {meta['name']!r}.")
    return 0


def _cmd_boards_set_default_workdir(args: argparse.Namespace) -> int:
    try:
        normed = kb._normalize_board_slug(args.slug)
    except ValueError as exc:
        print(f"kanban boards set-default-workdir: {exc}", file=sys.stderr)
        return 2
    if not normed or not kb.board_exists(normed):
        print(f"kanban boards set-default-workdir: board {args.slug!r} does not exist",
              file=sys.stderr)
        return 1
    meta = kb.write_board_metadata(normed, default_workdir=args.path)
    new_val = meta.get("default_workdir")
    if new_val:
        print(f"Board {normed!r} default workdir set to {new_val!r}.")
    else:
        print(f"Board {normed!r} default workdir cleared.")
    return 0


# ---------------------------------------------------------------------------


def _parse_duration(val) -> Optional[int]:
    """Parse ``30s`` / ``5m`` / ``2h`` / ``1d`` or a raw integer → seconds.

    Returns None for empty input. Raises ValueError on malformed input so
    the CLI can surface a usage error cleanly.
    """
    if val is None or val == "":
        return None
    s = str(val).strip().lower()
    # Bare integer → seconds.
    try:
        return int(s)
    except ValueError:
        pass
    # Suffixed form.
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if s and s[-1] in units:
        try:
            n = float(s[:-1])
        except ValueError as exc:
            raise ValueError(f"malformed duration {val!r}") from exc
        return int(n * units[s[-1]])
    raise ValueError(f"malformed duration {val!r} (expected 30s, 5m, 2h, 1d, or a number)")


def _cmd_init(args: argparse.Namespace) -> int:
    path = kb.init_db()
    print(f"Kanban DB initialized at {path}")

    print()
    # Enumerate profiles on disk so the user knows what assignees are
    # already addressable. Multica does this auto-detection on its
    # daemon start; we do it here at init time instead because our
    # dispatcher doesn't need to enumerate — we just pass the name
    # through to `hermes -p <name>`.
    try:
        profiles = kb.list_profiles_on_disk()
    except Exception:
        profiles = []
    if profiles:
        print(f"Discovered {len(profiles)} profile(s) on disk; any of these can "
              f"be an --assignee:")
        for name in profiles:
            print(f"  {name}")
    else:
        print("No profiles found under ~/.hermes/profiles/.")
        print("Create one with `hermes -p <name> setup` before assigning tasks.")
    print()
    print("Next step: start the gateway so ready tasks actually get picked up.")
    print("  hermes gateway start")
    print()
    print(
        "The gateway hosts an embedded dispatcher that ticks every 60 seconds\n"
        "by default (config: kanban.dispatch_interval_seconds). Without a\n"
        "running gateway, tasks stay in 'ready' forever."
    )
    return 0


def _cmd_heartbeat(args: argparse.Namespace) -> int:
    with kb.connect_closing() as conn:
        ok = kb.heartbeat_worker(
            conn,
            args.task_id,
            note=getattr(args, "note", None),
            expected_run_id=_worker_run_id_for(args.task_id),
        )
    if not ok:
        print(f"cannot heartbeat {args.task_id} (not running?)", file=sys.stderr)
        return 1
    print(f"Heartbeat recorded for {args.task_id}")
    return 0


def _cmd_assignees(args: argparse.Namespace) -> int:
    with kb.connect_closing() as conn:
        data = kb.known_assignees(conn)
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    if not data:
        print("(no assignees — create a profile with `hermes -p <name> setup`)")
        return 0
    # Header
    print(f"{'NAME':20s}  {'ON DISK':8s}  COUNTS")
    for entry in data:
        on_disk = "yes" if entry["on_disk"] else "no"
        counts = entry["counts"] or {}
        count_str = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "(idle)"
        print(f"{entry['name']:20s}  {on_disk:8s}  {count_str}")
    return 0


def _store_cli_origin_routing(conn, task_id: str, channel_flag: str) -> None:
    """Parse --channel flag and store origin routing via kanban_db.

    Format: platform:chat_id[:thread_id]
    """
    parts = channel_flag.split(":", 1)
    platform = parts[0].strip().lower()
    chat_id = ""
    thread_id = ""
    chat_type = ""
    if len(parts) > 1:
        remaining = parts[1].strip()
        # Try to extract thread_id from the remaining part.
        # Platform-specific parsing: try numeric:thread format
        colon_idx = remaining.rfind(":")
        if colon_idx > 0:
            maybe_chat = remaining[:colon_idx].strip()
            maybe_thread = remaining[colon_idx + 1:].strip()
            # Heuristic: if the last segment looks like a thread_id
            # (numeric, starts with -, or contains topic), use it.
            # Otherwise treat the whole thing as chat_id.
            if maybe_thread and (maybe_thread.lstrip("-").isdigit() or maybe_thread.startswith("topic ")):
                chat_id = maybe_chat
                thread_id = maybe_thread
            else:
                chat_id = remaining
        else:
            chat_id = remaining
    if not platform or not chat_id:
        print(
            f"kanban: --channel requires format 'platform:chat_id[:thread_id]'. "
            f"Got: '{channel_flag}'",
            file=sys.stderr,
        )
        return
    try:
        kb.store_origin_routing(
            conn, task_id,
            platform=platform, chat_id=chat_id,
            thread_id=thread_id or "",
            chat_type=chat_type or "",
            profile=(os.environ.get("USERNAME") or "").strip(),
            allow_non_session=True,
        )
    except sqlite3.Error as exc:
        print(f"kanban: failed to store origin routing: {exc}", file=sys.stderr)


def _store_cli_implicit_origin(
    conn, task_id: str, *, overwrite: bool = False
) -> None:
    """Store an implicit CLI origin from the session env.

    Preference order (Evan 2026-12-01, t_be42546e / t_13a75d38):
    1. AUTHORITATIVE session-row resolution — the origin session id (from
       HERMES_SESSION_ID) is looked up in the profile's sessions table, which
       carries the real chat coordinates (chat_id/thread_id/chat_type). This
       is the source of truth even when the env mirror lacks them (bg-review
       executor lanes carry the parent session id but none of the chat env
       vars). Environment variables are deliberately untrusted after session
       engagement (stale-env leak guard).
    2. HERMES_SESSION_PLATFORM + HERMES_SESSION_CHAT_ID (CHAT COORDINATES —
       fallback for hosts with no session row, e.g. headless CLI/cron).
    3. HERMES_SESSION_ID (durable session handle — last resort).
    Neither present → nothing to store; exit quietly.

    ``overwrite`` is reserved for assignment/reassignment paths. Create-time
    callers keep the idempotent first-writer-wins default.
    """
    session_id = os.environ.get("HERMES_SESSION_ID", "").strip()
    if session_id:
        try:
            resolved = _resolve_session_chat(
                (os.environ.get("USERNAME") or "").strip() or None,
                session_id,
            )
        except Exception:
            resolved = None
        if resolved:
            kb.store_origin_routing(
                conn,
                task_id,
                platform=resolved[0],
                chat_id=resolved[1],
                thread_id=resolved[3],
                chat_type=resolved[2],
                profile=(os.environ.get("USERNAME") or "").strip(),
                allow_non_session=True,
                overwrite=overwrite,
            )
            return
    platform = os.environ.get("HERMES_SESSION_PLATFORM", "").strip()
    chat_id = os.environ.get("HERMES_SESSION_CHAT_ID", "").strip()
    if platform and chat_id:
        try:
            kb.store_origin_routing(
                conn,
                task_id,
                platform=platform,
                chat_id=chat_id,
                thread_id=os.environ.get("HERMES_SESSION_THREAD_ID", "").strip(),
                chat_type=os.environ.get("HERMES_SESSION_CHAT_TYPE", "").strip(),
                profile=(os.environ.get("USERNAME") or "").strip(),
                allow_non_session=True,
                overwrite=overwrite,
            )
        except Exception as exc:
            print(f"kanban: failed to store origin routing from env: {exc}", file=sys.stderr)
        return
    if session_id:
        try:
            kb.store_origin_routing(
                conn,
                task_id,
                platform="session",
                chat_id=session_id,
                profile=(os.environ.get("USERNAME") or "").strip(),
                overwrite=overwrite,
            )
        except ValueError as exc:
            print(f"kanban: refusing invalid implicit session origin: {exc}", file=sys.stderr)
        return


def _cmd_create(args: argparse.Namespace) -> int:
    try:
        ws_kind, ws_path = _parse_workspace_flag(args.workspace)
        branch_name = _parse_branch_flag(getattr(args, "branch", None))
    except argparse.ArgumentTypeError as exc:
        print(f"kanban: {exc}", file=sys.stderr)
        return 2
    if branch_name and ws_kind != "worktree":
        print("kanban: --branch is only valid with --workspace worktree", file=sys.stderr)
        return 2
    try:
        max_runtime = _parse_duration(getattr(args, "max_runtime", None))
    except ValueError as exc:
        print(f"kanban: --max-runtime: {exc}", file=sys.stderr)
        return 2
    max_retries = getattr(args, "max_retries", None)
    if max_retries is not None and max_retries < 1:
        print(
            f"kanban: --max-retries must be >= 1 (got {max_retries}); "
            "use 1 to trip on the first failure.",
            file=sys.stderr,
        )
        return 2
    with kb.connect_closing() as conn:
        task_id = kb.create_task(
            conn,
            title=args.title,
            body=args.body,
            assignee=args.assignee,
            created_by=args.created_by or _profile_author(),
            workspace_kind=ws_kind,
            workspace_path=ws_path,
            branch_name=branch_name,
            project_id=getattr(args, "project", None),
            tenant=args.tenant,
            priority=args.priority,
            parents=tuple(args.parent or ()),
            triage=bool(getattr(args, "triage", False)),
            idempotency_key=getattr(args, "idempotency_key", None),
            max_runtime_seconds=max_runtime,
            skills=getattr(args, "skills", None) or None,
            max_retries=max_retries,
            model_override=getattr(args, "model_override", None),
            provider_override=getattr(args, "provider_override", None),
            goal_mode=bool(getattr(args, "goal_mode", False)),
            goal_max_turns=getattr(args, "goal_max_turns", None),
            initial_status=getattr(args, "initial_status", "running"),
        )
        task = kb.get_task(conn, task_id)
        # Store origin routing for CLI-created tasks.
        # Priority: --channel flag > env vars > nothing.
        channel_flag = getattr(args, "channel", None)
        if channel_flag:
            _store_cli_origin_routing(conn, task_id, channel_flag)
        else:
            _store_cli_implicit_origin(conn, task_id)
        if task is not None and task.status == "triage":
            spawn_triage_decompose(task_id)
    if getattr(args, "json", False):
        print(json.dumps(_task_to_dict(task), indent=2, ensure_ascii=False))
    else:
        print(f"Created {task_id}  ({task.status}, assignee={task.assignee or '-'})")

        # Warn when the task would sit in `ready` because no dispatcher is
        # present. Only warn on ready+assigned tasks — triage/todo are
        # expected to sit idle until promoted, and unassigned tasks
        # can't be dispatched. Skipped in --json mode so the stdout
        # stream stays strictly machine-parseable for callers (the JSON
        # response itself carries enough info for them to decide if
        # they want to check dispatcher presence separately).
        if task.status == "ready" and task.assignee:
            running, message = _check_dispatcher_presence()
            if not running and message:
                print(f"\n⚠  {message}", file=sys.stderr)
    _notify_kanban_status_change(
        task.id, task.status,
        title=task.title,
        assignee=task.assignee,
    )
    return 0


def _cmd_swarm(args: argparse.Namespace) -> int:
    try:
        workers = [ks.parse_worker_arg(raw) for raw in (args.worker or [])]
    except ValueError as exc:
        print(f"kanban swarm: {exc}", file=sys.stderr)
        return 2
    if not workers:
        print("kanban swarm: at least one --worker is required", file=sys.stderr)
        return 2
    with kb.connect_closing() as conn:
        created = ks.create_swarm(
            conn,
            goal=args.goal,
            workers=workers,
            verifier_assignee=args.verifier,
            synthesizer_assignee=args.synthesizer,
            tenant=args.tenant,
            created_by=args.created_by or _profile_author(),
            priority=args.priority,
            idempotency_key=getattr(args, "idempotency_key", None),
        )
    if getattr(args, "json", False):
        print(json.dumps(created.as_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"Swarm root: {created.root_id}")
        print("Workers: " + ", ".join(created.worker_ids))
        print(f"Verifier: {created.verifier_id}")
        print(f"Synthesizer: {created.synthesizer_id}")
    return 0


def _list_all_boards(include_archived: bool = False) -> list[dict]:
    """Return all boards, optionally including archived ones."""
    return kb.list_boards(include_archived=include_archived)


def _cmd_list_all(args: argparse.Namespace) -> int:
    """List tasks across all boards (--board=all)."""
    assignee = args.assignee
    if args.mine and not assignee:
        assignee = _profile_author()
    include_archived = getattr(args, "archived", False)
    boards = _list_all_boards(include_archived=include_archived)
    all_tasks: list[tuple[str, kb.Task]] = []
    for board_meta in boards:
        slug = board_meta.get("slug", kb.DEFAULT_BOARD)
        try:
            with kb.connect_closing(board=slug) as conn:
                kb.recompute_ready(conn)
                tasks = kb.list_tasks(
                    conn,
                    assignee=assignee,
                    status=args.status,
                    tenant=args.tenant,
                    session_id=args.session,
                    include_archived=include_archived,
                    order_by=getattr(args, "sort", None),
                    workflow_template_id=args.workflow_template_id,
                    current_step_key=args.current_step_key,
                )
                for t in tasks:
                    all_tasks.append((slug, t))
        except Exception:
            continue
    if getattr(args, "json", False):
        rows = []
        for slug, t in all_tasks:
            d = _task_to_dict(t)
            d["board"] = slug
            rows.append(d)
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    print(f"Board: all ({len(boards)} board{'s' if len(boards) != 1 else ''})\n")
    if not all_tasks:
        print("(no matching tasks)")
        return 0
    for slug, t in all_tasks:
        print(_fmt_task_line(t, board=slug))
    return 0


def _cmd_show_all(args: argparse.Namespace) -> int:
    """Show a task searching across all boards (--board=all)."""
    rsk = _run_state_kwargs(args)
    if rsk is None:
        print(
            "kanban show: pass both --state-type and --state-name, or omit both",
            file=sys.stderr,
        )
        return 2
    boards = _list_all_boards(include_archived=True)
    for board_meta in boards:
        slug = board_meta.get("slug", kb.DEFAULT_BOARD)
        try:
            with kb.connect_closing(board=slug) as conn:
                task = kb.get_task(conn, args.task_id)
                if not task:
                    continue
                # Found it — gather full context and print.
                comments = kb.list_comments(conn, args.task_id)
                events = kb.list_events(conn, args.task_id)
                parents = kb.parent_ids(conn, args.task_id)
                children = kb.child_ids(conn, args.task_id)
                runs = kb.list_runs(conn, args.task_id, **rsk)
                latest_summary = kb.latest_summary(conn, args.task_id)
        except Exception:
            continue
        if getattr(args, "json", False):
            payload = {
                "board": slug,
                "task": _task_to_dict(task),
                "latest_summary": latest_summary,
                "parents": parents,
                "children": children,
                "comments": [
                    {"author": c.author, "body": c.body, "created_at": c.created_at}
                    for c in comments
                ],
                "events": [
                    {
                        "kind": e.kind,
                        "payload": e.payload,
                        "created_at": e.created_at,
                        "run_id": e.run_id,
                    }
                    for e in events
                ],
                "runs": [
                    {
                        "id": r.id,
                        "profile": r.profile,
                        "step_key": r.step_key,
                        "status": r.status,
                        "outcome": r.outcome,
                        "summary": r.summary,
                        "error": r.error,
                        "metadata": r.metadata,
                        "worker_pid": r.worker_pid,
                        "started_at": r.started_at,
                        "ended_at": r.ended_at,
                    }
                    for r in runs
                ],
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0
        # Print board tag then delegate to the standard show output.
        print(f"Board: {slug}\n")
        # Reuse the standard show display logic inline (avoids duplicating
        # 80+ lines of formatting). We already have all the data.
        _print_show_details(task, comments, events, parents, children, runs, latest_summary)
        return 0
    print(f"no such task: {args.task_id}", file=sys.stderr)
    return 1


def _print_show_details(
    task: kb.Task,
    comments: list,
    events: list,
    parents: list,
    children: list,
    runs: list,
    latest_summary: Optional[str],
) -> None:
    """Print the standard show output (shared by _cmd_show and _cmd_show_all)."""
    print(f"Task {task.id}: {task.title}")
    print(f"  status:    {task.status}")
    print(f"  assignee:  {task.assignee or '-'}")
    if task.tenant:
        print(f"  tenant:    {task.tenant}")
    print(f"  workspace: {task.workspace_kind}" +
          (f" @ {task.workspace_path}" if task.workspace_path else ""))
    if task.branch_name:
        print(f"  branch:    {task.branch_name}")
    if task.skills:
        print(f"  skills:    {', '.join(task.skills)}")
    if task.model_override:
        _prov = f" (provider: {task.provider_override})" if task.provider_override else ""
        print(f"  model:     {task.model_override}{_prov}")
    if task.max_retries is not None:
        print(f"  max-retries: {task.max_retries} (task)")
    else:
        try:
            from hermes_cli.config import load_config
            cfg = load_config()
            cfg_val = (cfg.get("kanban", {}) or {}).get("failure_limit")
        except Exception:
            cfg_val = None
        if cfg_val is not None and int(cfg_val) != kb.DEFAULT_FAILURE_LIMIT:
            print(f"  max-retries: {int(cfg_val)} (config kanban.failure_limit)")
        else:
            print(f"  max-retries: {kb.DEFAULT_FAILURE_LIMIT} (default)")
    print(f"  created:   {_fmt_ts(task.created_at)} by {task.created_by or '-'}")
    from hermes_cli import kanban_diagnostics as kd
    diags = kd.compute_task_diagnostics(task, events, runs)
    if diags:
        sev_marker = {"warning": "⚠", "error": "!!", "critical": "!!!"}
        print(f"\n  Diagnostics ({len(diags)}):")
        for d in diags:
            print(f"    {sev_marker.get(d.severity, '?')} [{d.severity}] {d.title}")
            if d.data:
                bits = []
                for k, v in d.data.items():
                    if isinstance(v, list):
                        bits.append(f"{k}={','.join(str(x) for x in v)}")
                    else:
                        bits.append(f"{k}={v}")
                if bits:
                    print(f"       data: {' | '.join(bits)}")
            for a in d.actions:
                if a.suggested:
                    print(f"       → {a.label}")
    if task.started_at:
        print(f"  started:   {_fmt_ts(task.started_at)}")
    if task.completed_at:
        print(f"  completed: {_fmt_ts(task.completed_at)}")
    if parents:
        print(f"  parents:   {', '.join(parents)}")
    if children:
        print(f"  children:  {', '.join(children)}")
    if task.body:
        print()
        print("Body:")
        print(task.body)
    if task.result:
        print()
        print("Result:")
        print(task.result)
    elif latest_summary:
        print()
        print("Latest summary:")
        print(latest_summary)
    if comments:
        print()
        print(f"Comments ({len(comments)}):")
        for c in comments:
            print(f"  [{_fmt_ts(c.created_at)}] {c.author}: {c.body}")
    if events:
        print()
        print(f"Events ({len(events)}):")
        for e in events[-20:]:
            pl = f" {e.payload}" if e.payload else ""
            run_tag = f" [run {e.run_id}]" if e.run_id else ""
            print(f"  [{_fmt_ts(e.created_at)}]{run_tag} {e.kind}{pl}")
    if runs:
        print()
        print(f"Runs ({len(runs)}):")
        for r in runs:
            elapsed = (max(0, r.ended_at - r.started_at)
                       if r.ended_at else None)
            el = f"{elapsed}s" if elapsed is not None else "active"
            outcome = r.outcome or r.status or "active"
            print(f"  #{r.id:<3} {outcome:<12} @{r.profile or '-'}  {el}  "
                  f"{_fmt_ts(r.started_at)}")
            if r.summary:
                print(f"        → {r.summary.splitlines()[0][:160]}")
            if r.error:
                print(f"        ! {r.error.splitlines()[0][:160]}")


def _cmd_list(args: argparse.Namespace) -> int:
    assignee = args.assignee
    if args.mine and not assignee:
        assignee = _profile_author()
    with kb.connect_closing() as conn:
        # Cheap "mini-dispatch": recompute ready so list output reflects
        # dependencies that may have cleared since the last dispatcher tick.
        kb.recompute_ready(conn)
        tasks = kb.list_tasks(
            conn,
            assignee=assignee,
            status=args.status,
            tenant=args.tenant,
            session_id=args.session,
            # --board pins the context (scoped_current_board), so resolve
            # through it; without --board the list shows the 'default'
            # board's tasks. Tasks live on one shared DB, so the board
            # column is what scopes the list.
            board=kb.resolve_board_slug(None) or kb.DEFAULT_BOARD,
            include_archived=args.archived,
            order_by=getattr(args, "sort", None),
            workflow_template_id=args.workflow_template_id,
            current_step_key=args.current_step_key,
        )
    if getattr(args, "json", False):
        print(json.dumps([_task_to_dict(t) for t in tasks], indent=2, ensure_ascii=False))
        return 0
    # Passive discoverability: when the user has multiple boards, surface
    # which board they're looking at in the list header. Single-board users
    # never see this — the feature stays invisible until you opt in.
    try:
        all_boards = kb.list_boards(include_archived=False)
    except Exception:
        all_boards = []
    if len(all_boards) > 1:
        shown_board = kb.resolve_board_slug(None) or kb.DEFAULT_BOARD
        other_count = len(all_boards) - 1
        print(
            f"Board: {shown_board} "
            f"({other_count} other board{'s' if other_count != 1 else ''} — "
            f"`hermes kanban boards list`)\n"
        )
    if not tasks:
        print("(no matching tasks)")
        return 0
    for t in tasks:
        print(_fmt_task_line(t))
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    rsk = _run_state_kwargs(args)
    if rsk is None:
        print(
            "kanban show: pass both --state-type and --state-name, or omit both",
            file=sys.stderr,
        )
        return 2
    with kb.connect_closing() as conn:
        task = kb.get_task(conn, args.task_id)
        if not task:
            print(f"no such task: {args.task_id}", file=sys.stderr)
            return 1
        comments = kb.list_comments(conn, args.task_id)
        events = kb.list_events(conn, args.task_id)
        parents = kb.parent_ids(conn, args.task_id)
        children = kb.child_ids(conn, args.task_id)
        runs = kb.list_runs(conn, args.task_id, **rsk)
        # Workers hand off via ``task_runs.summary``; ``tasks.result`` is left NULL unless the caller explicitly passed
        # ``result=``. Surfacing the latest summary here keeps ``show`` from
        # looking like a no-op when the worker actually did real work.
        latest_summary = kb.latest_summary(conn, args.task_id)

    if getattr(args, "json", False):
        payload = {
            "task": _task_to_dict(task),
            "latest_summary": latest_summary,
            "parents": parents,
            "children": children,
            "comments": [
                {"author": c.author, "body": c.body, "created_at": c.created_at}
                for c in comments
            ],
            "events": [
                {
                    "kind": e.kind,
                    "payload": e.payload,
                    "created_at": e.created_at,
                    "run_id": e.run_id,
                }
                for e in events
            ],
            "runs": [
                {
                    "id": r.id,
                    "profile": r.profile,
                    "step_key": r.step_key,
                    "status": r.status,
                    "outcome": r.outcome,
                    "summary": r.summary,
                    "error": r.error,
                    "metadata": r.metadata,
                    "worker_pid": r.worker_pid,
                    "started_at": r.started_at,
                    "ended_at": r.ended_at,
                }
                for r in runs
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    _print_show_details(task, comments, events, parents, children, runs, latest_summary)
    return 0


def _cmd_assign(args: argparse.Namespace) -> int:
    profile = None if args.profile.lower() in {"none", "-", "null"} else args.profile
    with kb.connect_closing() as conn:
        ok = kb.assign_task(conn, args.task_id, profile)
        if ok:
            _store_cli_implicit_origin(conn, args.task_id, overwrite=True)
    if not ok:
        print(f"no such task: {args.task_id}", file=sys.stderr)
        return 1
    print(f"Assigned {args.task_id} to {profile or '(unassigned)'}")
    return 0


def _cmd_set_model(args: argparse.Namespace) -> int:
    model = args.model
    if model is not None and model.lower() in {"none", "-", "null", ""}:
        model = None
    provider = getattr(args, "provider", None)
    try:
        with kb.connect_closing() as conn:
            ok = kb.set_model_override(conn, args.task_id, model, provider=provider)
    except (ValueError, RuntimeError) as exc:
        print(f"kanban: {exc}", file=sys.stderr)
        return 2
    if not ok:
        print(f"no such task: {args.task_id}", file=sys.stderr)
        return 1
    if model:
        label = f"{provider}:{model}" if provider else model
        print(f"Set model override on {args.task_id}: {label} "
              "(applies on next dispatch)")
    else:
        print(f"Cleared model override on {args.task_id} "
              "(worker uses its profile default)")
    return 0


def _cmd_reclaim(args: argparse.Namespace) -> int:
    with kb.connect_closing() as conn:
        ok = kb.reclaim_task(
            conn, args.task_id,
            reason=getattr(args, "reason", None),
        )
    if not ok:
        print(
            f"cannot reclaim {args.task_id} (not running or unknown id)",
            file=sys.stderr,
        )
        return 1
    print(f"Reclaimed {args.task_id}")
    return 0


def _cmd_reassign(args: argparse.Namespace) -> int:
    profile = None if args.profile.lower() in {"none", "-", "null"} else args.profile
    with kb.connect_closing() as conn:
        ok = kb.reassign_task(
            conn, args.task_id, profile,
            reclaim_first=bool(getattr(args, "reclaim", False)),
            reason=getattr(args, "reason", None),
        )
        if ok:
            _store_cli_implicit_origin(conn, args.task_id, overwrite=True)
    if not ok:
        print(
            f"cannot reassign {args.task_id} "
            f"(unknown id, or still running — pass --reclaim to release first)",
            file=sys.stderr,
        )
        return 1
    print(
        f"Reassigned {args.task_id} to "
        f"{profile or '(unassigned)'}"
        + (" (claim reclaimed)" if getattr(args, "reclaim", False) else "")
    )
    return 0


def _cmd_diagnostics(args: argparse.Namespace) -> int:
    """List active diagnostics on the board. Wraps the same rule engine
    the dashboard uses, so CLI output matches what the UI shows.
    """
    from hermes_cli import kanban_diagnostics as kd
    from hermes_cli.config import load_config

    diag_config = kd.config_from_runtime_config(load_config())

    with kb.connect_closing() as conn:
        # Either one-task mode or fleet mode.
        if getattr(args, "task", None):
            task = kb.get_task(conn, args.task)
            if task is None:
                print(f"no such task: {args.task}", file=sys.stderr)
                return 1
            diags_by_task = {
                args.task: kd.compute_task_diagnostics(
                    task,
                    kb.list_events(conn, args.task),
                    kb.list_runs(conn, args.task),
                    config=diag_config,
                )
            }
        else:
            # Fleet mode: pull all non-archived tasks + their events/runs.
            rows = list(conn.execute(
                "SELECT * FROM tasks WHERE status != 'archived'"
            ).fetchall())
            ids = [r["id"] for r in rows]
            if not ids:
                diags_by_task = {}
            else:
                placeholders = ",".join(["?"] * len(ids))
                ev_by = {i: [] for i in ids}
                for row in conn.execute(
                    f"SELECT * FROM task_events WHERE task_id IN ({placeholders}) ORDER BY id",
                    tuple(ids),
                ):
                    ev_by.setdefault(row["task_id"], []).append(row)
                run_by = {i: [] for i in ids}
                for row in conn.execute(
                    f"SELECT * FROM task_runs WHERE task_id IN ({placeholders}) ORDER BY id",
                    tuple(ids),
                ):
                    run_by.setdefault(row["task_id"], []).append(row)
                diags_by_task = {}
                for r in rows:
                    tid = r["id"]
                    dl = kd.compute_task_diagnostics(
                        r,
                        ev_by.get(tid, []),
                        run_by.get(tid, []),
                        config=diag_config,
                    )
                    if dl:
                        diags_by_task[tid] = dl

        # Severity filter.
        sev = getattr(args, "severity", None)
        if sev:
            for tid in list(diags_by_task.keys()):
                kept = [d for d in diags_by_task[tid] if kd.SEVERITY_ORDER.index(d.severity) >= kd.SEVERITY_ORDER.index(sev)]
                if kept:
                    diags_by_task[tid] = kept
                else:
                    del diags_by_task[tid]

        # Map task_id → title/status/assignee for the table output.
        meta: dict[str, dict] = {}
        if diags_by_task:
            placeholders = ",".join(["?"] * len(diags_by_task))
            for r in conn.execute(
                f"SELECT id, title, status, assignee FROM tasks WHERE id IN ({placeholders})",
                tuple(diags_by_task.keys()),
            ):
                meta[r["id"]] = {
                    "title": r["title"], "status": r["status"],
                    "assignee": r["assignee"],
                }

    if getattr(args, "json", False):
        out_json = [
            {
                "task_id": tid,
                **meta.get(tid, {}),
                "diagnostics": [d.to_dict() for d in dl],
            }
            for tid, dl in diags_by_task.items()
        ]
        print(json.dumps(out_json, indent=2, ensure_ascii=False))
        return 0

    if not diags_by_task:
        print("No active diagnostics on this board.")
        return 0

    # Human-readable summary: grouped by task, severity-marked, with
    # suggested actions inline.
    sev_marker = {"warning": "⚠", "error": "!!", "critical": "!!!"}
    total = sum(len(dl) for dl in diags_by_task.values())
    print(
        f"{total} active diagnostic(s) across "
        f"{len(diags_by_task)} task(s):\n"
    )
    for tid, dl in diags_by_task.items():
        m = meta.get(tid, {})
        title = m.get("title") or "(untitled)"
        status = m.get("status") or "?"
        assignee = m.get("assignee") or "(unassigned)"
        print(f"  {tid}  {status:8s}  @{assignee:18s}  {title}")
        for d in dl:
            print(f"    {sev_marker.get(d.severity, '?')} [{d.severity}] {d.kind}: {d.title}")
            if d.data:
                # Compact key:value pairs on one line.
                bits = []
                for k, v in d.data.items():
                    if isinstance(v, list):
                        bits.append(f"{k}={','.join(str(x) for x in v)}")
                    else:
                        bits.append(f"{k}={v}")
                if bits:
                    print(f"       data: {' | '.join(bits)}")
            # Suggested actions first.
            for a in d.actions:
                if a.suggested:
                    print(f"       → {a.label}")
        print()
    return 0


def _cmd_link(args: argparse.Namespace) -> int:
    with kb.connect_closing() as conn:
        kb.link_tasks(conn, args.parent_id, args.child_id)
    print(f"Linked {args.parent_id} -> {args.child_id}")
    return 0


def _cmd_unlink(args: argparse.Namespace) -> int:
    with kb.connect_closing() as conn:
        ok = kb.unlink_tasks(conn, args.parent_id, args.child_id)
    if not ok:
        print(f"No such link: {args.parent_id} -> {args.child_id}", file=sys.stderr)
        return 1
    print(f"Unlinked {args.parent_id} -> {args.child_id}")
    return 0


def _cmd_claim(args: argparse.Namespace) -> int:
    with kb.connect_closing() as conn:
        task = kb.claim_task(conn, args.task_id, ttl_seconds=args.ttl)
        if task is None:
            # Report why
            existing = kb.get_task(conn, args.task_id)
            if existing is None:
                print(f"no such task: {args.task_id}", file=sys.stderr)
                return 1
            print(
                f"cannot claim {args.task_id}: status={existing.status} "
                f"lock={existing.claim_lock or '(none)'}",
                file=sys.stderr,
            )
            return 1
        workspace = kb.resolve_workspace(task)
        kb.set_workspace_path(conn, task.id, str(workspace))
    print(f"Claimed {task.id}")
    print(f"Workspace: {workspace}")
    return 0


def _cmd_comment(args: argparse.Namespace) -> int:
    body = " ".join(args.text).strip()
    if args.max_len is not None:
        if args.max_len < 1:
            print("kanban: --max-len must be positive", file=sys.stderr)
            return 2
        if len(body) > args.max_len:
            suffix = f"\n\n[trimmed to {args.max_len} chars by --max-len]"
            body = body[: max(0, args.max_len - len(suffix))].rstrip() + suffix
    author = args.author or _profile_author()
    with kb.connect_closing() as conn:
        kb.add_comment(conn, args.task_id, author, body)
    print(f"Comment added to {args.task_id}")
    return 0


def _cmd_attach(args: argparse.Namespace) -> int:
    """Attach a local file to a task.

    Reads the file off disk, writes it under the task's attachments dir,
    and records the metadata row via the shared ``store_attachment_bytes``
    path (same code the dashboard upload and the agent tool use), so the
    25 MB cap and name-sanitisation behave identically everywhere.
    """
    import mimetypes

    src = Path(args.path).expanduser()
    if not src.is_file():
        print(f"kanban: no such file: {src}", file=sys.stderr)
        return 1
    data = src.read_bytes()
    name = args.name or src.name
    content_type = args.content_type or mimetypes.guess_type(name)[0]
    uploaded_by = args.author or _profile_author()
    try:
        with kb.connect_closing() as conn:
            att_id = kb.store_attachment_bytes(
                conn,
                args.task_id,
                name,
                data,
                content_type=content_type,
                uploaded_by=uploaded_by,
            )
    except kb.AttachmentTooLarge as exc:
        print(f"kanban: {exc}", file=sys.stderr)
        return 1
    print(f"Attached {name} to {args.task_id} (attachment {att_id}, {len(data)} bytes)")
    return 0


def _cmd_attachments(args: argparse.Namespace) -> int:
    """List a task's attachments."""
    with kb.connect_closing() as conn:
        if kb.get_task(conn, args.task_id) is None:
            print(f"no such task: {args.task_id}", file=sys.stderr)
            return 1
        atts = kb.list_attachments(conn, args.task_id)
    if getattr(args, "json", False):
        print(json.dumps([
            {
                "id": a.id,
                "filename": a.filename,
                "content_type": a.content_type,
                "size": a.size,
                "uploaded_by": a.uploaded_by,
                "stored_path": a.stored_path,
                "created_at": a.created_at,
            }
            for a in atts
        ], indent=2))
        return 0
    if not atts:
        print(f"No attachments on {args.task_id}")
        return 0
    print(f"Attachments on {args.task_id}:")
    for a in atts:
        ct = a.content_type or "-"
        print(f"  [{a.id}] {a.filename}  ({a.size} bytes, {ct}, by {a.uploaded_by or '-'})")
        print(f"        {a.stored_path}")
    return 0


def _cmd_attach_rm(args: argparse.Namespace) -> int:
    """Delete an attachment by id (removes the row and the on-disk blob)."""
    with kb.connect_closing() as conn:
        removed = kb.delete_attachment(conn, args.attachment_id)
    if removed is None:
        print(f"no such attachment: {args.attachment_id}", file=sys.stderr)
        return 1
    print(f"Deleted attachment {args.attachment_id} ({removed.filename}) from {removed.task_id}")
    return 0


def _worker_run_id_for(task_id: str) -> Optional[int]:
    if os.environ.get("HERMES_KANBAN_TASK") != task_id:
        return None
    raw = os.environ.get("HERMES_KANBAN_RUN_ID")
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _cmd_complete(args: argparse.Namespace) -> int:
    """Mark one or more tasks done. Supports a single id or a list."""
    ids = list(args.task_ids or [])
    if not ids:
        print("at least one task_id is required", file=sys.stderr)
        return 1
    summary = getattr(args, "summary", None)
    raw_meta = getattr(args, "metadata", None)
    # Guard: structured handoff fields are per-run, so they'd be
    # copy-pasted identically across N runs — almost always a footgun.
    # Refuse instead of silently doing the wrong thing.
    if len(ids) > 1 and (summary or raw_meta):
        print(
            "kanban: --summary / --metadata are per-task and can't be used "
            "with multiple ids (would apply the same handoff to every task). "
            "Complete tasks one at a time, or drop the flags for the bulk close.",
            file=sys.stderr,
        )
        return 2
    metadata = None
    if raw_meta:
        try:
            metadata = json.loads(raw_meta)
            if not isinstance(metadata, dict):
                raise ValueError("must be a JSON object")
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"kanban: --metadata: {exc}", file=sys.stderr)
            return 2
    failed: list[str] = []
    with kb.connect_closing() as conn:
        for tid in ids:
            # Goal-mode pre-completion judge gate (mirrors the gate in
            # tools/kanban_tools.py:_handle_complete — Issue #38367).
            # Without this, a goal_mode worker can call
            # `hermes kanban complete <id>` from the terminal tool and
            # bypass the auxiliary judge that the tool-call path enforces.
            task = kb.get_task(conn, tid)
            if task and task.goal_mode:
                judge_available = False
                try:
                    from agent.auxiliary_client import get_text_auxiliary_client
                    _client, _model = get_text_auxiliary_client("goal_judge")
                    judge_available = _client is not None and bool(_model)
                except Exception:
                    pass
                if judge_available:
                    from hermes_cli.goals import judge_goal
                    verdict = "done"
                    reason = ""
                    try:
                        # judge_goal returns (verdict, reason, parse_failed,
                        # wait_directive, transport_failed) — see
                        # hermes_cli/goals.py. Unpacking fewer raises
                        # ValueError into the fail-open handler below,
                        # silently disabling the gate.
                        verdict, reason, _, _, _ = judge_goal(
                            goal=f"{task.title}\n\n{task.body or ''}".strip(),
                            last_response=(summary or args.result or "").strip(),
                        )
                    except Exception as judge_exc:
                        import logging as _logging
                        _logging.getLogger(__name__).warning(
                            "goal judge check failed, allowing completion: %s",
                            judge_exc,
                            exc_info=True,
                        )
                    if verdict != "done":
                        print(
                            f"kanban: goal completion of {tid} rejected by judge: {reason}. "
                            f"Provide evidence matching the task's acceptance criteria.",
                            file=sys.stderr,
                        )
                        failed.append(tid)
                        continue

            if not kb.complete_task(
                conn, tid,
                result=args.result,
                summary=summary,
                metadata=metadata,
                expected_run_id=_worker_run_id_for(tid),
            ):
                failed.append(tid)
                print(f"cannot complete {tid} (unknown id or terminal state)", file=sys.stderr)
            else:
                print(f"Completed {tid}")
    return 0 if not failed else 1


def _cmd_edit(args: argparse.Namespace) -> int:
    raw_meta = getattr(args, "metadata", None)
    metadata = None
    if raw_meta:
        try:
            metadata = json.loads(raw_meta)
            if not isinstance(metadata, dict):
                raise ValueError("must be a JSON object")
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"kanban: --metadata: {exc}", file=sys.stderr)
            return 2
    with kb.connect_closing() as conn:
        if not kb.edit_completed_task_result(
            conn,
            args.task_id,
            result=args.result,
            summary=getattr(args, "summary", None),
            metadata=metadata,
        ):
            print(
                f"cannot edit {args.task_id} (unknown id or task is not done)",
                file=sys.stderr,
            )
            return 1
    print(f"Edited {args.task_id}")
    return 0


def _cmd_block(args: argparse.Namespace) -> int:
    reason = " ".join(args.reason).strip() if args.reason else None
    kind = getattr(args, "kind", None)
    author = _profile_author()
    ids = [args.task_id] + list(getattr(args, "ids", None) or [])
    failed: list[str] = []
    with kb.connect_closing() as conn:
        for tid in ids:
            if reason:
                kb.add_comment(conn, tid, author, f"BLOCKED: {reason}")
            worker_run_id = _worker_run_id_for(tid)
            if worker_run_id is not None:
                blocked = kb.block_task(
                    conn,
                    tid,
                    reason=reason,
                    kind=kind,
                    expected_run_id=worker_run_id,
                )
            else:
                blocked = kb.block_task_and_terminate(
                    conn,
                    tid,
                    reason=reason,
                    kind=kind,
                )
            if not blocked:
                failed.append(tid)
                print(f"cannot block {tid}", file=sys.stderr)
            else:
                # Report where the task actually landed — dependency blocks go
                # to todo, and a tripped unblock-loop breaker routes to triage.
                landed = kb.get_task(conn, tid)
                where = landed.status if landed else "blocked"
                suffix = f": {reason}" if reason else ""
                if where == "todo":
                    print(f"{tid} → todo (dependency wait){suffix}")
                elif where == "triage":
                    print(
                        f"{tid} → triage (unblock loop detected — needs a "
                        f"human decision){suffix}"
                    )
                else:
                    print(f"Blocked {tid}{suffix}")
    return 0 if not failed else 1


def _cmd_schedule(args: argparse.Namespace) -> int:
    reason = " ".join(args.reason).strip() if args.reason else None
    author = _profile_author()
    ids = [args.task_id] + list(getattr(args, "ids", None) or [])
    failed: list[str] = []
    with kb.connect_closing() as conn:
        for tid in ids:
            if reason:
                kb.add_comment(conn, tid, author, f"SCHEDULED: {reason}")
            if not kb.schedule_task(
                conn,
                tid,
                reason=reason,
                expected_run_id=_worker_run_id_for(tid),
            ):
                failed.append(tid)
                print(f"cannot schedule {tid}", file=sys.stderr)
            else:
                print(f"Scheduled {tid}" + (f": {reason}" if reason else ""))
    return 0 if not failed else 1


def _cmd_unblock(args: argparse.Namespace) -> int:
    ids = list(args.task_ids or [])
    if not ids:
        print("at least one task_id is required", file=sys.stderr)
        return 1
    reason = getattr(args, "reason", None)
    if reason is not None:
        reason = reason.strip() or None
    author = _profile_author() if reason else None
    failed: list[str] = []
    with kb.connect_closing() as conn:
        for tid in ids:
            if reason:
                kb.add_comment(conn, tid, author, f"UNBLOCK: {reason}")
            if not kb.unblock_task(conn, tid):
                failed.append(tid)
                print(f"cannot unblock {tid} (not blocked/scheduled?)", file=sys.stderr)
            else:
                print(f"Unblocked {tid}" + (f": {reason}" if reason else ""))
    return 0 if not failed else 1


def _cmd_reopen_review(args: argparse.Namespace) -> int:
    """Re-open review on a previously-reviewed task (upstream issue #99577).

    Our loop equivalent of upstream's review→ready flip: record a durable
    review-reopen ask (who asked and why) and re-wake the resolved reviewer
    via the one ``send_dispatcher_message`` base. No status change — for a
    plan-bound task the reviewer answers with 'plan review', for a plain
    card with kanban_request_changes.
    """
    tid = (args.task_id or "").strip()
    if not tid:
        print("at least one task_id is required", file=sys.stderr)
        return 1
    reason = " ".join(getattr(args, "reason", None) or []).strip()
    author = _profile_author()
    with kb.connect_closing() as conn:
        task = kb.get_task(conn, tid)
        if task is None:
            print(f"kanban: task {tid} not found", file=sys.stderr)
            return 1
        text = (
            f"{tid} → review re-opened by {author}"
            + (f": {reason}" if reason else "")
            + "\n\nInspect this task and respond — 'plan review' for "
            "plan-bound tasks, kanban_request_changes for plain cards."
        )
        ok, detail = kb.send_dispatcher_message(
            conn,
            tid,
            direction="to-dispatcher",
            kind="review-reopened",
            text=text,
            actor=author,
        )
        if not ok:
            print(f"kanban: {detail}", file=sys.stderr)
            return 1
        print(f"Review re-opened on {tid}: {detail}")
    return 0


def _cmd_promote(args: argparse.Namespace) -> int:
    reason = " ".join(args.reason).strip() if args.reason else None
    author = _profile_author()
    as_json = getattr(args, "json", False)
    extra_ids = list(getattr(args, "ids", None) or [])
    # Dedupe while preserving order; positional task_id always first.
    ids: list[str] = []
    seen: set[str] = set()
    for tid in [args.task_id, *extra_ids]:
        if tid not in seen:
            ids.append(tid)
            seen.add(tid)

    results: list[dict[str, object]] = []
    with kb.connect_closing() as conn:
        for tid in ids:
            ok, err = kb.promote_task(
                conn,
                tid,
                actor=author,
                reason=reason,
                force=bool(args.force),
                dry_run=bool(args.dry_run),
            )
            results.append({
                "task_id": tid,
                "promoted": ok,
                "dry_run": bool(args.dry_run),
                "forced": bool(args.force),
                "reason": reason,
                "error": err,
            })

    failed = [r for r in results if not r["promoted"]]
    if as_json:
        # Single-id stays a flat object for back-compat; bulk emits a list.
        payload: object = results[0] if len(results) == 1 else results
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if not failed else 1

    tag = " (dry)" if args.dry_run else ""
    label = "Would promote" if args.dry_run else "Promoted"
    for r in results:
        if r["promoted"]:
            suffix = f": {reason}" if reason else ""
            print(f"{label} {r['task_id']} -> ready{tag}{suffix}")
        else:
            print(f"cannot promote {r['task_id']}: {r['error']}", file=sys.stderr)
    return 0 if not failed else 1


def _cmd_archive(args: argparse.Namespace) -> int:
    ids = list(args.task_ids or [])
    purge_ids = list(getattr(args, "purge_ids", None) or [])
    if ids and purge_ids:
        print("choose either task_ids to archive or --rm archived task_ids", file=sys.stderr)
        return 1
    if not ids and not purge_ids:
        print("at least one task_id is required", file=sys.stderr)
        return 1
    failed: list[str] = []
    with kb.connect_closing() as conn:
        if purge_ids:
            for tid in purge_ids:
                if not kb.delete_archived_task(conn, tid):
                    failed.append(tid)
                    print(f"cannot delete {tid} (must already be archived)", file=sys.stderr)
                else:
                    print(f"Deleted {tid}")
            return 0 if not failed else 1
        for tid in ids:
            if not kb.archive_task(conn, tid):
                failed.append(tid)
                print(f"cannot archive {tid}", file=sys.stderr)
            else:
                print(f"Archived {tid}")
    return 0 if not failed else 1


def _cmd_tail(args: argparse.Namespace) -> int:
    last_id = 0
    print(f"Tailing events for {args.task_id}. Ctrl-C to stop.")
    try:
        while True:
            with kb.connect_closing() as conn:
                events = kb.list_events(conn, args.task_id)
            for e in events:
                if e.id > last_id:
                    pl = f" {e.payload}" if e.payload else ""
                    print(f"[{_fmt_ts(e.created_at)}] {e.kind}{pl}", flush=True)
                    last_id = e.id
            time.sleep(max(0.1, args.interval))
    except KeyboardInterrupt:
        print("\n(stopped)")
        return 0


def _cmd_dispatch(args: argparse.Namespace) -> int:
    # Honour kanban.default_assignee as the fallback for unassigned ready
    # tasks (#27145), kanban.max_in_progress as the global concurrency cap
    # (#33488), kanban.max_in_progress_per_profile as the per-profile
    # cap (#21582), and kanban.max_spawn as the per-tick spawn limit
    # (#28805). Same semantics as the gateway dispatch path so behavior
    # matches whether the user runs the CLI directly or relies on the
    # gateway-embedded dispatcher.
    try:
        from hermes_cli.config import load_config
        _cfg = load_config()
        _kanban_cfg = _cfg.get("kanban", {}) if isinstance(_cfg, dict) else {}
        default_assignee = (_kanban_cfg.get("default_assignee") or "").strip() or None

        def _coerce_positive_int(value):
            if value is None:
                return None
            try:
                ival = int(value)
            except (TypeError, ValueError):
                return None
            return ival if ival >= 1 else None

        max_in_progress_per_profile = _coerce_positive_int(
            _kanban_cfg.get("max_in_progress_per_profile")
        )
        max_in_progress = _coerce_positive_int(_kanban_cfg.get("max_in_progress"))
        # CLI --max overrides config kanban.max_spawn when both are present;
        # CLI is the more explicit signal so it wins.
        cli_max = getattr(args, "max", None)
        max_spawn = cli_max if cli_max is not None else _coerce_positive_int(
            _kanban_cfg.get("max_spawn")
        )
    except Exception:
        default_assignee = None
        max_in_progress_per_profile = None
        max_in_progress = None
        max_spawn = getattr(args, "max", None)
    with kb.connect_closing() as conn:
        res = kb.dispatch_once(
            conn,
            dry_run=args.dry_run,
            max_spawn=max_spawn,
            max_in_progress=max_in_progress,
            failure_limit=getattr(args, "failure_limit", kb.DEFAULT_SPAWN_FAILURE_LIMIT),
            default_assignee=default_assignee,
            max_in_progress_per_profile=max_in_progress_per_profile,
        )
    if getattr(args, "json", False):
        print(json.dumps({
            "reclaimed": res.reclaimed,
            "crashed": res.crashed,
            "timed_out": res.timed_out,
            "stale": res.stale,
            "auto_blocked": res.auto_blocked,
            "promoted": res.promoted,
            "spawned": [
                {"task_id": tid, "assignee": who, "workspace": ws}
                for (tid, who, ws) in res.spawned
            ],
            "skipped_unassigned": res.skipped_unassigned,
            "skipped_nonspawnable": res.skipped_nonspawnable,
            "skipped_per_profile_capped": [
                {"task_id": tid, "assignee": who, "current": current}
                for (tid, who, current) in res.skipped_per_profile_capped
            ],
            "auto_assigned_default": res.auto_assigned_default,
        }, indent=2))
        return 0
    print(f"Reclaimed:    {res.reclaimed}")
    print(f"Crashed:      {len(res.crashed)}")
    if res.crashed:
        print(f"  {', '.join(res.crashed)}")
    print(f"Timed out:    {len(res.timed_out)}")
    if res.timed_out:
        print(f"  {', '.join(res.timed_out)}")
    print(f"Stale:        {len(res.stale)}")
    if res.stale:
        print(f"  {', '.join(res.stale)}")
    print(f"Auto-blocked: {len(res.auto_blocked)}")
    if res.auto_blocked:
        print(f"  {', '.join(res.auto_blocked)}")
    print(f"Promoted:     {res.promoted}")
    print(f"Spawned:      {len(res.spawned)}")
    for tid, who, ws in res.spawned:
        tag = " (dry)" if args.dry_run else ""
        print(f"  - {tid}  ->  {who}  @ {ws or '-'}{tag}")
    if res.auto_assigned_default:
        print(
            f"Auto-assigned to kanban.default_assignee={default_assignee!r}: "
            f"{', '.join(res.auto_assigned_default)}"
        )
    if res.skipped_unassigned:
        print(f"Skipped (unassigned): {', '.join(res.skipped_unassigned)}")
    if res.skipped_per_profile_capped:
        for tid, who, current in res.skipped_per_profile_capped:
            print(
                f"Deferred ({who} at per-profile cap, {current} running): {tid}"
            )
    if res.skipped_nonspawnable:
        print(
            f"Skipped (non-spawnable assignee — terminal lane, OK): "
            f"{', '.join(res.skipped_nonspawnable)}"
        )
    return 0


def _cmd_daemon(args: argparse.Namespace) -> int:
    """Deprecated — the dispatcher now runs inside the gateway.

    Left in as a stub so users with the old command in scripts/systemd
    units get a clear migration message instead of a cryptic
    "no such command" error. A ``--force`` escape hatch keeps the old
    standalone daemon alive for the rare edge case where someone truly
    cannot run the gateway (e.g. running on a host that forbids
    long-lived background services), but the default path exits 2
    with guidance so nobody accidentally keeps running two dispatchers
    against the same kanban.db.
    """
    # --force lets power users keep the standalone loop for one more
    # release cycle. Undocumented in `--help` so nobody discovers it
    # casually — intentional.
    if not getattr(args, "force", False):
        print(
            "hermes kanban daemon: DEPRECATED — the dispatcher now runs\n"
            "inside the gateway. To use kanban:\n"
            "\n"
            "    hermes gateway start       # starts the gateway + embedded dispatcher\n"
            "\n"
            "Ready tasks will be picked up on the next dispatcher tick\n"
            "(default: every 60 seconds). Configure via config.yaml:\n"
            "\n"
            "    kanban:\n"
            "      dispatch_in_gateway: true      # default\n"
            "      dispatch_interval_seconds: 60\n"
            "      failure_limit: 2              # consecutive non-success attempts before auto-block\n"
            "\n"
            "Running both the gateway AND this standalone daemon will\n"
            "race for claims. If you truly need the old standalone\n"
            "daemon (no gateway available), rerun with --force.",
            file=sys.stderr,
        )
        return 2

    # Legacy path — same logic as before, kept behind --force.
    # Make sure the DB exists before printing "started" so the user sees the
    # correct DB path and any init error surfaces immediately.
    kb.init_db()

    pidfile = getattr(args, "pidfile", None)
    if pidfile:
        try:
            Path(pidfile).parent.mkdir(parents=True, exist_ok=True)
            Path(pidfile).write_text(str(os.getpid()), encoding="utf-8")
        except OSError as exc:
            print(f"warning: could not write pidfile {pidfile}: {exc}", file=sys.stderr)

    verbose = bool(getattr(args, "verbose", False))
    print(
        f"Kanban dispatcher running STANDALONE via --force "
        f"(interval={args.interval}s, pid={os.getpid()}). "
        f"Ctrl-C to stop. NOTE: if a gateway is also running with "
        f"dispatch_in_gateway=true (default), you have two dispatchers "
        f"racing for claims.",
        file=sys.stderr,
    )

    # Health telemetry: warn when every tick finds ready work but fails to
    # spawn any worker. Catches broken profiles, PATH drift, missing venv,
    # credential loss — cases where the per-task circuit breaker auto-blocks
    # each task quietly but the operator has no signal that the dispatcher
    # itself is dysfunctional.
    HEALTH_WINDOW = 6  # ticks (default 30s at interval=5)
    health_state = {"bad_ticks": 0, "last_warn_at": 0}

    def _on_tick(res):
        ready_pending = bool(res.skipped_unassigned) or _ready_queue_nonempty()
        spawned_any = bool(res.spawned)
        if ready_pending and not spawned_any:
            health_state["bad_ticks"] += 1
        else:
            health_state["bad_ticks"] = 0
        # Emit a warning once per HEALTH_WINDOW bad ticks (not every tick)
        # so log volume stays bounded while the problem persists.
        if health_state["bad_ticks"] >= HEALTH_WINDOW:
            now = int(time.time())
            # Rate-limit repeats: at most one warning per 5 minutes.
            if now - health_state["last_warn_at"] >= 300:
                print(
                    f"[{_fmt_ts(now)}] WARN dispatcher stuck: "
                    f"ready queue non-empty for {health_state['bad_ticks']} "
                    f"consecutive ticks but 0 workers spawned successfully. "
                    f"Check profile health (venv, PATH, credentials) and "
                    f"`hermes kanban list --status ready` / "
                    f"`hermes kanban list --status blocked` for recent "
                    f"spawn_failed tasks.",
                    file=sys.stderr, flush=True,
                )
                health_state["last_warn_at"] = now
        if not verbose:
            return
        did_work = (
            res.reclaimed or res.crashed or res.timed_out or res.promoted
            or res.spawned or res.auto_blocked or res.stale
        )
        if did_work:
            print(
                f"[{_fmt_ts(int(time.time()))}] "
                f"reclaimed={res.reclaimed} crashed={len(res.crashed)} "
                f"timed_out={len(res.timed_out)} stale={len(res.stale)} "
                f"promoted={res.promoted} spawned={len(res.spawned)} "
                f"auto_blocked={len(res.auto_blocked)}",
                flush=True,
            )

    def _ready_queue_nonempty() -> bool:
        """Cheap probe — is there at least one ready+assigned+unclaimed
        task whose assignee maps to a real Hermes profile (i.e. one the
        dispatcher would actually try to spawn for)?

        Filters out tasks assigned to control-plane lanes
        (e.g. ``orion-cc``, ``orion-research``) that are pulled by
        terminals via ``claim_task`` directly — those are correctly idle
        from the dispatcher's perspective, not stuck.
        """
        try:
            with kb.connect_closing() as conn:
                return kb.has_spawnable_ready(conn)
        except Exception:
            return False

    try:
        kb.run_daemon(
            interval=args.interval,
            max_spawn=args.max,
            failure_limit=getattr(args, "failure_limit", kb.DEFAULT_SPAWN_FAILURE_LIMIT),
            on_tick=_on_tick,
        )
    finally:
        if pidfile:
            try:
                Path(pidfile).unlink()
            except OSError:
                pass
    print("(dispatcher stopped)")
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    """Live-stream task_events to the terminal."""
    kinds = (
        {k.strip() for k in args.kinds.split(",") if k.strip()}
        if args.kinds else None
    )
    cursor = 0
    print("Watching kanban events. Ctrl-C to stop.", flush=True)
    # Seed cursor at the latest id so we don't replay history.
    with kb.connect_closing() as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(id), 0) AS m FROM task_events"
        ).fetchone()
        cursor = int(row["m"])

    try:
        while True:
            with kb.connect_closing() as conn:
                rows = conn.execute(
                    "SELECT e.id, e.task_id, e.kind, e.payload, e.created_at, "
                    "       t.assignee, t.tenant "
                    "FROM task_events e LEFT JOIN tasks t ON t.id = e.task_id "
                    "WHERE e.id > ? ORDER BY e.id ASC LIMIT 200",
                    (cursor,),
                ).fetchall()
            for r in rows:
                cursor = max(cursor, int(r["id"]))
                if kinds and r["kind"] not in kinds:
                    continue
                if args.assignee and r["assignee"] != args.assignee:
                    continue
                if args.tenant and r["tenant"] != args.tenant:
                    continue
                try:
                    payload = json.loads(r["payload"]) if r["payload"] else None
                except Exception:
                    payload = None
                pl = f" {payload}" if payload else ""
                print(
                    f"[{_fmt_ts(r['created_at'])}] {r['task_id']:10s} "
                    f"{r['kind']:18s} (@{r['assignee'] or '-'}){pl}",
                    flush=True,
                )
            time.sleep(max(0.1, args.interval))
    except KeyboardInterrupt:
        print("\n(stopped)")
        return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    with kb.connect_closing() as conn:
        stats = kb.board_stats(conn)
    if getattr(args, "json", False):
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0
    print("By status:")
    for k in ("triage", "todo", "scheduled", "ready", "running", "blocked", "attention", "done"):
        print(f"  {k:8s}  {stats['by_status'].get(k, 0)}")
    if stats["by_assignee"]:
        print("\nBy assignee:")
        for who, counts in sorted(stats["by_assignee"].items()):
            parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            print(f"  {who:20s}  {parts}")
    age = stats["oldest_ready_age_seconds"]
    if age is not None:
        print(f"\nOldest ready task age: {int(age)}s")
    return 0


def _cmd_log(args: argparse.Namespace) -> int:
    content = kb.read_worker_log(args.task_id, tail_bytes=args.tail)
    if content is None:
        print(f"(no log for {args.task_id} — task may not have spawned yet)",
              file=sys.stderr)
        return 1
    sys.stdout.write(content)
    if not content.endswith("\n"):
        sys.stdout.write("\n")
    return 0


def _cmd_runs(args: argparse.Namespace) -> int:
    """Show attempt history for a task."""
    rsk = _run_state_kwargs(args)
    if rsk is None:
        print(
            "kanban runs: pass both --state-type and --state-name, or omit both",
            file=sys.stderr,
        )
        return 2
    with kb.connect_closing() as conn:
        runs = kb.list_runs(conn, args.task_id, **rsk)
    if getattr(args, "json", False):
        print(json.dumps([
            {
                "id": r.id, "profile": r.profile, "status": r.status,
                "outcome": r.outcome, "started_at": r.started_at,
                "ended_at": r.ended_at, "summary": r.summary,
                "error": r.error, "metadata": r.metadata,
                "worker_pid": r.worker_pid, "step_key": r.step_key,
            } for r in runs
        ], indent=2, ensure_ascii=False))
        return 0
    if not runs:
        print(f"(no runs yet for {args.task_id})")
        return 0
    print(f"{'#':3s}  {'OUTCOME':12s}  {'PROFILE':16s}  {'ELAPSED':>8s}  STARTED")
    for i, r in enumerate(runs, 1):
        end = r.ended_at or int(time.time())
        # Clamp to 0 so NTP backward-jumps don't print negative durations.
        elapsed = max(0, end - r.started_at)
        if elapsed < 60:
            el = f"{elapsed}s"
        elif elapsed < 3600:
            el = f"{elapsed // 60}m"
        else:
            el = f"{elapsed / 3600:.1f}h"
        outcome = r.outcome or ("(running)" if not r.ended_at else r.status)
        print(f"{i:3d}  {outcome:12s}  {(r.profile or '-'):16s}  {el:>8s}  {_fmt_ts(r.started_at)}")
        if r.summary:
            # Indent and truncate long summaries to keep the table readable.
            summary = r.summary.splitlines()[0][:100]
            print(f"     → {summary}")
        if r.error:
            print(f"     ✖ {r.error[:100]}")
    return 0


def _cmd_context(args: argparse.Namespace) -> int:
    with kb.connect_closing() as conn:
        text = kb.build_worker_context(conn, args.task_id)
    print(text)
    return 0


def _cmd_specify(args: argparse.Namespace) -> int:
    """Flesh out a triage task (or all of them) via auxiliary LLM,
    then promote to todo. Thin wrapper over ``kanban_specify``."""
    from hermes_cli import kanban_specify as spec

    all_flag = bool(getattr(args, "all_triage", False))
    tenant = getattr(args, "tenant", None)
    author = getattr(args, "author", None) or _profile_author()
    want_json = bool(getattr(args, "json", False))

    if args.task_id and all_flag:
        print(
            "kanban: pass either a task id OR --all, not both",
            file=sys.stderr,
        )
        return 2

    if all_flag:
        ids = spec.list_triage_ids(tenant=tenant)
        if not ids:
            msg = (
                "No triage tasks"
                + (f" for tenant {tenant!r}" if tenant else "")
                + "."
            )
            if want_json:
                print(json.dumps({"specified": 0, "total": 0}))
            else:
                print(msg)
            return 0
    elif args.task_id:
        ids = [args.task_id]
    else:
        print(
            "kanban: specify requires a task id or --all",
            file=sys.stderr,
        )
        return 2

    ok_count = 0
    fail_count = 0
    for tid in ids:
        outcome = spec.specify_task(tid, author=author)
        if outcome.ok:
            ok_count += 1
        else:
            fail_count += 1
        if want_json:
            print(json.dumps({
                "task_id": outcome.task_id,
                "ok": outcome.ok,
                "reason": outcome.reason,
                "new_title": outcome.new_title,
            }))
        elif outcome.ok:
            title_suffix = (
                f" — retitled: {outcome.new_title!r}"
                if outcome.new_title
                else ""
            )
            print(f"Specified {outcome.task_id} → todo{title_suffix}")
        else:
            print(
                f"kanban: specify {outcome.task_id}: {outcome.reason}",
                file=sys.stderr,
            )
    if not all_flag:
        return 0 if ok_count == 1 else 1
    # --all: succeed if at least one promotion landed; exit 1 only when
    # every candidate failed (honest signal for scripts).
    return 0 if (ok_count > 0 or not ids) else 1


def _cmd_decompose(args: argparse.Namespace) -> int:
    """Fan a triage task (or all of them) out into a graph of child
    tasks via the auxiliary LLM, routed to specialist profiles by
    description. Thin wrapper over ``kanban_decompose``."""
    from hermes_cli import kanban_decompose as decomp

    all_flag = bool(getattr(args, "all_triage", False))
    tenant = getattr(args, "tenant", None)
    author = getattr(args, "author", None) or _profile_author()
    want_json = bool(getattr(args, "json", False))

    if args.task_id and all_flag:
        print(
            "kanban: pass either a task id OR --all, not both",
            file=sys.stderr,
        )
        return 2

    if all_flag:
        ids = decomp.list_triage_ids(tenant=tenant)
        if not ids:
            msg = (
                "No triage tasks"
                + (f" for tenant {tenant!r}" if tenant else "")
                + "."
            )
            if want_json:
                print(json.dumps({"decomposed": 0, "total": 0}))
            else:
                print(msg)
            return 0
    elif args.task_id:
        ids = [args.task_id]
    else:
        print(
            "kanban: decompose requires a task id or --all",
            file=sys.stderr,
        )
        return 2

    ok_count = 0
    for tid in ids:
        outcome = decomp.decompose_task(tid, author=author)
        if outcome.ok:
            ok_count += 1
        if want_json:
            print(json.dumps({
                "task_id": outcome.task_id,
                "ok": outcome.ok,
                "reason": outcome.reason,
                "fanout": outcome.fanout,
                "child_ids": outcome.child_ids,
                "new_title": outcome.new_title,
            }))
        elif outcome.ok:
            if outcome.fanout and outcome.child_ids:
                child_summary = ", ".join(outcome.child_ids)
                print(
                    f"Decomposed {outcome.task_id} → {len(outcome.child_ids)} "
                    f"children ({child_summary}); root promoted to todo"
                )
            else:
                title_suffix = (
                    f" — retitled: {outcome.new_title!r}"
                    if outcome.new_title
                    else ""
                )
                print(
                    f"Specified {outcome.task_id} → todo "
                    f"(no fanout){title_suffix}"
                )
        else:
            print(
                f"kanban: decompose {outcome.task_id}: {outcome.reason}",
                file=sys.stderr,
            )
    if not all_flag:
        return 0 if ok_count == 1 else 1
    return 0 if (ok_count > 0 or not ids) else 1


def _cmd_gc(args: argparse.Namespace) -> int:
    """Remove scratch workspaces of archived tasks, prune old events, and
    delete old worker logs."""
    import shutil
    scratch_root = kb.workspaces_root()
    removed_ws = 0
    with kb.connect_closing() as conn:
        rows = conn.execute(
            "SELECT id, workspace_kind, workspace_path FROM tasks WHERE status = 'archived'"
        ).fetchall()
    for row in rows:
        if row["workspace_kind"] != "scratch":
            continue
        path = Path(row["workspace_path"] or (scratch_root / row["id"]))
        try:
            path = path.resolve()
        except OSError:
            continue
        try:
            path.relative_to(scratch_root.resolve())
        except ValueError:
            # Safety: never delete outside the scratch root.
            continue
        if path.exists() and path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
            removed_ws += 1

    event_days = getattr(args, "event_retention_days", 30)
    log_days = getattr(args, "log_retention_days", 30)
    with kb.connect_closing() as conn:
        removed_events = kb.gc_events(
            conn, older_than_seconds=event_days * 24 * 3600,
        )
    removed_logs = kb.gc_worker_logs(
        older_than_seconds=log_days * 24 * 3600,
    )
    print(f"GC complete: {removed_ws} workspace(s), "
          f"{removed_events} event row(s), {removed_logs} log file(s) removed")
    return 0


def _cmd_repair(args: argparse.Namespace) -> int:
    """Check DB integrity and apply the narrow index-REINDEX auto-repair.

    Dispatched BEFORE the auto ``kb.init_db()`` in :func:`kanban_command`
    (init itself refuses corrupt DBs), so this is reachable on exactly the
    boards that need it. Exit codes: 0 = healthy / repaired / no DB file,
    1 = still corrupt (non-index corruption, or REINDEX did not produce a
    clean re-check).
    """
    try:
        report = kb.repair_db()
    except Exception as exc:  # locked/busy probe, unexpected I/O
        print(f"kanban repair: {exc}", file=sys.stderr)
        return 1

    if getattr(args, "json", False):
        print(json.dumps({
            "status": report.status,
            "db_path": str(report.db_path),
            "messages": report.messages,
            "post_repair_messages": report.post_repair_messages,
            "backup_path": (
                str(report.backup_path) if report.backup_path else None
            ),
            "reindexed": report.reindexed,
        }, indent=2))
        return 0 if report.status in {"ok", "repaired", "missing"} else 1

    if report.status == "missing":
        print(f"No kanban DB at {report.db_path} — nothing to repair.")
        return 0
    if report.status == "ok":
        print(f"{report.db_path}: integrity_check ok — no repair needed.")
        return 0
    if report.status == "repaired":
        print(f"{report.db_path}: repaired.")
        print(f"  reindexed: {', '.join(report.reindexed)}")
        if report.backup_path:
            print(f"  pre-repair backup: {report.backup_path}")
        print("  integrity_check now ok.")
        return 0
    # still corrupt
    print(f"{report.db_path}: CORRUPT.", file=sys.stderr)
    for line in (report.messages or [])[:10]:
        print(f"  {line}", file=sys.stderr)
    if report.reindexed:
        print(
            f"  REINDEX ({', '.join(report.reindexed)}) attempted but "
            f"integrity_check is still failing:",
            file=sys.stderr,
        )
        for line in (report.post_repair_messages or [])[:10]:
            print(f"    {line}", file=sys.stderr)
    else:
        print(
            "  Not an index-only failure — automatic REINDEX repair does "
            "not apply (fail-closed).",
            file=sys.stderr,
        )
    if report.backup_path:
        print(f"  corrupt copy quarantined at: {report.backup_path}",
              file=sys.stderr)
    print(
        "  Recover manually (e.g. `sqlite3 kanban.db \".recover\"` into a "
        "fresh file) or move the file aside to start a new board.",
        file=sys.stderr,
    )
    return 1


# ---------------------------------------------------------------------------
# Slash-command entry point (used by /kanban from CLI and gateway)
# ---------------------------------------------------------------------------

_SLASH_KANBAN_HELP = """\
**/kanban** — manage the shared task board.

Common subcommands:
  `list` (alias `ls`)   List tasks on the current board
  `show <id>`           Task details + comments + events
  `stats`               Per-status / per-assignee counts
  `create <title>…`     Create a task (auto-subscribes you to events)
  `comment <id> <msg>`  Append a comment
  `attach <id> <path>`  Attach a local file; `attachments <id>` to list
  `complete <id>…`      Mark task(s) done
  `block <id> [reason]` Mark blocked; `schedule <id> [reason]` parks time-delay work; `unblock <id>` to revive
  `assign <id> <profile>`  Reassign
  `boards list`         Show all boards
  `assignees`           Known profiles + counts
  `context <id>`        Full worker-context dump
  `runs <id>`           Attempt history
  `log <id>`            Worker log

Run `/kanban <subcommand> -h` for arguments. \
Read-only commands are safe while an agent is running.\
"""


def run_slash(rest: str) -> str:
    """Execute a ``/kanban …`` string and return captured stdout/stderr.

    ``rest`` is everything after ``/kanban`` (may be empty).  Used from
    both the interactive CLI (``self._handle_kanban_command``) and the
    gateway (``_handle_kanban_command``) so formatting is identical.
    """
    import io
    import contextlib

    tokens = shlex.split(rest) if rest and rest.strip() else []

    # Bare ``/kanban`` or ``/kanban help`` / ``--help`` / ``-h`` / ``?``:
    # show the curated short-help block instead of dumping argparse's full
    # usage tree (which is enormous and reads as garbage in a chat
    # bubble).  Per-subcommand help still works via ``/kanban foo -h``.
    if not tokens or tokens[0] in {"help", "--help", "-h", "?"}:
        return _SLASH_KANBAN_HELP

    # Single argparse tree rooted at "/kanban".  build_parser() expects a
    # subparsers action to attach to, so build a throwaway one and pull
    # the kanban_parser back out — then drive it directly so usage/error
    # text reads as ``/kanban`` (not ``/kanban-wrap kanban``).
    _wrap = argparse.ArgumentParser(prog="/kanban-wrap", add_help=False)
    _wrap.exit_on_error = False  # type: ignore[attr-defined]
    _top_sub = _wrap.add_subparsers(dest="_top")
    kanban_parser = build_parser(_top_sub)
    kanban_parser.prog = "/kanban"
    kanban_parser.exit_on_error = False  # type: ignore[attr-defined]
    for _action in kanban_parser._actions:
        if isinstance(_action, argparse._SubParsersAction):
            for _name, _choice in _action.choices.items():
                _choice.prog = f"/kanban {_name}"
                _choice.exit_on_error = False  # type: ignore[attr-defined]

    def _usage_for_error() -> str:
        if tokens:
            for _action in kanban_parser._actions:
                if isinstance(_action, argparse._SubParsersAction):
                    subparser = _action.choices.get(tokens[0])
                    if subparser is not None:
                        return subparser.format_usage().rstrip()
        return kanban_parser.format_usage().rstrip()

    buf_out = io.StringIO()
    buf_err = io.StringIO()
    # ``-h`` / ``--help`` makes argparse print to stdout and SystemExit(0).
    # Capture both streams so neither the help text nor the error text
    # bypasses our buffer.
    try:
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            args = kanban_parser.parse_args(tokens)
    except SystemExit as exc:
        out = buf_out.getvalue().rstrip()
        err = buf_err.getvalue().rstrip()
        # Help dump (exit 0) → return the captured help text directly.
        if exc.code in {0, None} and out:
            return out
        body = err or out
        return f"⚠ /kanban usage error\n{body}" if body else "⚠ /kanban usage error"
    except argparse.ArgumentError as exc:
        return f"⚠ /kanban usage error\n{_usage_for_error()}\n{exc}"

    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        try:
            kanban_command(args)
        except SystemExit:
            pass
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)

    out = buf_out.getvalue().rstrip()
    err = buf_err.getvalue().rstrip()
    if err and out:
        return f"{out}\n{err}"
    return err if err else (out or "(no output)")

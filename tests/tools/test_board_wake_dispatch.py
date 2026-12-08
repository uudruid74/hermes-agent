"""Board→topic wake routing: dispatch switch + double-wake guard (t_a8031c32).

Phase 3 — the dispatch switch: on an opted-in board (board_topic:<board> in the
project DB) `dispatch_once` fires `hermes send -t <target> --task-id <id>
"work kanban task <id>"` instead of `_default_spawn` (Evan's design 2026-11-06).
Target = the board's ONE topic (assignee-qualified), or the assignee's DM when
the topic is empty (ruling #4). A CLI-created task (no origin chat) falls back
to `_default_spawn` (ruling #7).

Phase 4 — wake-claim liveness + double-wake guard: a `hermes send -t` wake has
no PID to poll, so its claim lives on `last_heartbeat_at` (or the pickup window
while the wake is still queued behind a busy agent). `release_stale_claims` /
`detect_stale_running` hold or extend instead of reclaiming an in-flight wake —
reclaiming it would re-fire the wake next tick (double-wake) while the session
still owns the work. Beyond the window the claim reclaims and the dispatcher
re-wakes (reclaim-on-death preserved; the wake intake de-dupes the message
itself — Gopher's coordination 2026-11-06).
"""
from __future__ import annotations

import time

import pytest


# ---------------------------------------------------------------------------
# Fixtures — isolated kanban + projects DBs
# ---------------------------------------------------------------------------

@pytest.fixture
def wake_env(monkeypatch, tmp_path):
    """Isolated HERMES_HOME with kanban DB + projects DB wake mapping."""
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    # Named profiles live under <root>/profiles/<id> — the wake binding
    # database (sessions.task_id) lives in the ASSIGNEE's profile state.db.
    (home / "profiles" / "test-worker").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("USERNAME", "test-worker")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)

    from hermes_cli import kanban_db as kb
    from hermes_cli import projects_db as pdb

    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kb.connect()
    try:
        # Assignee must resolve as a profile so the dispatch loop does not
        # bucket the task as nonspawnable.
        monkeypatch.setattr(
            "hermes_cli.profiles.profile_exists", lambda name: True
        )
        with pdb.connect_closing() as pconn:
            yield conn, pconn, tmp_path
    finally:
        conn.close()


def _capture_wakes(monkeypatch):
    """Record `hermes send` wake launches; return the capture list."""
    calls: list[list[str]] = []

    def fake_spawn_detached(argv, **kw):
        calls.append([str(a) for a in argv])
        return object()  # non-None: launch succeeded

    monkeypatch.setattr(
        "hermes_cli._subprocess_compat.spawn_detached", fake_spawn_detached
    )
    return calls


def _events(conn, tid, kind):
    return conn.execute(
        "SELECT * FROM task_events WHERE task_id = ? AND kind = ?",
        (tid, kind),
    ).fetchall()


def _record_origin(conn, tid, *, chat_id="-100123", thread_id="42"):
    """Stamp the task with a chat origin (``__kanban_origin__`` comment)."""
    import json

    from hermes_cli import kanban_db as kb

    conn.execute(
        "INSERT INTO task_comments (task_id, author, body, created_at) "
        "VALUES (?, 'system', ?, ?)",
        (
            tid,
            kb._ORIGIN_MARKER
            + json.dumps(
                {
                    "platform": "telegram",
                    "chat_id": chat_id,
                    "thread_id": thread_id,
                    "profile": "test-worker",
                }
            ),
            int(time.time()),
        ),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Phase 3 — the dispatch switch
# ---------------------------------------------------------------------------

def test_opted_in_board_dispatch_wakes_topic(wake_env, monkeypatch):
    """A wake-routed board fires `hermes send -t`, not a subprocess spawn."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import projects_db as pdb

    conn, pconn, _ = wake_env
    pdb.set_board_topic(pconn, "default", "telegram:-100123:42")
    tid = kb.create_task(conn, title="wake-me", assignee="test-worker")
    _record_origin(conn, tid)
    calls = _capture_wakes(monkeypatch)
    fake_spawn = lambda *a, **k: pytest.fail("_default_spawn must not run")
    monkeypatch.setattr(kb, "_default_spawn", fake_spawn)

    kb.dispatch_once(conn)

    assert len(calls) == 1, f"expected one wake launch, got {calls}"
    argv = calls[0]
    # Ruling #4: the board's ONE topic, assignee-qualified, and the wake
    # carries the task id so the intake can bind it (gap 1).
    assert argv[:3][-2:] == ["send"] or "send" in argv
    i = argv.index("send")
    assert argv[i + 1 : i + 5] == [
        "--task-id", tid, "-t", "test-worker:telegram:-100123:42",
    ]
    assert argv[i + 5] == f"work kanban task {tid}: wake-me"
    rows = _events(conn, tid, "wake_fired")
    assert len(rows) == 1, "wake_fired must be recorded on the claimed run"
    assert kb.get_task(conn, tid).status == "running"


def test_origin_coordinates_preferred_over_empty_topic_dm(wake_env, monkeypatch):
    """Evan 2026-12-01 (t_be42546e): CHAT COORDINATES in the origin WIN
    over the board's empty-topic DM fallback — a task created in a topic
    must wake INTO that topic, never the agent's DM. The board topic map
    is a fallback for coordinate-less origins, not a veto over explicit
    coordinates."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import projects_db as pdb

    conn, pconn, _ = wake_env
    pdb.set_board_topic(pconn, "default", "")
    tid = kb.create_task(conn, title="topic-created", assignee="test-worker")
    _record_origin(conn, tid)
    calls = _capture_wakes(monkeypatch)

    kb.dispatch_once(conn)

    assert len(calls) == 1
    argv = calls[0]
    i = argv.index("send")
    # Coordinates win: assignee + platform:chat:thread, never bare DM.
    assert argv[i + 1 : i + 5] == [
        "--task-id", tid, "-t", "test-worker:telegram:-100123:42",
    ]


def test_default_board_without_coordinates_falls_back_to_dm(wake_env, monkeypatch):
    """DM fallback applies ONLY to Default board tasks with no usable chat
    coordinates (Evan's routing law) — a chatless/CLI-created task on
    Default wakes the bare assignee (send_cmd expands to the DM)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import projects_db as pdb

    conn, pconn, _ = wake_env
    pdb.set_board_topic(pconn, "default", "")
    tid = kb.create_task(conn, title="dm-me", assignee="test-worker")
    # NOTE: no _record_origin — coordinate-less by construction.
    calls = _capture_wakes(monkeypatch)

    kb.dispatch_once(conn)

    # Two wakes fire for a chatless task: status-change + work-wake. Both
    # target the bare assignee (DM), never a coordinate-anchored target.
    assert len(calls) == 2
    work_wake = [c for c in calls if any(a.startswith("work kanban task") for a in c)]
    assert len(work_wake) == 1
    argv = work_wake[0]
    i = argv.index("send")
    # DM fallback = bare assignee (send_cmd expands it to the agent DM).
    assert argv[i + 1 : i + 5] == [
        "--task-id", tid, "-t", "test-worker",
    ]


def test_stale_partial_coordinates_log_warning_and_use_board_route(
    wake_env, monkeypatch, caplog
):
    """A stale/partial origin (chat_id without platform) logs an explicit
    fallback warning — never a silent DM — then uses the board route."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import projects_db as pdb

    conn, pconn, _ = wake_env
    pdb.set_board_topic(pconn, "default", "telegram:-100123:42")
    tid = kb.create_task(conn, title="stale-origin", assignee="test-worker")
    import json as _json

    conn.execute(
        "INSERT INTO task_comments (task_id, author, body, created_at) "
        "VALUES (?, 'system', ?, ?)",
        (
            tid,
            kb._ORIGIN_MARKER
            + _json.dumps({"platform": "", "chat_id": "-100123", "thread_id": ""}),
            int(time.time()),
        ),
    )
    conn.commit()
    calls = _capture_wakes(monkeypatch)

    kb.dispatch_once(conn)

    work_wake = [c for c in calls if any(a.startswith("work kanban task") for a in c)]
    assert len(work_wake) == 1
    argv = work_wake[0]
    i = argv.index("send")
    assert argv[i + 1 : i + 5] == [
        "--task-id", tid, "-t", "test-worker:telegram:-100123:42",
    ]
    assert any("marker present but stale/empty" in r.message for r in caplog.records)


def test_unmapped_board_keeps_legacy_spawn_for_session_origin_task(wake_env, monkeypatch):
    """No mapping entry -> not opted in -> a SESSION-POINTER origin (no chat
    coordinates) keeps `_default_spawn` (Evan 2026-12-01: coordinates are
    what enable the wake; without them the board route decides, and an
    unmapped board has no wake route)."""
    from hermes_cli import kanban_db as kb

    conn, _, _ = wake_env
    tid = kb.create_task(conn, title="spawn-me", assignee="test-worker", board="other")
    import json as _json

    conn.execute(
        "INSERT INTO task_comments (task_id, author, body, created_at) "
        "VALUES (?, 'system', ?, ?)",
        (
            tid,
            kb._ORIGIN_MARKER
            + _json.dumps({"platform": "session", "chat_id": "20261130_000000_abc123"}),
            int(time.time()),
        ),
    )
    conn.commit()
    calls = _capture_wakes(monkeypatch)
    spawned: list[str] = []
    monkeypatch.setattr(
        kb, "_default_spawn",
        lambda task, workspace, board=None: spawned.append(task.id) or 12345,
    )

    kb.dispatch_once(conn, board="other")

    assert calls == [], "unmapped boards must never wake"
    assert spawned == [tid]
    assert kb.get_task(conn, tid).status == "running"


def test_cli_created_task_wakes_assignee_agent(wake_env, monkeypatch):
    """Ruling #7 superseded (Evan 2026-11-30): a chatless/CLI-created task
    wakes the ASSIGNEE agent via `-t` — never the legacy spawn, whose worker
    notifications fall back to the home channel."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import projects_db as pdb

    conn, pconn, _ = wake_env
    pdb.set_board_topic(pconn, "default", "telegram:-100123:42")
    tid = kb.create_task(conn, title="cli-created", assignee="test-worker")
    calls = _capture_wakes(monkeypatch)
    monkeypatch.setattr(
        kb, "_default_spawn",
        lambda *a, **k: pytest.fail("legacy spawn must not run for chatless tasks"),
    )

    kb.dispatch_once(conn)

    # Two wakes fire for a chatless task: the status-change notification
    # (🔄 → running) and the work-wake ("work kanban task …"). Both target
    # the assignee agent — never the home channel.
    assert len(calls) == 2, f"expected two agent wakes, got {calls}"
    work_wakes = [c for c in calls if c[-1].startswith(f"work kanban task {tid}")]
    status_wakes = [c for c in calls if not c[-1].startswith(f"work kanban task {tid}")]
    assert len(work_wakes) == 1
    assert len(status_wakes) == 1
    for argv in work_wakes:
        i = argv.index("send")
        # Bare assignee: send_cmd expands it to the agent's DM wake.
        assert argv[i + 1 : i + 5] == [
            "--task-id", tid, "-t", "test-worker",
        ]
    wa = status_wakes[0]
    assert "-t" in wa and wa[wa.index("-t") + 1] == "test-worker"
    rows = _events(conn, tid, "wake_fired")
    assert len(rows) == 1, "wake_fired must be recorded on the claimed run"
    assert kb.get_task(conn, tid).status == "running"


def test_origin_task_on_mapped_board_wakes(wake_env, monkeypatch):
    """Flip side of the ruling #7 guard: an origin-carrying task DOES wake."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import projects_db as pdb

    conn, pconn, _ = wake_env
    pdb.set_board_topic(pconn, "default", "telegram:-100123:42")
    tid = kb.create_task(conn, title="origin-task", assignee="test-worker")
    _record_origin(conn, tid)
    calls = _capture_wakes(monkeypatch)
    monkeypatch.setattr(
        kb, "_default_spawn",
        lambda *a, **k: pytest.fail("ruling #7 fallback must not fire"),
    )

    kb.dispatch_once(conn)

    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Phase 4 — wake-claim liveness / double-wake guard
# ---------------------------------------------------------------------------

def _claim_and_wake_fire(conn, tid, *, wake=True):
    """Claim the task and (optionally) stamp a wake_fired event on the run."""
    task = kb_claim(conn, tid)
    run_id = conn.execute(
        "SELECT current_run_id FROM tasks WHERE id = ?", (tid,)
    ).fetchone()[0]
    if wake:
        from hermes_cli import kanban_db as kb

        with kb.write_txn(conn):
            kb._append_event(
                conn, tid, "wake_fired", {"target": "x", "run_id": run_id},
                run_id=run_id,
            )
    return int(run_id)


def kb_claim(conn, tid):
    from hermes_cli import kanban_db as kb

    claimed = kb.claim_task(conn, tid)
    assert claimed is not None
    return claimed


def _expire_claim(conn, tid):
    conn.execute(
        "UPDATE tasks SET claim_expires = ? WHERE id = ?",
        (int(time.time()) - 5, tid),
    )
    conn.commit()


def test_wake_claim_holds_while_wake_in_flight(wake_env):
    """Gap 4: an unconsumed wake never reclaims -> cannot double-fire."""
    from hermes_cli import kanban_db as kb

    conn, _, _ = wake_env
    tid = kb.create_task(conn, title="busy-agent", assignee="test-worker")
    _claim_and_wake_fire(conn, tid)
    _expire_claim(conn, tid)

    kb.release_stale_claims(conn)

    row = kb.get_task(conn, tid)
    assert row.status == "running", "in-flight wake must not be reclaimed"
    assert row.claim_lock, "claim must be extended, not released"
    kinds = [r["kind"] for r in _events(conn, tid, "claim_extended")]
    assert kinds == ["claim_extended"], "extension must be observable"


def test_wake_claim_kept_alive_by_heartbeat(wake_env):
    """A heartbeating woken worker keeps its claim past the pickup window."""
    from hermes_cli import kanban_db as kb

    conn, _, _ = wake_env
    tid = kb.create_task(conn, title="heartbeater", assignee="test-worker")
    run_id = _claim_and_wake_fire(conn, tid)
    # Wake fired long ago (pickup window passed) but the worker heartbeats.
    conn.execute(
        "UPDATE task_events SET created_at = ? WHERE task_id = ? AND kind = 'wake_fired'",
        (int(time.time()) - 2 * 60 * 60, tid),
    )
    conn.execute(
        "UPDATE tasks SET claim_expires = ?, last_heartbeat_at = ? WHERE id = ?",
        (int(time.time()) - 5, int(time.time()), tid),
    )
    conn.commit()

    kb.release_stale_claims(conn)

    assert kb.get_task(conn, tid).status == "running"


def test_wake_claim_reclaims_after_pickup_window(wake_env):
    """Reclaim-on-death: a lost wake (never picked up) re-dispatches."""
    from hermes_cli import kanban_db as kb

    conn, _, _ = wake_env
    tid = kb.create_task(conn, title="lost-wake", assignee="test-worker")
    _claim_and_wake_fire(conn, tid)
    conn.execute(
        "UPDATE task_events SET created_at = ? WHERE task_id = ? AND kind = 'wake_fired'",
        (int(time.time()) - 2 * 60 * 60, tid),
    )
    _expire_claim(conn, tid)

    kb.release_stale_claims(conn)

    assert kb.get_task(conn, tid).status == "ready", "lost wake must requeue"


def test_plain_null_pid_claim_still_reclaims(wake_env):
    """Guard is wake-scoped: manually-claimed tasks keep legacy reclaim."""
    from hermes_cli import kanban_db as kb

    conn, _, _ = wake_env
    tid = kb.create_task(conn, title="manual-claim", assignee="test-worker")
    _claim_and_wake_fire(conn, tid, wake=False)
    _expire_claim(conn, tid)

    kb.release_stale_claims(conn)

    assert kb.get_task(conn, tid).status == "ready"


def test_detect_stale_skips_wake_in_flight(wake_env):
    """detect_stale_running must not reset a queued-but-unconsumed wake."""
    from hermes_cli import kanban_db as kb

    conn, _, _ = wake_env
    tid = kb.create_task(conn, title="queued-wake", assignee="test-worker")
    _claim_and_wake_fire(conn, tid)
    # Very old start, no heartbeat, but the wake is fresh (still queued).
    conn.execute(
        "UPDATE tasks SET started_at = ? WHERE id = ?",
        (int(time.time()) - 24 * 60 * 60, tid),
    )
    conn.commit()

    reclaimed = kb.detect_stale_running(conn, stale_timeout_seconds=1)

    assert tid not in reclaimed
    assert kb.get_task(conn, tid).status == "running"


# ---------------------------------------------------------------------------
# Gap 1 carry+bind — wake intake is idempotent (Gopher's edge, 2026-11-06)
# ---------------------------------------------------------------------------

def test_bind_wake_task_binds_session(wake_env):
    """The wake binds its task to the target session (`sessions.task_id`)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.profiles import get_profile_dir

    conn, _, _ = wake_env
    tid = kb.create_task(conn, title="bind-me", assignee="test-worker")
    kb_claim(conn, tid)

    assert kb.bind_wake_task("sess-wake-1", tid) == "bound"

    from hermes_state import SessionDB

    sdb = SessionDB(db_path=get_profile_dir("test-worker") / "state.db")
    try:
        assert sdb.get_session_task_id("sess-wake-1") == tid
    finally:
        sdb.close()


def test_duplicate_wake_intake_is_suppressed(wake_env):
    """A second wake for live work in the same session no-ops (no 2nd pass)."""
    from hermes_cli import kanban_db as kb

    conn, _, _ = wake_env
    tid = kb.create_task(conn, title="dup-wake", assignee="test-worker")
    kb_claim(conn, tid)

    assert kb.bind_wake_task("sess-dup-1", tid) == "bound"
    assert kb.bind_wake_task("sess-dup-1", tid) == "duplicate"

    # Completion clears the binding -> a genuinely re-opened task rebinds.
    assert kb.complete_task(conn, tid, result="ok")
    assert kb.bind_wake_task("sess-dup-1", tid) == "bound"


def test_bind_wake_task_rebinds_on_new_target(wake_env):
    """A wake to a different session is a fresh engagement, not a duplicate."""
    from hermes_cli import kanban_db as kb

    conn, _, _ = wake_env
    tid = kb.create_task(conn, title="rebind", assignee="test-worker")
    kb_claim(conn, tid)
    assert kb.bind_wake_task("sess-a", tid) == "bound"

    assert kb.bind_wake_task("sess-b", tid) == "bound"


# ---------------------------------------------------------------------------
# Gap 3 — woken workers heartbeat from the session binding
# ---------------------------------------------------------------------------

def test_heartbeat_bridge_falls_back_to_session_binding(
    wake_env, monkeypatch
):
    """No env -> the session binding carries the worker identity (gap 3)."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    conn, _, _ = wake_env
    tid = kb.create_task(conn, title="hb-me", assignee="test-worker")
    _claim_and_wake_fire(conn, tid, wake=False)
    monkeypatch.setattr(kt, "_session_bound_task_id", lambda: tid)
    monkeypatch.setattr(kt, "_auto_heartbeat_last_attempt", 0.0)

    assert kt.heartbeat_current_worker_from_env() is True

    row = conn.execute(
        "SELECT last_heartbeat_at FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert row[0] is not None, "binding-scoped heartbeat must touch the task"


# ---------------------------------------------------------------------------
# t_6750fa2f — wake claims rot when the runtime gate skips the binding
# ---------------------------------------------------------------------------

def test_runtime_gate_reaches_binding_scoped_workers(
    wake_env, monkeypatch
):
    """The agent-loop activity gate (run_agent._touch_activity) must cover
    wake-delivered workers, not just env-carrying ones (t_6750fa2f).

    Bug: the gate tested ``HERMES_KANBAN_TASK`` before ever consulting the
    session binding, so a live gateway-woken worker (no env) never wrote a
    heartbeat; once its claim TTL and the wake pickup window passed,
    ``release_stale_claims`` reclaimed it and the next gateway boot
    re-dispatched it (observed on t_bc88fa69: ~27h rot, boot-time re-wake).
    """
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    conn, _, _ = wake_env
    tid = kb.create_task(conn, title="rot-repro", assignee="test-worker")
    run_id = _claim_and_wake_fire(conn, tid)
    # The wake was picked up and worked long ago; the claim has expired and
    # no heartbeat ever landed (the pre-fix behaviour for env-less workers).
    conn.execute(
        "UPDATE task_events SET created_at = ? WHERE task_id = ? AND kind = 'wake_fired'",
        (int(time.time()) - 2 * 60 * 60, tid),
    )
    _expire_claim(conn, tid)

    # Pre-fix: this exact state IS reclaimable — reclaim-on-death must stay.
    kb.release_stale_claims(conn)
    assert kb.get_task(conn, tid).status == "ready"

    # Reset to running (re-claim) and simulate the FIXED runtime: the woken
    # session is alive and ticking _touch_activity with no env, only the
    # session binding. The gate now heartbeats, so the claim survives.
    kb.reclaim_task(conn, tid, reason="retest", signal_fn=lambda *_: None)
    kb.claim_task(conn, tid)
    run_id2 = conn.execute(
        "SELECT current_run_id FROM tasks WHERE id = ?", (tid,)
    ).fetchone()[0]
    assert int(run_id2) != int(run_id)
    with kb.write_txn(conn):
        kb._append_event(
            conn, tid, "wake_fired", {"target": "x", "run_id": run_id2},
            run_id=run_id2,
        )
    conn.execute(
        "UPDATE task_events SET created_at = ? WHERE task_id = ? AND kind = 'wake_fired' AND run_id = ?",
        (int(time.time()) - 2 * 60 * 60, tid, run_id2),
    )
    _expire_claim(conn, tid)

    monkeypatch.setenv("HERMES_SESSION_ID", "sess-rot-1")
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    # Bind via the same resolution _session_bound_task_id reads: the default
    # SessionDB under this test's HERMES_HOME (in production the woken worker
    # process runs under the assignee profile, so default == profile state.db).
    import hermes_state

    state = hermes_state.SessionDB()
    state.set_session_task_id("sess-rot-1", tid)
    state.close()

    # Reset the per-process caches so the gate resolves fresh.
    monkeypatch.setattr(kt, "_bound_task_id_resolved", False)
    monkeypatch.setattr(kt, "_bound_task_id_cache", None)
    monkeypatch.setattr(kt, "_auto_heartbeat_last_attempt", 0.0)
    monkeypatch.setattr(kt, "_comment_poll_last_attempt", 0.0)

    # The gate-level check run_agent now performs must open for this worker.
    assert kt._worker_scope_task_id() == tid

    # And the full bridge fires: heartbeat lands on the task.
    assert kt.heartbeat_current_worker_from_env() is True
    row = conn.execute(
        "SELECT last_heartbeat_at FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert row[0] is not None, "gate must heartbeat binding-scoped workers"

    # Post-fix: the same expired claim is now held by a live (heartbeating)
    # wake worker — the boot tick extends instead of reclaiming.
    kb.release_stale_claims(conn)
    assert kb.get_task(conn, tid).status == "running", (
        "a heartbeating wake worker must never be reclaimed at boot"
    )


def test_runtime_gate_stays_closed_without_binding(wake_env, monkeypatch):
    """No env and no binding -> the gate must NOT open (orchestrators)."""
    from tools import kanban_tools as kt

    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    monkeypatch.setattr(kt, "_bound_task_id_resolved", False)
    monkeypatch.setattr(kt, "_bound_task_id_cache", None)

    assert kt._worker_scope_task_id() is None
    assert kt.heartbeat_current_worker_from_env() is False


# ---------------------------------------------------------------------------
# t_6750fa2f — the boot tick reconciles but never launches agents
# ---------------------------------------------------------------------------

def test_reconcile_only_tick_never_spawns_and_still_reclaims(
    wake_env, monkeypatch
):
    """Gateway boot pass (kanban_startup_sync -> kick_dispatch) must reclaim
    stale claims WITHOUT claiming/spawning ready tasks (Evan: a gateway
    restart must not launch agents, t_6750fa2f / comment 3312)."""
    from hermes_cli import kanban_db as kb

    conn, _, _ = wake_env
    spawned: list[str] = []

    def recording_spawn(task, workspace, *, board=None):
        spawned.append(task.id)
        return None

    # Two ready tasks + one stale wake claim on the same board.
    ready_a = kb.create_task(conn, title="ready-a", assignee="test-worker")
    ready_b = kb.create_task(conn, title="ready-b", assignee="test-worker")
    rotting = kb.create_task(conn, title="rotting-wake", assignee="test-worker")
    _claim_and_wake_fire(conn, rotting)
    conn.execute(
        "UPDATE task_events SET created_at = ? WHERE task_id = ? AND kind = 'wake_fired'",
        (int(time.time()) - 2 * 60 * 60, rotting),
    )
    _expire_claim(conn, rotting)

    result = kb.dispatch_once(
        conn, spawn_fn=recording_spawn, reconcile_only=True,
    )

    # No agent was launched.
    assert spawned == [], "reconcile-only boot tick must never spawn"
    assert ready_a not in result.spawned and ready_b not in result.spawned

    # The stale wake claim WAS reconciled back to ready (state is honest).
    assert kb.get_task(conn, rotting).status == "ready"

    # The ready tasks remain ready, unclaimed — waiting for an event tick.
    assert kb.get_task(conn, ready_a).status == "ready"
    assert kb.get_task(conn, ready_b).status == "ready"
    assert conn.execute(
        "SELECT claim_lock FROM tasks WHERE id = ?", (ready_a,)
    ).fetchone()[0] is None

    # And the normal (event-time) tick still spawns them — reconcile_only
    # changed only the boot pass, not the dispatcher. Both tasks share one
    # assignee, so the same-assignee single-flight backstop (Evan
    # 2026-11-18) spawns exactly one per tick; the other follows on the
    # next tick. The point here is: the normal tick DOES spawn, the boot
    # tick did not.
    before = len(spawned)
    result2 = kb.dispatch_once(conn, spawn_fn=recording_spawn)
    assert len(spawned) == before + 1, "event-time tick must spawn normally"
    assert result2.skipped_same_assignee, (
        "second same-assignee task deferred by the single-flight backstop"
    )
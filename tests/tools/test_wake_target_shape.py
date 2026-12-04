"""RC6 — dispatcher wake shape: session origins must wake the CHAT.

t_ce9ae675 (LIVE): a session-origin card's wake was addressed
``gopher:cli:<sid>`` — which does NOT inject into the named session; the copy
posts to the profile's HOME session (send_cmd._wake_copy_target). Gopher's
home session (2d4caf) was stale; he worked in 450e6ab9 — the wake was
invisible and he hand-dug the ask id from the DB. The proven shape is the
CHAT target (t_de2a9b4a row 505784: a user turn in the gateway's ACTIVE
session). These tests pin the shape selection in ``wake_target_for``.
"""

import sqlite3

import pytest

from hermes_cli import kanban_db


@pytest.fixture()
def profile_home(tmp_path, monkeypatch):
    """A temp profile home whose state.db carries the session rows."""
    db_path = tmp_path / "state.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE sessions ("
        "id TEXT PRIMARY KEY, session_key TEXT, chat_id TEXT,"
        "thread_id TEXT, ended_at REAL, started_at REAL)"
    )
    conn.execute(
        "INSERT INTO sessions VALUES (?,?,?,?,?,?)",
        ("sess-live", "agent:gopher:telegram:dm:8900123006", "8900123006", "", None, 2.0),
    )
    conn.execute(
        "INSERT INTO sessions VALUES (?,?,?,?,?,?)",
        ("sess-dead", "agent:gopher:telegram:dm:8900123006", "8900123006", "", 1.0, 1.0),
    )
    conn.execute(
        "INSERT INTO sessions VALUES (?,?,?,?,?,?)",
        ("sess-chatless", "gopher", None, "", None, 1.5),
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda _p: tmp_path)
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    return tmp_path


def _conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE task_comments (task_id TEXT, body TEXT)")
    return conn


def _origin(monkeypatch, *, platform, chat_id, profile="gopher"):
    monkeypatch.setattr(
        kanban_db,
        "get_origin_routing",
        lambda _c, _t: {
            "platform": platform,
            "chat_id": chat_id,
            "thread_id": "",
            "chat_type": "",
            "profile": profile,
        },
    )


def test_session_origin_with_chat_wakes_the_chat(profile_home, monkeypatch):
    """The t_ce9ae675 regression: no ``:cli:`` shape for a chat-backed session."""
    _origin(monkeypatch, platform="session", chat_id="sess-live")
    target = kanban_db.wake_target_for(_conn(), "t_ce9ae675", "gopher")
    assert target == "gopher:telegram:8900123006"
    assert ":cli:" not in target


def test_session_origin_chatless_keeps_cli_shape(profile_home, monkeypatch):
    _origin(monkeypatch, platform="session", chat_id="sess-chatless")
    target = kanban_db.wake_target_for(_conn(), "t_x", "gopher")
    assert target == "gopher:cli:sess-chatless"


def test_session_origin_self_echo_falls_back_to_bare(profile_home, monkeypatch):
    """Waking the acting session is a self-echo — bare profile fallback."""
    from gateway.session_context import clear_session_vars, set_session_vars

    monkeypatch.setenv("HERMES_SESSION_ID", "sess-live")
    _origin(monkeypatch, platform="session", chat_id="sess-live")
    # Bind the acting identity through the REAL session context. The
    # ContextVars are gateway-authoritative once any host has bound a session
    # in this process (monotonic engagement latch — deliberately ignores the
    # os.environ mirror to stop stale-env leaks). An env-only monkeypatch is
    # therefore ignored after cron/dispatch/gateway tests have bound sessions,
    # which made this test order-dependent: red in full-suite runs, green in
    # isolation (2026-12-01). Bind explicitly; run green either way.
    tokens = set_session_vars(session_id="sess-live")
    try:
        target = kanban_db.wake_target_for(_conn(), "t_x", "gopher")
    finally:
        clear_session_vars(tokens)
    assert target == "gopher"


def test_telegram_origin_shape_unchanged(profile_home, monkeypatch):
    """The proven t_de2a9b4a shape (row 505784) stays exactly as-is."""
    _origin(monkeypatch, platform="telegram", chat_id="8900123006")
    target = kanban_db.wake_target_for(_conn(), "t_de2a9b4a", "gopher")
    assert target == "gopher:telegram:8900123006"


def test_dead_session_rolls_forward_to_live_chat(profile_home, monkeypatch):
    """A stale captured id resolves to its chat's live session, then the chat."""
    _origin(monkeypatch, platform="session", chat_id="sess-dead")
    target = kanban_db.wake_target_for(_conn(), "t_x", "gopher")
    assert target == "gopher:telegram:8900123006"


# --- worker direction (t_1098032b, 2026-11-10) ---------------------------
# Gopher's review response to a tool_limit_hit ask was addressed to the
# BARE profile (home channel) and never reached Ornith's worker session:
# the plan worker's wiring lives in execution_bindings (profile+task ->
# root_session_id), not sessions.task_id, so the worker branch had no data
# and fell through to the home-channel fallback. The wake must resolve the
# worker's BOUND session and roll up to its CHAT — the shape proven to
# inject as a real user turn.


def _conn_with_bindings():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE task_comments (task_id TEXT, body TEXT)")
    conn.execute(
        "CREATE TABLE execution_bindings (profile TEXT, root_session_id TEXT,"
        " task_id TEXT, revision INTEGER, bound_at INTEGER, updated_at INTEGER)"
    )
    return conn


def _bind(conn, profile, root, task, revision=1):
    conn.execute(
        "INSERT INTO execution_bindings VALUES (?,?,?,?,?,?)",
        (profile, root, task, revision, 1, revision),
    )
    conn.commit()


def test_worker_binding_wakes_the_chat_not_the_home_channel(
    profile_home, monkeypatch
):
    """The t_1098032b regression: the review-response wake must land in the
    worker's working session via its CHAT, never the bare home channel."""
    _origin(monkeypatch, platform="telegram", chat_id="8900123006", profile="gopher")
    conn = _conn_with_bindings()
    _bind(conn, "ornith", "sess-live", "t_1098032b", revision=2)
    target = kanban_db.wake_target_for(conn, "t_1098032b", "ornith")
    assert target == "ornith:telegram:8900123006"
    assert ":cli:" not in target


def test_worker_binding_dead_root_rolls_forward_to_live_chat(
    profile_home, monkeypatch
):
    """A stale binding root rolls forward to its chat's live session."""
    _origin(monkeypatch, platform="telegram", chat_id="8900123006", profile="gopher")
    conn = _conn_with_bindings()
    _bind(conn, "ornith", "sess-dead", "t_1098032b", revision=3)
    target = kanban_db.wake_target_for(conn, "t_1098032b", "ornith")
    assert target == "ornith:telegram:8900123006"


def test_worker_binding_chatless_keeps_cli_notice_shape(profile_home, monkeypatch):
    """A genuinely chatless live worker session keeps the ``:cli:`` notice."""
    _origin(monkeypatch, platform="telegram", chat_id="8900123006", profile="gopher")
    conn = _conn_with_bindings()
    _bind(conn, "ornith", "sess-chatless", "t_1098032b")
    target = kanban_db.wake_target_for(conn, "t_1098032b", "ornith")
    assert target == "ornith:cli:sess-chatless"


def test_worker_binding_unresolvable_falls_back_to_origin_chat(profile_home, monkeypatch):
    """A dead/unresolvable binding root must not strand the wake in the DM:
    the origin routing row is the source of truth pre-binding (t_51ed704e)."""
    _origin(monkeypatch, platform="telegram", chat_id="8900123006", profile="gopher")
    conn = _conn_with_bindings()
    _bind(conn, "ornith", "no-such-session", "t_1098032b")
    target = kanban_db.wake_target_for(conn, "t_1098032b", "ornith")
    assert target == "ornith:telegram:8900123006"


def test_worker_without_any_binding_shared_topic_wakes_the_topic(profile_home, monkeypatch):
    """t_51ed704e regression: a shared-topic origin with no binding and no
    live worker session must wake the TOPIC — never the bare-profile DM.
    The worker's `plan continue` then runs in the topic and the plan binds
    to the topic lineage by construction."""
    _origin(
        monkeypatch,
        platform="telegram",
        chat_id="-1004406953125",
        profile="zephyr",
    )
    target = kanban_db.wake_target_for(_conn_with_bindings(), "t_6fc6c9e0", "neo")
    assert target == "neo:telegram:-1004406953125"


def test_worker_without_any_binding_shared_topic_keeps_thread(profile_home, monkeypatch):
    _origin(
        monkeypatch,
        platform="telegram",
        chat_id="-1004406953125",
        profile="zephyr",
    )
    monkeypatch.setattr(
        kanban_db,
        "get_origin_routing",
        lambda _c, _t: {
            "platform": "telegram",
            "chat_id": "-1004406953125",
            "thread_id": "6",
            "chat_type": "group",
            "profile": "zephyr",
        },
    )
    target = kanban_db.wake_target_for(_conn_with_bindings(), "t_6fc6c9e0", "neo")
    assert target == "neo:telegram:-1004406953125:6"


def test_worker_without_any_binding_chatless_origin_keeps_bare(profile_home, monkeypatch):
    """Chatless origins (session/CLI/cron/missing) still fall back to the
    bare profile — the only surviving home/DM fallback."""
    _origin(monkeypatch, platform="session", chat_id="sess-live", profile="zephyr")
    target = kanban_db.wake_target_for(_conn_with_bindings(), "t_x", "neo")
    assert target == "neo"


def test_worker_without_any_binding_private_dm_origin_keeps_bare(profile_home, monkeypatch):
    """A private-DM origin is not a SHARED chat — bare-profile fallback
    survives (spec: shared = platform + chat_id + not a private DM)."""
    monkeypatch.setattr(
        kanban_db,
        "get_origin_routing",
        lambda _c, _t: {
            "platform": "telegram",
            "chat_id": "8900123006",
            "thread_id": "",
            "chat_type": "private",
            "profile": "zephyr",
        },
    )
    target = kanban_db.wake_target_for(_conn_with_bindings(), "t_x", "neo")
    assert target == "neo"


def test_worker_without_any_binding_missing_origin_keeps_bare(profile_home, monkeypatch):
    monkeypatch.setattr(kanban_db, "get_origin_routing", lambda _c, _t: None)
    target = kanban_db.wake_target_for(_conn_with_bindings(), "t_x", "neo")
    assert target == "neo"


def test_worker_binding_missing_table_degrades_to_origin_chat(profile_home, monkeypatch):
    """t_853aa789 tolerance: a schema without execution_bindings must not
    raise out of wake resolution — and a chat origin still wins over the
    bare-profile fallback (t_51ed704e)."""
    _origin(monkeypatch, platform="telegram", chat_id="8900123006", profile="gopher")
    target = kanban_db.wake_target_for(_conn(), "t_1098032b", "ornith")
    assert target == "ornith:telegram:8900123006"

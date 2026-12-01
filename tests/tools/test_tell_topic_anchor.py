"""Topic anchoring for the agent-to-agent tell tool (Evan 2026-12-01).

"Fix 'tell' command so when it originates from a topic, it stays in the
topic rather than routing to DMs."

A tell sent from a session bound to a shared chat (group / supergroup /
channel) or a topic thread must wake the target profile in that same
chat/thread; private-DM and chatless origins keep the bare-profile home
wake. The anchor form (session_id == sender's own) anchors too; an
explicit target session id still wins.
"""

import sqlite3

import pytest

from tools import tell_tool


def _completed():
    """A `hermes send` CompletedProcess with a CONFIRMED wake (new contract)."""
    import subprocess

    return subprocess.CompletedProcess(
        args=["hermes", "send"],
        returncode=0,
        stdout='{"success": true, "status": "spawned", "note": "wake spawned"}',
        stderr="",
    )


def _origin_session_home(
    monkeypatch,
    tmp_path,
    *,
    profile="wintermute",
    session_id="20261201_000000_topicsess",
    session_key=None,
    chat_id="",
    chat_type="",
    thread_id="",
):
    """A tmp origin profile home whose state.db holds the SENDER's session."""
    import hermes_cli.profiles
    from hermes_state import SessionDB

    home = tmp_path / profile
    home.mkdir(exist_ok=True)
    session_db = SessionDB(db_path=home / "state.db")
    session_db.create_session(session_id=session_id, source="telegram")
    session_db.close()
    if session_key is not None:
        conn = sqlite3.connect(str(home / "state.db"))
        conn.execute(
            "UPDATE sessions SET session_key=?, chat_id=?, chat_type=?, thread_id=? "
            "WHERE id=?",
            (session_key, chat_id, chat_type, thread_id, session_id),
        )
        conn.commit()
        conn.close()
    monkeypatch.setattr(
        hermes_cli.profiles, "get_profile_dir", lambda _name: home
    )
    monkeypatch.setattr(
        hermes_cli.profiles, "get_active_profile_name", lambda: profile
    )
    monkeypatch.setenv("USERNAME", profile)
    monkeypatch.setenv("HERMES_SESSION_PROFILE", profile)
    monkeypatch.setenv("HERMES_SESSION_ID", session_id)
    return home


def _capture_send(monkeypatch):
    """Capture the `hermes send` argv and return the capture list."""
    captured = []

    def fake_run(cmd, *a, **kw):
        captured.append(list(cmd))
        return _completed()

    import subprocess

    monkeypatch.setattr(subprocess, "run", fake_run)
    return captured


def test_tell_from_topic_stays_in_topic(monkeypatch, tmp_path):
    home = _origin_session_home(
        monkeypatch,
        tmp_path,
        session_key="agent:wintermute:telegram:supergroup:-1004406953125:4",
        chat_id="-1004406953125",
        chat_type="supergroup",
        thread_id="4",
    )
    assert home.exists()
    captured = _capture_send(monkeypatch)

    result = tell_tool.tell_tool(
        agent="neo",
        message="slice check",
        echo_callback=lambda _s: None,
        origin_session_id="20261201_000000_topicsess",
    )

    assert '"delivered": true' in result
    assert captured, "hermes send was not invoked"
    argv = captured[0]
    assert argv[:3] == ["hermes", "send", "-t"]
    assert argv[3] == "neo:telegram:-1004406953125:4"


def test_tell_from_threadless_group_stays_in_group(monkeypatch, tmp_path):
    _origin_session_home(
        monkeypatch,
        tmp_path,
        session_key="agent:wintermute:telegram:group:-100999888",
        chat_id="-100999888",
        chat_type="group",
        thread_id="",
    )
    captured = _capture_send(monkeypatch)

    tell_tool.tell_tool(
        agent="neo",
        message="group check",
        echo_callback=lambda _s: None,
        origin_session_id="20261201_000000_topicsess",
    )

    assert captured[0][3] == "neo:telegram:-100999888"


def test_tell_from_private_dm_keeps_home_wake(monkeypatch, tmp_path):
    _origin_session_home(
        monkeypatch,
        tmp_path,
        session_key="agent:wintermute:telegram:private:8923092179",
        chat_id="8923092179",
        chat_type="private",
        thread_id="",
    )
    captured = _capture_send(monkeypatch)

    tell_tool.tell_tool(
        agent="neo",
        message="dm check",
        echo_callback=lambda _s: None,
        origin_session_id="20261201_000000_topicsess",
    )

    # Private origin: NO hijack of the DM chat — bare profile home wake.
    assert captured[0][3] == "neo"


def test_tell_without_resolvable_origin_keeps_home_wake(monkeypatch, tmp_path):
    _origin_session_home(
        monkeypatch,
        tmp_path,
        session_id="20261201_000000_ghost",
        session_key="cli:20261201_000000_ghost",
    )
    captured = _capture_send(monkeypatch)

    tell_tool.tell_tool(
        agent="neo",
        message="ghost check",
        echo_callback=lambda _s: None,
        origin_session_id="20261201_000000_ghost",
    )

    # Session row exists but carries no chat binding (chatless/cli shape):
    # bare profile home wake, never a fabricated chat.
    assert captured[0][3] == "neo"


def test_tell_anchor_form_stays_in_topic(monkeypatch, tmp_path):
    _origin_session_home(
        monkeypatch,
        tmp_path,
        session_key="agent:wintermute:telegram:supergroup:-1004406953125:4",
        chat_id="-1004406953125",
        chat_type="supergroup",
        thread_id="4",
    )
    captured = _capture_send(monkeypatch)

    tell_tool.tell_tool(
        agent="neo",
        message="anchor form check",
        echo_callback=lambda _s: None,
        session_id="20261201_000000_topicsess",  # sender's OWN id == anchor
        origin_session_id="20261201_000000_topicsess",
    )

    assert captured[0][3] == "neo:telegram:-1004406953125:4"

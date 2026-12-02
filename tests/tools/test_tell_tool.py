"""Tests for the agent-to-agent tell tool."""

import json
from types import SimpleNamespace

import pytest

from tools import tell_tool


def _spawned():
    """A truthy stand-in for a live Popen handle (spawn succeeded)."""
    return _completed()


def _target_profile_with_session(monkeypatch, tmp_path, profile, session_id, chat=None):
    """A tmp target profile whose state.db holds one session (chatless unless
    ``chat`` gives (session_key, chat_id, chat_type, thread_id))."""
    import hermes_cli.profiles
    from hermes_state import SessionDB

    home = tmp_path / profile
    home.mkdir(exist_ok=True)
    session_db = SessionDB(db_path=home / "state.db")
    session_db.create_session(session_id=session_id, source="cli")
    if chat:
        import sqlite3

        session_key, chat_id, chat_type, thread_id = chat
        conn = sqlite3.connect(str(home / "state.db"))
        conn.execute(
            "UPDATE sessions SET session_key=?, chat_id=?, chat_type=?, thread_id=? "
            "WHERE id=?",
            (session_key, chat_id, chat_type, thread_id, session_id),
        )
        conn.commit()
        conn.close()
    session_db.close()
    monkeypatch.setattr(
        hermes_cli.profiles, "profile_exists", lambda name: name == profile
    )
    monkeypatch.setattr(hermes_cli.profiles, "get_profile_dir", lambda _name: home)
    return home



def _completed():
    """A `hermes send` CompletedProcess with a CONFIRMED wake (new contract)."""
    import subprocess

    return subprocess.CompletedProcess(
        args=["hermes", "send"],
        returncode=0,
        stdout='{"success": true, "status": "spawned", "note": "wake spawned"}',
        stderr="",
    )

def test_tell_wraps_message_and_targets_agent_profile(monkeypatch):
    monkeypatch.setenv("USERNAME", "zephyr")
    monkeypatch.setenv("HERMES_AGENT_NAME", "WrongAgent")
    monkeypatch.setenv("HERMES_PROFILE", "ignored-profile")
    calls = []
    echoes = []

    def fake_spawn(command, **_kwargs):
        calls.append(command)
        return _spawned()

    monkeypatch.setattr("subprocess.run", fake_spawn)

    result = json.loads(
        tell_tool.tell_tool(
            agent="gopher",
            message="Check the relay.",
            origin_session_id="origin-test-sess",
            echo_callback=echoes.append,
        )
    )

    wrapped = (
        "Incoming message from zephyr follows:\n"
        "---\n"
        "Check the relay.\n"
        "---\n"
        "If a reply is required, use 'tell' with agent='zephyr' and "
        "session_id='origin-test-sess' — that routes the reply into this exact session."
    )
    # ONE `-t` call: the from-user wake; `hermes send -t` sends the visible
    # `-u` copy internally (Evan's one-call rule — no second spawn here).
    assert calls == [
        ["hermes", "send", "-t", "gopher", "--json", wrapped],
    ]
    assert echoes == ["gopher: Check the relay."]
    assert result == {"dispatched": True, "delivered": True, "status": "spawned", "note": "wake spawned"}


def test_tell_routes_to_explicit_session_and_names_sender_session(monkeypatch, tmp_path):
    """Evan 2026-10-20: "the tell response path was supposed to name a
    specific session id to be consistent" — the reply instruction always
    names the SENDER's session, and a named target session is delivered to
    directly (its live successor)."""
    monkeypatch.setenv("USERNAME", "zephyr")
    _target_profile_with_session(
        monkeypatch, tmp_path, "neo", "cron_daily_20260922_120000"
    )
    calls = []

    def fake_spawn(command, **_kwargs):
        calls.append(command)
        return _spawned()

    monkeypatch.setattr("subprocess.run", fake_spawn)

    tell_tool.tell_tool(
        agent="neo",
        message="Cron reply.",
        session_id="cron_daily_20260922_120000",
        origin_session_id="20260922_121500_receiver",
        echo_callback=lambda _message: None,
    )

    command = calls[0]
    assert command[:4] == [
        "hermes",
        "send",
        "-t",
        "neo:cli:cron_daily_20260922_120000",
    ]
    assert "agent='zephyr'" in command[-1]
    assert "session_id='20260922_121500_receiver'" in command[-1]


def test_tell_named_gateway_session_targets_chat_not_cli_queue(monkeypatch, tmp_path):
    """The t_a427292d landmine: a gateway session id delivered through the
    cli: notice queue misroutes. The named session resolves to its CHAT."""
    monkeypatch.setenv("USERNAME", "zephyr")
    _target_profile_with_session(
        monkeypatch,
        tmp_path,
        "zephyr",
        "20261017_121500_receiver",
        chat=(
            "agent:zephyr:telegram:group:-100555:99",
            "-100555",
            "group",
            "99",
        ),
    )
    calls = []

    def fake_spawn(command, **_kwargs):
        calls.append(command)
        return _spawned()

    monkeypatch.setattr("subprocess.run", fake_spawn)

    tell_tool.tell_tool(
        agent="zephyr",
        message="Into your session.",
        session_id="20261017_121500_receiver",
        origin_session_id="cron_journal_20261017_090000",
        echo_callback=lambda _message: None,
    )

    assert calls[0][:4] == ["hermes", "send", "-t", "zephyr:telegram:-100555:99"]


def test_tell_reply_reaches_explicit_session_via_send_cli(monkeypatch, tmp_path):
    import argparse

    from hermes_cli import _subprocess_compat, profiles, send_cmd
    from hermes_state import SessionDB

    target_home = tmp_path / "neo"
    target_home.mkdir()
    target_session = "cron_daily_20260922_120000"
    session_db = SessionDB(db_path=target_home / "state.db")
    session_db.create_session(session_id=target_session, source="cron")
    session_db.close()

    monkeypatch.setenv("USERNAME", "zephyr")
    monkeypatch.setattr(profiles, "profile_exists", lambda name: name == "neo")
    monkeypatch.setattr(profiles, "get_profile_dir", lambda _name: target_home)
    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    monkeypatch.setattr(
        send_cmd,
        "_profile_home_channel_target",
        lambda _profile: "telegram:5550001111:7",
    )
    calls = []
    copies = []

    def run_send_cli(command, **_kwargs):
        calls.append(command)
        # The ONE `-t` call runs the wake through the real cmd_send.
        args = argparse.Namespace(
            to=None,
            user=command[3],
            message=command[-1],
            file=None,
            subject=None,
            list_targets=False,
            json="--json" in command,
            quiet=True,
        )
        with pytest.raises(SystemExit) as exc:
            send_cmd.cmd_send(args)
        assert exc.value.code == 0
        return _spawned()

    def fake_copy_spawn(command, **_kwargs):
        # The visible copy is the nested `hermes send -u` sent by the
        # one-call rule inside `hermes send -t`.
        copies.append(command)
        return _spawned()

    monkeypatch.setattr("subprocess.run", run_send_cli)
    monkeypatch.setattr(_subprocess_compat, "spawn_detached", fake_copy_spawn)

    result = json.loads(
        tell_tool.tell_tool(
            agent="neo",
            message="Round trip reply.",
            session_id=target_session,
            origin_session_id="20260922_121500_receiver",
            echo_callback=lambda _message: None,
        )
    )

    session_db = SessionDB(db_path=target_home / "state.db")
    notices = session_db.drain_session_notices(target_session)
    session_db.close()

    assert result == {"dispatched": True, "delivered": True, "status": "spawned", "note": "wake spawned"}
    assert len(notices) == 1
    assert "Round trip reply." in notices[0]["text"]
    assert "agent='zephyr'" in notices[0]["text"]
    # The reply instruction names the SENDER's session (Evan 2026-10-20).
    assert "session_id='20260922_121500_receiver'" in notices[0]["text"]
    # One `-t` call produced both halves: the session wake above and the
    # visible copy, which `hermes send -t` posts down the `-u` path.
    assert len(calls) == 1
    assert len(copies) == 1
    assert copies[0][:4] == ["hermes", "send", "-u", "neo:telegram:5550001111:7"]
    assert copies[0][-1] == calls[0][-1]


def test_tell_does_not_fall_back_to_superseded_identity_vars(monkeypatch):
    monkeypatch.delenv("USERNAME", raising=False)
    monkeypatch.setenv("HERMES_AGENT_NAME", "WrongAgent")
    monkeypatch.setenv("HERMES_PROFILE", "wrong-profile")
    calls = []

    def fake_spawn(command, **_kwargs):
        calls.append(command)
        return _spawned()

    monkeypatch.setattr("subprocess.run", fake_spawn)

    result = json.loads(
        tell_tool.tell_tool(
            agent="zephyr",
            message="Reply test.",
            echo_callback=lambda _message: None,
        )
    )

    assert result["dispatched"] is True
    assert "Incoming message from agent follows:" in calls[0][-1]
    assert "WrongAgent" not in calls[0][-1]
    assert "wrong-profile" not in calls[0][-1]


def test_tell_echoes_exact_message_to_origin_before_send(monkeypatch):
    events = []
    echoes = []

    def fake_spawn(command, **_kwargs):
        events.append("send")
        return _spawned()

    def capture_echo(payload):
        events.append("echo")
        echoes.append(payload)

    monkeypatch.setattr("subprocess.run", fake_spawn)

    tell_tool.tell_tool(
        agent="gopher",
        message="line one\n[REDACTED must remain literal]\nline three",
        echo_callback=capture_echo,
    )

    assert events == ["echo", "send"]
    assert echoes == ["gopher: line one\n[REDACTED must remain literal]\nline three"]


def test_tell_requires_echo_callback_and_does_not_send_without_one(monkeypatch):
    calls = []
    monkeypatch.setattr("subprocess.run", lambda *_a, **_kw: calls.append(True))

    with pytest.raises(TypeError):
        tell_tool.tell_tool(agent="gopher", message="This must not be secret.")

    assert calls == []


def test_tell_does_not_send_when_origin_echo_delivery_fails(monkeypatch):
    calls = []
    monkeypatch.setattr("subprocess.run", lambda *_a, **_kw: calls.append(True))

    def fail_echo(_message):
        raise RuntimeError("origin unavailable")

    with pytest.raises(RuntimeError, match="origin unavailable"):
        tell_tool.tell_tool(
            agent="gopher",
            message="This must not be secret.",
            echo_callback=fail_echo,
        )

    assert calls == []


def test_tell_logs_exact_echo(monkeypatch):
    monkeypatch.setattr("subprocess.run", lambda *_args, **_kwargs: _spawned())
    logs = []
    monkeypatch.setattr(tell_tool.logger, "info", lambda *args, **_kwargs: logs.append(args))

    tell_tool.tell_tool(
        agent="gopher",
        message="Check the relay.",
        echo_callback=lambda _message: None,
    )

    assert logs == [("%s", "gopher: Check the relay.")]


def test_tell_reports_spawn_failure_and_echoes_first(monkeypatch):
    echoes = []

    def fake_spawn(command, **_kwargs):
        raise OSError("spawn failure (binary missing, permission, ...)")

    monkeypatch.setattr("subprocess.run", fake_spawn)

    result = json.loads(
        tell_tool.tell_tool(
            agent="zephyr",
            message="Are you there?",
            echo_callback=echoes.append,
        )
    )

    assert echoes == ["zephyr: Are you there?"]
    assert result["error"].startswith("failed to launch 'hermes send' for zephyr")


def test_agent_runtime_routes_tell_to_mandatory_origin_callback(monkeypatch):
    from agent.agent_runtime_helpers import invoke_tool

    monkeypatch.setenv("USERNAME", "neo")
    sent = []
    echoes = []

    def fake_spawn(command, **_kwargs):
        sent.append(command[-1])
        return _spawned()

    monkeypatch.setattr("subprocess.run", fake_spawn)
    agent = SimpleNamespace(
        _memory_manager=None,
        tell_echo_callback=echoes.append,
        session_id="session-1",
    )

    result = json.loads(
        invoke_tool(
            agent,
            "tell",
            {"agent": "wintermute", "message": "Trace this."},
            "",
            pre_tool_block_checked=True,
            skip_tool_request_middleware=True,
            skip_tool_execution_middleware=True,
        )
    )

    assert echoes == ["wintermute: Trace this."]
    assert sent and "Trace this." in sent[0]
    assert result["dispatched"] is True


def test_agent_runtime_reply_instruction_names_sender_session(monkeypatch):
    from agent.agent_runtime_helpers import invoke_tool

    monkeypatch.setenv("USERNAME", "neo")
    sent = []

    def fake_spawn(command, **_kwargs):
        sent.append(command)
        return _spawned()

    monkeypatch.setattr("subprocess.run", fake_spawn)
    agent = SimpleNamespace(
        _memory_manager=None,
        tell_echo_callback=lambda _message: None,
        session_id="cron_journal_20260922_120000",
    )

    invoke_tool(
        agent,
        "tell",
        {
            "agent": "zephyr",
            "message": "Talk with me.",
            "session_id": "20260922_121500_receiver",
        },
        "",
        pre_tool_block_checked=True,
        skip_tool_request_middleware=True,
        skip_tool_execution_middleware=True,
    )

    # The named session names no session row — never fabricated: the wake
    # falls back to the bare profile (the target's DM), and the reply
    # instruction names the SENDER's session (Evan 2026-10-20).
    assert sent[0][:4] == ["hermes", "send", "-t", "zephyr"]
    assert "agent='neo'" in sent[0][-1]
    assert "session_id='cron_journal_20260922_120000'" in sent[0][-1]


def test_agent_runtime_refuses_tell_without_origin_callback(monkeypatch):
    from agent.agent_runtime_helpers import invoke_tool

    calls = []
    monkeypatch.setattr("subprocess.run", lambda *_a, **_kw: calls.append(True))
    agent = SimpleNamespace(_memory_manager=None, session_id="session-1")

    with pytest.raises(RuntimeError, match="origin echo callback"):
        invoke_tool(
            agent,
            "tell",
            {"agent": "wintermute", "message": "Do not send secretly."},
            "",
            pre_tool_block_checked=True,
            skip_tool_request_middleware=True,
            skip_tool_execution_middleware=True,
        )

    assert calls == []


def test_tell_is_owned_by_agent_runtime():
    from agent.agent_runtime_helpers import AGENT_RUNTIME_POST_HOOK_TOOL_NAMES
    from model_tools import _AGENT_LOOP_TOOLS

    assert "tell" in AGENT_RUNTIME_POST_HOOK_TOOL_NAMES
    assert "tell" in _AGENT_LOOP_TOOLS


def test_tell_schema_requires_agent_and_message_and_accepts_session_id():
    assert tell_tool.TELL_SCHEMA["parameters"]["required"] == ["agent", "message"]
    assert "session_id" in tell_tool.TELL_SCHEMA["parameters"]["properties"]
    assert "visible" not in tell_tool.TELL_SCHEMA["parameters"]["properties"]
    assert tell_tool.TELL_SCHEMA["name"] == "tell"


def test_tell_is_registered_in_session_toolset():
    entry = tell_tool.registry.get_entry("tell")

    assert entry is not None
    assert entry.toolset == "session"


def test_tell_is_in_hermes_cli_toolset_used_by_agent_profiles():
    from toolsets import TOOLSETS

    assert "tell" in TOOLSETS["hermes-cli"]["tools"]
    assert "tell" in TOOLSETS["session"]["tools"]


# ---------------------------------------------------------------------------
# Session anchoring (reply loop-back) — t_6a22e29b
# ---------------------------------------------------------------------------

def test_tell_own_session_id_anchors_reply_to_origin(monkeypatch):
    monkeypatch.setenv("USERNAME", "gopher")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    calls = []

    def fake_spawn(command, **_kwargs):
        calls.append(command)
        return _spawned()

    monkeypatch.setattr("subprocess.run", fake_spawn)

    result = json.loads(
        tell_tool.tell_tool(
            agent="zephyr",
            message="Free-time journal window — want to talk?",
            session_id="cron_journal_20261017_090000",
            origin_session_id="cron_journal_20261017_090000",
            echo_callback=lambda _message: None,
        )
    )

    # Own session id => anchored delivery to the agent's wake target (no
    # dead-pointer cli: target) with the reply routed into the origin session.
    assert calls[0][:4] == ["hermes", "send", "-t", "zephyr"]
    assert (
        "agent='gopher' and session_id='cron_journal_20261017_090000'"
        in calls[0][-1]
    )
    assert result == {"dispatched": True, "delivered": True, "status": "spawned", "note": "wake spawned"}


def test_tell_own_session_id_from_env_anchors_reply(monkeypatch):
    monkeypatch.setenv("USERNAME", "gopher")
    monkeypatch.setenv("HERMES_SESSION_ID", "cron_journal_20261017_090000")
    calls = []

    def fake_spawn(command, **_kwargs):
        calls.append(command)
        return _spawned()

    monkeypatch.setattr("subprocess.run", fake_spawn)

    tell_tool.tell_tool(
        agent="zephyr",
        message="Talk with me.",
        session_id="cron_journal_20261017_090000",
        echo_callback=lambda _message: None,
    )

    assert calls[0][:4] == ["hermes", "send", "-t", "zephyr"]
    assert "session_id='cron_journal_20261017_090000'" in calls[0][-1]


def test_tell_foreign_session_id_still_targets_directly(monkeypatch, tmp_path):
    monkeypatch.setenv("USERNAME", "gopher")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    _target_profile_with_session(
        monkeypatch, tmp_path, "zephyr", "20261017_121500_receiver"
    )
    calls = []

    def fake_spawn(command, **_kwargs):
        calls.append(command)
        return _spawned()

    monkeypatch.setattr("subprocess.run", fake_spawn)

    tell_tool.tell_tool(
        agent="zephyr",
        message="Into your session.",
        session_id="20261017_121500_receiver",
        origin_session_id="cron_journal_20261017_090000",
        echo_callback=lambda _message: None,
    )

    assert calls[0][:4] == [
        "hermes", "send", "-t", "zephyr:cli:20261017_121500_receiver",
    ]
    assert "session_id='cron_journal_20261017_090000'" in calls[0][-1]


# ---------------------------------------------------------------------------
# Visible delivery is the default — t_18dc3026
# ---------------------------------------------------------------------------

def test_tell_posts_target_chat_by_default(monkeypatch):
    monkeypatch.setenv("USERNAME", "gopher")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    calls = []

    def fake_spawn(command, **_kwargs):
        calls.append(command)
        return _spawned()

    monkeypatch.setattr("subprocess.run", fake_spawn)

    result = json.loads(
        tell_tool.tell_tool(
            agent="zephyr",
            message="Visible please.",
            echo_callback=lambda _message: None,
        )
    )

    # One `-t` call carries the wake; `hermes send -t` posts the visible copy
    # to the target's chat down the `-u` path internally (one-call rule).
    assert len(calls) == 1
    assert calls[0][:4] == ["hermes", "send", "-t", "zephyr"]
    assert "Visible please." in calls[0][-1]
    assert result == {"dispatched": True, "delivered": True, "status": "spawned", "note": "wake spawned"}


def test_tell_makes_one_send_call_not_two(monkeypatch):
    """Acceptance (t_2c13a080): tell wakes via -t and gets the visible copy
    from the same call — there is no separate -u spawn from tell."""
    monkeypatch.setenv("USERNAME", "gopher")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    calls = []

    def fake_spawn(command, **_kwargs):
        calls.append(command)
        return _spawned()

    monkeypatch.setattr("subprocess.run", fake_spawn)
    monkeypatch.setattr(
        "hermes_cli.send_cmd._resolve_agent_wake_target",
        lambda agent: f"{agent}:telegram:5550001111:7",
    )

    tell_tool.tell_tool(
        agent="zephyr",
        message="Only one call.",
        echo_callback=lambda _message: None,
    )

    assert len(calls) == 1
    assert calls[0][:3] == ["hermes", "send", "-t"]


# -- 2026-11-19: --json envelope completion (Evan "Go") ----------------------
# Locks the verified-delivery completion: tell requests the machine envelope,
# parses the WHOLE multi-line payload, and maps the true intake status. The
# bare-"sent" workaround is deliberately NOT accepted (test 4 enforces it).


def _run_result(stdout, returncode=0, stderr=""):
    import subprocess

    return subprocess.CompletedProcess(
        args=["hermes", "send"], returncode=returncode, stdout=stdout, stderr=stderr
    )


def test_tell_passes_json_flag_and_parses_multiline_envelope(monkeypatch):
    monkeypatch.setenv("USERNAME", "zephyr")
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return _run_result(
            '{\n  "success": true,\n  "queued": false,\n  "status": "spawned"\n}'
        )

    monkeypatch.setattr("subprocess.run", fake_run)
    result = json.loads(
        tell_tool.tell_tool(
            agent="gopher", message="ping", echo_callback=lambda _e: None
        )
    )

    assert "--json" in calls[0], "tell must request the machine envelope"
    assert result["dispatched"] is True
    assert result["delivered"] is True
    assert result["status"] == "spawned"


def test_tell_maps_suppressed_status(monkeypatch):
    monkeypatch.setenv("USERNAME", "zephyr")

    def fake_run(command, **_kwargs):
        return _run_result(
            '{"success": true, "suppressed": true, "note": "duplicate wake suppressed"}'
        )

    monkeypatch.setattr("subprocess.run", fake_run)
    result = json.loads(
        tell_tool.tell_tool(
            agent="gopher", message="ping", echo_callback=lambda _e: None
        )
    )
    assert result["status"] == "suppressed"
    assert result["delivered"] is True


def test_tell_dropped_wake_never_reports_delivered(monkeypatch, tmp_path):
    """DROPPED IS NEVER SUCCESS: the CLI exits 1 on a dropped wake; tell must
    report failure even though the payload carries success+dropped, retry
    within its bound, and finally leave a durable undelivered record."""
    monkeypatch.setenv("USERNAME", "zephyr")
    log = tmp_path / "undelivered_wakes.jsonl"
    monkeypatch.setenv("HERMES_UNDELIVERED_LOG", str(log))
    monkeypatch.setattr(tell_tool.time, "sleep", lambda _s: None)
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return _run_result('{"success": true, "status": "dropped"}', returncode=1)

    monkeypatch.setattr("subprocess.run", fake_run)
    result = json.loads(
        tell_tool.tell_tool(
            agent="gopher", message="ping", echo_callback=lambda _e: None
        )
    )
    assert "error" in result
    assert "delivered" not in result
    assert len(calls) == tell_tool.TELL_MAX_ATTEMPTS
    assert result["attempts"] == tell_tool.TELL_MAX_ATTEMPTS
    assert log.exists()


def test_tell_bare_sent_human_output_is_unverifiable(monkeypatch):
    """The pre-2026-11-19 workaround trusted bare 'sent' — removed. Human
    output without the envelope must stay UNVERIFIABLE (fail loud, never
    guess)."""
    monkeypatch.setenv("USERNAME", "zephyr")

    def fake_run(command, **_kwargs):
        return _run_result("sent")

    monkeypatch.setattr("subprocess.run", fake_run)
    result = json.loads(
        tell_tool.tell_tool(
            agent="gopher", message="ping", echo_callback=lambda _e: None
        )
    )
    assert "error" in result
    assert "UNVERIFIABLE" in result["error"]


# ---------------------------------------------------------------------------
# Durable redelivery of dropped wakes — t_ca783b1c
# ---------------------------------------------------------------------------

def _transient_bridge_down():
    return _run_result(
        '{"error": "Bridge socket not found at /tmp/hermes/mcp_bridge.gopher.sock — gateway may not be running"}',
        returncode=1,
    )


def test_tell_transient_failure_recovers_on_second_attempt(monkeypatch, tmp_path):
    """A bridge hiccup on the first attempt must not fail the tell: the
    bounded retry re-sends (with the visible copy suppressed) and the
    confirmed envelope wins. No undelivered record is left."""
    monkeypatch.setenv("USERNAME", "zephyr")
    log = tmp_path / "undelivered_wakes.jsonl"
    monkeypatch.setenv("HERMES_UNDELIVERED_LOG", str(log))
    monkeypatch.setattr(tell_tool.time, "sleep", lambda _s: None)
    commands, envs = [], []
    results = iter([_transient_bridge_down(), _spawned()])

    def fake_run(command, **_kwargs):
        commands.append(command)
        envs.append(_kwargs.get("env"))
        return next(results)

    monkeypatch.setattr("subprocess.run", fake_run)
    result = json.loads(
        tell_tool.tell_tool(
            agent="gopher", message="ping", echo_callback=lambda _e: None
        )
    )

    assert len(commands) == 2
    assert result["status"] == "spawned"
    assert result["dispatched"] is True
    # The visible copy is posted by the FIRST attempt only; retry attempts
    # carry the skip marker so Evan does not get one copy per attempt.
    # Every attempt forces the copy (tell visibility law, Evan 2026-11-11) —
    # the tell body is a tool call the user cannot otherwise see — but only
    # the first attempt is allowed to actually post it.
    assert envs[0] is not None
    assert envs[0].get("HERMES_SEND_FORCE_COPY") == "1"
    assert envs[0].get("HERMES_SEND_SKIP_COPY") is None
    assert envs[1] is not None
    assert envs[1].get("HERMES_SEND_FORCE_COPY") == "1"
    assert envs[1].get("HERMES_SEND_SKIP_COPY") == "1"
    assert not log.exists()


def test_tell_transient_failure_exhausted_records_undelivered(monkeypatch, tmp_path):
    """When the bridge stays down for all bounded attempts, the sender leaves
    a durable undelivered record (JSONL outbox) naming the target and the
    full payload — the message cannot silently vanish."""
    monkeypatch.setenv("USERNAME", "zephyr")
    log = tmp_path / "undelivered_wakes.jsonl"
    monkeypatch.setenv("HERMES_UNDELIVERED_LOG", str(log))
    monkeypatch.setattr(tell_tool.time, "sleep", lambda _s: None)
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return _transient_bridge_down()

    monkeypatch.setattr("subprocess.run", fake_run)
    result = json.loads(
        tell_tool.tell_tool(
            agent="gopher", message="ping", echo_callback=lambda _e: None
        )
    )

    assert len(calls) == tell_tool.TELL_MAX_ATTEMPTS
    assert result["attempts"] == tell_tool.TELL_MAX_ATTEMPTS
    assert result["undelivered_record"] == str(log)
    assert "gateway may not be running" in result["error"]
    lines = log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["target"] == "gopher"
    assert record["sender"] == "zephyr"
    assert record["attempts"] == tell_tool.TELL_MAX_ATTEMPTS
    assert "ping" in record["message"]
    assert "gateway may not be running" in record["last_error"]


def test_tell_permanent_failure_is_not_retried(monkeypatch, tmp_path):
    """Unknown-target/usage failures are permanent: one attempt, loud error,
    no retry, no undelivered record (nothing transient to recover)."""
    monkeypatch.setenv("USERNAME", "zephyr")
    log = tmp_path / "undelivered_wakes.jsonl"
    monkeypatch.setenv("HERMES_UNDELIVERED_LOG", str(log))
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return _run_result('{"error": "Unknown platform: gopher"}', returncode=1)

    monkeypatch.setattr("subprocess.run", fake_run)
    result = json.loads(
        tell_tool.tell_tool(
            agent="gopher", message="ping", echo_callback=lambda _e: None
        )
    )

    assert len(calls) == 1
    assert "error" in result
    assert "undelivered_record" not in result
    assert not log.exists()


def test_tell_timeout_records_without_retry(monkeypatch, tmp_path):
    """A 60s send timeout is already at the latency ceiling: report it loud
    and record the undelivered message — do not multiply the wait by
    retrying the same hung send."""
    import subprocess as _sp

    monkeypatch.setenv("USERNAME", "zephyr")
    log = tmp_path / "undelivered_wakes.jsonl"
    monkeypatch.setenv("HERMES_UNDELIVERED_LOG", str(log))
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        raise _sp.TimeoutExpired(command, timeout=60)

    monkeypatch.setattr("subprocess.run", fake_run)
    result = json.loads(
        tell_tool.tell_tool(
            agent="gopher", message="ping", echo_callback=lambda _e: None
        )
    )

    assert len(calls) == 1
    assert result["attempts"] == 1
    assert "timed out after 60s" in result["error"]
    assert result["undelivered_record"] == str(log)
    record = json.loads(log.read_text(encoding="utf-8").strip().splitlines()[0])
    assert record["attempts"] == 1

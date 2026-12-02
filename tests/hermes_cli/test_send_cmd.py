"""Tests for the ``hermes send`` CLI subcommand.

Covers the argument parsing / stdin / file / list behavior of
``hermes_cli.send_cmd``. The underlying ``send_message_tool`` is stubbed so
no network I/O or gateway is required.
"""

from __future__ import annotations

import io
import json

import pytest

from hermes_cli import send_cmd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse(argv):
    """Build the top-level parser and return the parsed args for ``argv``."""
    import argparse

    parser = argparse.ArgumentParser(prog="hermes")
    subparsers = parser.add_subparsers(dest="command")
    send_cmd.register_send_subparser(subparsers)
    return parser.parse_args(["send", *argv])


class _FakeTool:
    """Replacement for ``tools.send_message_tool.send_message_tool``."""

    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def __call__(self, args, **_kw):
        self.calls.append(dict(args))
        return json.dumps(self.payload)


@pytest.fixture
def fake_tool(monkeypatch):
    """Install a fake send_message_tool and return the stub for inspection."""
    import sys
    import types

    fake = _FakeTool({"success": True, "message_id": "m123"})

    mod = types.ModuleType("tools.send_message_tool")
    mod.send_message_tool = fake
    # Register the stub so ``from tools.send_message_tool import ...`` inside
    # cmd_send resolves to our fake. Also patch the parent ``tools`` package
    # entry so attribute lookup works.
    monkeypatch.setitem(sys.modules, "tools.send_message_tool", mod)
    return fake


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------










# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------




def test_file_decode_error_suggests_media_directive(fake_tool, capsys, monkeypatch, tmp_path):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    bad = tmp_path / "bad-bytes.bin"
    bad.write_bytes(b"\xff\xfe\x00")

    args = _parse(["--to", "telegram", "--file", str(bad)])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "not a text file" in err.lower()
    assert f"MEDIA:{bad}" in err
    assert "[[as_document]]" in err






# ---------------------------------------------------------------------------
# --list
# ---------------------------------------------------------------------------


def test_list_includes_configured_platform_without_discovered_channels(
    monkeypatch, capsys
):
    """A configured platform absent from the channel directory must still be
    listed (with a no-channels hint) instead of silently omitted."""
    import types
    import sys

    class _FakePlatform:
        def __init__(self, value):
            self.value = value

    class _FakeGwConfig:
        def get_connected_platforms(self):
            return [_FakePlatform("simplex")]

    fake_gw_config = types.ModuleType("gateway.config")
    fake_gw_config.load_gateway_config = lambda: _FakeGwConfig()
    monkeypatch.setitem(sys.modules, "gateway.config", fake_gw_config)

    fake_dir = types.ModuleType("gateway.channel_directory")
    fake_dir.load_directory = lambda: {"updated_at": None, "platforms": {}}

    def _format(platforms=None):
        lines = []
        for name, channels in sorted((platforms or {}).items()):
            lines.append(f"{name}:")
            if not channels:
                lines.append("  (no channels discovered yet)")
        return "\n".join(lines)

    fake_dir.format_directory_for_display = _format
    monkeypatch.setitem(sys.modules, "gateway.channel_directory", fake_dir)

    rc = send_cmd._list_targets(None, json_mode=False)
    out = capsys.readouterr().out
    assert rc == 0
    assert "simplex" in out
    assert "no channels discovered yet" in out


def test_list_json_includes_configured_platform(monkeypatch, capsys):
    import types
    import sys

    class _FakePlatform:
        def __init__(self, value):
            self.value = value

    class _FakeGwConfig:
        def get_connected_platforms(self):
            return [_FakePlatform("simplex"), _FakePlatform("local")]

    fake_gw_config = types.ModuleType("gateway.config")
    fake_gw_config.load_gateway_config = lambda: _FakeGwConfig()
    monkeypatch.setitem(sys.modules, "gateway.config", fake_gw_config)

    fake_dir = types.ModuleType("gateway.channel_directory")
    fake_dir.load_directory = lambda: {
        "updated_at": None,
        "platforms": {"telegram": [{"id": "1", "name": "home"}]},
    }
    fake_dir.format_directory_for_display = lambda platforms=None: ""
    monkeypatch.setitem(sys.modules, "gateway.channel_directory", fake_dir)

    rc = send_cmd._list_targets(None, json_mode=True)
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["platforms"]["simplex"] == []
    assert "local" not in payload["platforms"]  # infra pseudo-platform skipped
    assert payload["platforms"]["telegram"]  # discovered entries preserved


def test_list_shows_profile_session_key_routable_target_and_bridge(
    monkeypatch, capsys
):
    import sys
    import types

    fake_dir = types.ModuleType("gateway.channel_directory")
    fake_dir.load_directory = lambda: {
        "updated_at": None,
        "platforms": {"telegram": [{"id": "123", "name": "Evan (dm)"}]},
    }
    fake_dir.format_directory_for_display = lambda platforms=None: "telegram:Evan (dm)"
    monkeypatch.setitem(sys.modules, "gateway.channel_directory", fake_dir)
    monkeypatch.setattr(
        send_cmd,
        "_list_profile_sessions",
        lambda: [{
            "profile": "zephyr",
            "session_key": "agent:main:telegram:dm:123",
            "target": "zephyr:telegram:123",
            "display_name": "Evan",
            "bridge_socket": "/tmp/hermes/mcp_bridge.zephyr.sock",
            "platform": "telegram",
        }],
        raising=False,
    )

    rc = send_cmd._list_targets(None, json_mode=False)
    out = capsys.readouterr().out

    assert rc == 0
    assert "zephyr:telegram:123" in out
    assert "agent:main:telegram:dm:123" in out
    assert "profile: zephyr" in out
    assert "/tmp/hermes/mcp_bridge.zephyr.sock" in out


def test_profile_qualified_wake_target_selects_profile_before_send(
    fake_tool, monkeypatch
):
    import hermes_cli.profiles

    from hermes_cli import _subprocess_compat

    profile_home = "/home/user/.hermes/profiles/zephyr"
    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    monkeypatch.setattr(hermes_cli.profiles, "profile_exists", lambda name: name == "zephyr")
    monkeypatch.setattr(hermes_cli.profiles, "get_profile_dir", lambda _name: profile_home)
    monkeypatch.setenv("HERMES_HOME", "/home/user/.hermes/profiles/neo")
    monkeypatch.setenv("HERMES_PROFILE", "neo")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    copies = []
    monkeypatch.setattr(
        _subprocess_compat,
        "spawn_detached",
        lambda argv, **_kw: copies.append(list(argv)) or object(),
    )

    args = _parse(["-t", "zephyr:telegram:123", "wake"])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)

    assert exc.value.code == 0
    # The wake is a user-turn injection (internal=True) ...
    assert fake_tool.calls == [{
        "action": "send",
        "message": "wake",
        "target": "telegram:123",
        "internal": True,
    }]
    # ... and ONE `-t` call also produced the visible copy down the `-u` path.
    assert copies == [["hermes", "send", "-u", "zephyr:telegram:123", "wake"]]
    assert __import__("os").environ["HERMES_HOME"] == profile_home
    assert __import__("os").environ["HERMES_PROFILE"] == "zephyr"


# ---------------------------------------------------------------------------
# Parser registration contract
# ---------------------------------------------------------------------------


def test_register_send_subparser_is_reusable():
    """Sanity check: the registrar returns a parser and wires ``cmd_send``."""
    import argparse

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    send_parser = send_cmd.register_send_subparser(subparsers)
    assert send_parser is not None
    args = parser.parse_args(["send", "--to", "telegram", "hi"])
    assert args.func is send_cmd.cmd_send
    assert args.to == "telegram"
    assert args.message == "hi"


# ---------------------------------------------------------------------------
# Env loader
# ---------------------------------------------------------------------------


def test_load_hermes_env_bridges_config_yaml_scalars(tmp_path, monkeypatch):
    """Top-level config.yaml scalars should be bridged into os.environ.

    This mirrors the gateway/run.py bootstrap behavior: without this, running
    ``hermes send`` from a fresh shell cannot resolve the home channel
    because ``TELEGRAM_HOME_CHANNEL`` (saved by ``hermes config set``) lives
    in config.yaml, not in .env — and the gateway's config loader reads via
    ``os.getenv(...)``.
    """
    import os

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / ".env").write_text("SOME_TOKEN=abc123\n")
    (hermes_home / "config.yaml").write_text(
        "TELEGRAM_HOME_CHANNEL: '5550001111'\nnested:\n  ignored: true\n"
    )

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("TELEGRAM_HOME_CHANNEL", raising=False)
    monkeypatch.delenv("SOME_TOKEN", raising=False)

    # Force get_hermes_home() to re-resolve under the patched env.
    from importlib import reload

    import hermes_cli.config as _hc_config
    reload(_hc_config)

    send_cmd._load_hermes_env()

    assert os.environ.get("SOME_TOKEN") == "abc123"
    assert os.environ.get("TELEGRAM_HOME_CHANNEL") == "5550001111"


# ---------------------------------------------------------------------------
# Bare-profile wake resolution (per-profile home channel) — t_6a22e29b
# ---------------------------------------------------------------------------

def test_bare_profile_resolves_dm_not_home_channel(monkeypatch, tmp_path):
    """Evan 2026-10-20: "a bare agent name should have ended up in gopher's
    DM, not the home session" — a configured /sethome home channel must NOT
    be the wake target of a bare-profile wake."""
    import hermes_cli.profiles

    home = tmp_path / "gopher"
    home.mkdir()
    (home / "config.yaml").write_text(
        "platforms:\n"
        "  telegram:\n"
        "    enabled: true\n"
        "    home_channel:\n"
        "      platform: telegram\n"
        "      chat_id: '-1004406953125'\n"
        "      name: Virtually Real Team\n"
        "      thread_id: '1'\n"
    )
    monkeypatch.setattr(
        hermes_cli.profiles, "profile_exists", lambda name: name == "gopher"
    )
    monkeypatch.setattr(hermes_cli.profiles, "get_profile_dir", lambda _name: home)

    assert (
        send_cmd._resolve_agent_wake_target("gopher")
        == f"gopher:telegram:{send_cmd._AGENT_DM_CHAT_ID}"
    )


def test_bare_profile_without_channel_resolves_dm_fallback(monkeypatch, tmp_path):
    """No configured chat falls back to the agent DM (t_6a22e29b behavior,
    restored by t_a427292d) so the wake lands in the target's REAL session
    instead of a fresh threadless group session."""
    import hermes_cli.profiles

    home = tmp_path / "zephyr"
    home.mkdir()
    (home / "config.yaml").write_text("platforms:\n  telegram:\n    enabled: true\n")
    monkeypatch.setattr(
        hermes_cli.profiles, "profile_exists", lambda name: name == "zephyr"
    )
    monkeypatch.setattr(hermes_cli.profiles, "get_profile_dir", lambda _name: home)

    assert (
        send_cmd._resolve_agent_wake_target("zephyr")
        == f"zephyr:telegram:{send_cmd._AGENT_DM_CHAT_ID}"
    )


def test_bare_profile_without_config_resolves_dm_fallback(monkeypatch, tmp_path):
    import hermes_cli.profiles

    home = tmp_path / "lone"
    home.mkdir()
    monkeypatch.setattr(
        hermes_cli.profiles, "profile_exists", lambda name: name == "lone"
    )
    monkeypatch.setattr(hermes_cli.profiles, "get_profile_dir", lambda _name: home)

    assert (
        send_cmd._resolve_agent_wake_target("lone")
        == f"lone:telegram:{send_cmd._AGENT_DM_CHAT_ID}"
    )


def test_full_targets_pass_through_resolution():
    assert send_cmd._resolve_agent_wake_target("telegram") == "telegram"
    assert send_cmd._resolve_agent_wake_target("cli:sess-1") == "cli:sess-1"
    assert (
        send_cmd._resolve_agent_wake_target("zephyr:telegram:123")
        == "zephyr:telegram:123"
    )


def test_profile_qualified_to_target_selects_profile_before_send(
    fake_tool, monkeypatch, tmp_path
):
    import os

    import hermes_cli.profiles

    profile_home = tmp_path / "zephyr"
    profile_home.mkdir()
    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    monkeypatch.setattr(
        hermes_cli.profiles, "profile_exists", lambda name: name == "zephyr"
    )
    monkeypatch.setattr(
        hermes_cli.profiles, "get_profile_dir", lambda _name: profile_home
    )
    monkeypatch.setenv("HERMES_HOME", "/home/user/.hermes/profiles/neo")
    monkeypatch.setenv("HERMES_PROFILE", "neo")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    args = _parse(["-u", "zephyr:telegram:5550001111:7", "visible message"])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)

    assert exc.value.code == 0
    # Plain system→user delivery: one send, no user-turn injection, and no
    # copy machinery (that belongs to `-t` wakes).
    assert fake_tool.calls == [{
        "action": "send",
        "message": "visible message",
        "target": "telegram:5550001111:7",
    }]
    assert os.environ["HERMES_HOME"] == str(profile_home)
    assert os.environ["HERMES_PROFILE"] == "zephyr"


# ---------------------------------------------------------------------------
# -u/-t semantics (Evan spec, t_2c13a080): -u = stock system→user delivery,
# -t = from-user wake + the mandatory visible -u copy (one-call rule).
# ---------------------------------------------------------------------------

def test_flag_semantics_u_is_delivery_t_is_wake():
    u_args = _parse(["-u", "telegram:123", "hi"])
    assert u_args.to == "telegram:123"
    assert u_args.user is None
    t_args = _parse(["-t", "gopher", "hi"])
    assert t_args.user == "gopher"
    assert t_args.to is None


def test_u_delivers_as_system_to_user_send(fake_tool, monkeypatch):
    """`-u` is a plain system→user delivery: never internal=True, never a
    wake, and no copy machinery."""
    from hermes_cli import _subprocess_compat

    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    copies = []
    monkeypatch.setattr(
        _subprocess_compat,
        "spawn_detached",
        lambda argv, **_kw: copies.append(list(argv)) or object(),
    )

    args = _parse(["-u", "telegram:123", "status report"])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)

    assert exc.value.code == 0
    assert fake_tool.calls == [{
        "action": "send",
        "message": "status report",
        "target": "telegram:123",
    }]
    assert copies == []


def test_t_wake_is_injected_as_user_turn(fake_tool, monkeypatch):
    """`-t` wakes as if from the user: the send carries internal=True."""
    import hermes_cli.profiles

    from hermes_cli import _subprocess_compat

    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    monkeypatch.setattr(hermes_cli.profiles, "profile_exists", lambda name: False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(
        _subprocess_compat, "spawn_detached", lambda argv, **_kw: object()
    )

    args = _parse(["-t", "zephyr:telegram:123", "wake up"])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)

    assert exc.value.code == 0
    assert fake_tool.calls == [{
        "action": "send",
        "message": "wake up",
        "target": "zephyr:telegram:123",
        "internal": True,
    }]


def test_t_copy_spawn_failure_reports_copy_error(fake_tool, monkeypatch, capsys):
    """A failed mandatory copy is reported alongside the wake, never buried."""
    import hermes_cli.profiles

    from hermes_cli import _subprocess_compat

    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    monkeypatch.setattr(hermes_cli.profiles, "profile_exists", lambda name: False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(_subprocess_compat, "spawn_detached", lambda argv, **_kw: None)

    args = _parse(["--json", "-t", "zephyr:telegram:123", "wake up"])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)

    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert '"success"' in out
    assert "copy_error" in out
    assert "hermes send -u" in out


# ---------------------------------------------------------------------------
# Channel decides, not topic (Evan 2026-12-02): a tell's copy survives H7.
# ---------------------------------------------------------------------------


def _same_topic_session(monkeypatch):
    """Put the calling session in the same chat+thread the wake targets."""
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "-1001234567890")
    monkeypatch.setenv("HERMES_SESSION_THREAD_ID", "6")


def _spawn_in_topic_wake(monkeypatch, *, force_copy):
    """Run one in-topic `-t` wake and return the spawned copy argv lists."""
    import hermes_cli.profiles

    from hermes_cli import _subprocess_compat

    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    # Isolate the copy DECISION from target resolution (which has its own test).
    monkeypatch.setattr(send_cmd, "_wake_copy_target", lambda t: t)
    monkeypatch.setattr(hermes_cli.profiles, "profile_exists", lambda name: False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.delenv("HERMES_SEND_SKIP_COPY", raising=False)
    if force_copy:
        monkeypatch.setenv("HERMES_SEND_FORCE_COPY", "1")
    else:
        monkeypatch.delenv("HERMES_SEND_FORCE_COPY", raising=False)

    copies = []
    monkeypatch.setattr(
        _subprocess_compat,
        "spawn_detached",
        lambda argv, **_kw: copies.append(list(argv)) or object(),
    )

    args = _parse(["-t", "zephyr:telegram:-1001234567890:6", "ping"])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)
    assert exc.value.code == 0
    return copies


def test_same_topic_mention_wake_posts_no_visible_copy(fake_tool, monkeypatch):
    """An in-topic MENTION must not post a copy: its body IS the agent's own
    visible message, so the copy was the outgoing+incoming duplicate Evan
    reported 2026-12-02."""
    _same_topic_session(monkeypatch)
    assert _spawn_in_topic_wake(monkeypatch, force_copy=False) == []


def test_same_topic_tell_wake_forces_visible_copy(fake_tool, monkeypatch):
    """A tell's payload is a tool call the user cannot see, so its copy is
    mandatory even in the same topic (Evan 2026-11-11 visibility law)."""
    _same_topic_session(monkeypatch)
    copies = _spawn_in_topic_wake(monkeypatch, force_copy=True)
    assert len(copies) == 1
    assert copies[0][:2] == ["hermes", "send"]
    assert "-u" in copies[0]


def test_wake_copy_target_routes_each_shape(monkeypatch):
    import hermes_cli.profiles

    monkeypatch.setattr(
        send_cmd, "_resolve_agent_wake_target", lambda a: f"{a}:telegram:5551"
    )
    monkeypatch.setattr(
        send_cmd, "_profile_home_channel_target", lambda p: f"telegram:home-{p}"
    )
    monkeypatch.setattr(
        hermes_cli.profiles, "profile_exists", lambda name: name in ("neo", "zephyr")
    )
    monkeypatch.setattr(
        hermes_cli.profiles, "get_active_profile_name", lambda: "neo"
    )

    # cli session wake in another profile → that profile's home channel.
    assert (
        send_cmd._wake_copy_target("zephyr:cli:sess-1") == "zephyr:telegram:home-zephyr"
    )
    # bare cli wake in the current profile → its home channel.
    assert send_cmd._wake_copy_target("cli:sess-1") == "neo:telegram:home-neo"
    # bare profile wake → its DM expansion (the wake target's own chat).
    assert send_cmd._wake_copy_target("zephyr") == "zephyr:telegram:5551"
    # unresolvable current profile → no copy target (reported, not buried).
    monkeypatch.setattr(
        hermes_cli.profiles, "get_active_profile_name", lambda: "custom"
    )
    assert send_cmd._wake_copy_target("cli:sess-1") is None


def test_t_copy_payload_is_capped_to_short_notice(fake_tool, monkeypatch):
    """t_94b593b6: a huge wake payload posts a SHORT copy, not 29 messages.

    The visible copy exists so a human sees the wake happened; the copy
    must never be the raw brief (that chunked into 29 outbound messages).
    """
    import hermes_cli.profiles

    from hermes_cli import _subprocess_compat

    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    monkeypatch.setattr(hermes_cli.profiles, "profile_exists", lambda name: False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    copies = []
    monkeypatch.setattr(
        _subprocess_compat,
        "spawn_detached",
        lambda argv, **_kw: copies.append(list(argv)) or object(),
    )

    huge = "[cron-wake] Journals\njob_id: jw\n" + ("brief text " * 20000)
    args = _parse(["-t", "zephyr:telegram:123", huge])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)

    assert exc.value.code == 0
    assert len(copies) == 1
    _, _, _, copy_target, copy_message = copies[0]
    assert copy_target == "zephyr:telegram:123"
    # One short notice — nowhere near the raw payload length.
    assert len(copy_message) < 400
    assert copy_message != huge
    assert "wake payload" in copy_message


def test_t_copy_is_skipped_on_tell_retry_attempt(fake_tool, monkeypatch):
    """t_ca783b1c: tell_tool retry attempts set HERMES_SEND_SKIP_COPY=1 so
    the mandatory visible copy is posted once per tell, not once per attempt.
    The wake itself still goes through as a normal `-t` inject."""
    import hermes_cli.profiles

    from hermes_cli import _subprocess_compat

    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    monkeypatch.setattr(hermes_cli.profiles, "profile_exists", lambda name: False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    copies = []
    monkeypatch.setattr(
        _subprocess_compat,
        "spawn_detached",
        lambda argv, **_kw: copies.append(list(argv)) or object(),
    )
    monkeypatch.setenv("HERMES_SEND_SKIP_COPY", "1")

    args = _parse(["-t", "zephyr:telegram:123", "wake up"])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)

    assert exc.value.code == 0
    assert copies == []
    assert fake_tool.calls == [{
        "action": "send",
        "message": "wake up",
        "target": "zephyr:telegram:123",
        "internal": True,
    }]


# ---------------------------------------------------------------------------
# Secret redaction at the egress choke point (t_57b6fafb)
# ---------------------------------------------------------------------------

_SECRET = "abc123randomopaquetokenvalue999"
_SECRET_PAYLOAD = (
    f"run-notify finished: `printenv MY_SERVICE_TOKEN={_SECRET}` exited 0. "
    "Full output: /tmp/run-notify-1.log"
)


def test_t_wake_payload_redacts_secrets_before_injection(fake_tool, monkeypatch):
    """The -t wake payload is scrubbed before injection: a run-notify-style
    completion notice carrying a secret in the command text must not deliver
    the raw secret to the target session (port of the removed
    test_autonomous_completion_redacts_real_command_and_output_secrets to the
    live hermes send path)."""
    import hermes_cli.profiles

    from hermes_cli import _subprocess_compat

    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    monkeypatch.setattr(hermes_cli.profiles, "profile_exists", lambda name: False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(
        _subprocess_compat, "spawn_detached", lambda argv, **_kw: object()
    )

    args = _parse(["-t", "zephyr:telegram:123", _SECRET_PAYLOAD])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)

    assert exc.value.code == 0
    delivered = fake_tool.calls[0]["message"]
    assert _SECRET not in delivered
    assert "MY_SERVICE_TOKEN=" in delivered
    # The wake still injects as a user turn — redaction masks, never drops.
    assert fake_tool.calls[0]["internal"] is True


def test_u_delivery_payload_redacts_secrets(fake_tool, monkeypatch):
    """Plain -u system→user delivery is scrubbed too — the visible copy and
    script posts share the same payload source."""
    from hermes_cli import _subprocess_compat

    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    copies = []
    monkeypatch.setattr(
        _subprocess_compat,
        "spawn_detached",
        lambda argv, **_kw: copies.append(list(argv)) or object(),
    )

    args = _parse(["-u", "telegram:123", _SECRET_PAYLOAD])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)

    assert exc.value.code == 0
    delivered = fake_tool.calls[0]["message"]
    assert _SECRET not in delivered
    assert "MY_SERVICE_TOKEN=" in delivered
    assert copies == []


def test_t_visible_copy_payload_is_redacted(fake_tool, monkeypatch):
    """The mandatory -u visible copy of a -t wake carries the redacted payload,
    never the raw secret."""
    import hermes_cli.profiles

    from hermes_cli import _subprocess_compat

    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    monkeypatch.setattr(hermes_cli.profiles, "profile_exists", lambda name: False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    copies = []
    monkeypatch.setattr(
        _subprocess_compat,
        "spawn_detached",
        lambda argv, **_kw: copies.append(list(argv)) or object(),
    )

    args = _parse(["-t", "zephyr:telegram:123", _SECRET_PAYLOAD])
    with pytest.raises(SystemExit) as exc:
        send_cmd.cmd_send(args)

    assert exc.value.code == 0
    assert len(copies) == 1
    copy_message = copies[0][-1]
    assert _SECRET not in copy_message
    assert "MY_SERVICE_TOKEN=" in copy_message


# ---------------------------------------------------------------------------
# Group-topic origin routing for wakes (t_57b6fafb)
# ---------------------------------------------------------------------------


def test_env_topic_wake_target_anchors_bare_profile_to_topic(monkeypatch):
    """A bare-profile wake from inside a topic session stays in that topic
    (Evan 2026-12-01) instead of expanding to the hardcoded DM."""
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "-1001234567890")
    monkeypatch.setenv("HERMES_SESSION_THREAD_ID", "6")
    assert (
        send_cmd._env_topic_wake_target("gopher")
        == "gopher:telegram:-1001234567890:6"
    )


def test_env_topic_wake_target_channel_wide_anchors_without_thread(monkeypatch):
    """A shared chat with no thread still anchors channel-wide."""
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "-1001234567890")
    monkeypatch.delenv("HERMES_SESSION_THREAD_ID", raising=False)
    assert (
        send_cmd._env_topic_wake_target("gopher")
        == "gopher:telegram:-1001234567890"
    )


def test_env_topic_wake_target_headless_or_dm_returns_none(monkeypatch):
    """Env-less (cron/scripts) and private-DM origins keep the documented DM
    default — no topic anchor."""
    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CHAT_ID", raising=False)
    monkeypatch.delenv("HERMES_SESSION_THREAD_ID", raising=False)
    assert send_cmd._env_topic_wake_target("gopher") is None

    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "8900123006")
    assert send_cmd._env_topic_wake_target("gopher") is None



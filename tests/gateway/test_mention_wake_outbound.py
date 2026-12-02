"""Outbound mention wakes + wiring pins (2026-12-02).

Two layers:
1. Behavior of ``fire_agent_output_mention_wakes`` (the agent→agent channel:
   Telegram never delivers one bot's message to another bot, so the sender's
   gateway must wake every mentioned profile except itself, carrying content).
2. WIRING PINS on the source text of run.py / set_session_tool.py. The
   2026-12-02 outage was masked by unit tests that passed ``self_profile``
   explicitly while the production call site passed a None attribute. These
   pins make a reversion of the call sites fail the suite.
"""

from types import SimpleNamespace
from unittest.mock import patch

from gateway.mention_aliases import AliasRegistry
from gateway.mention_wake import (
    MentionWakeLimiter,
    fire_agent_output_mention_wakes,
)

REGISTRY = AliasRegistry(
    handle_to_profile={
        "neodaxbot": "neo",
        "wintermutedaxbot": "wintermute",
    },
    profiles=frozenset({"neo", "wintermute"}),
)


def _source(chat_type="group", thread_id="6", user_name="Wintermute"):
    return SimpleNamespace(
        platform="telegram",
        chat_id="-1004406953125",
        chat_type=chat_type,
        thread_id=thread_id,
        user_name=user_name,
    )


def _limiter():
    return MentionWakeLimiter(min_interval=0.0)


def _patched_registry():
    return patch("gateway.mention_aliases.load_registry", return_value=REGISTRY)


def test_outbound_wakes_other_profile_carrying_content(monkeypatch):
    calls = []

    def fake_dispatch(profile, target, text, *, carry_content=False, sender_name=None):
        calls.append((profile, target, text, carry_content, sender_name))
        return True

    monkeypatch.setattr("gateway.mention_wake._dispatch_wake", fake_dispatch)
    with _patched_registry():
        woken = fire_agent_output_mention_wakes(
            "ping @neodaxbot please ack", _source(user_name="Phantom Occupant"),
            self_profile="wintermute", limiter=_limiter(),
        )
    assert woken == ["neo"]
    profile, target, text, carry, sender = calls[0]
    assert profile == "neo"
    assert target == "neo:telegram:-1004406953125:6"
    assert carry is True, "outbound wakes must carry content — the target cannot see bot text"
    assert "@neodaxbot" in text
    assert sender is None, (
        "agent output is authored by the AGENT — the scanner must not sign with the "
        "driving session's user_name (that stamped 'CLI User' over zephyr's reply). "
        "Identity resolves at dispatch time from USERNAME, the one identity variable."
    )


def test_outbound_never_wakes_self(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "gateway.mention_wake._dispatch_wake",
        lambda p, t, text, *, carry_content=False, sender_name=None: calls.append(p) or True,
    )
    with _patched_registry():
        woken = fire_agent_output_mention_wakes(
            "note to self @wintermutedaxbot", _source(), self_profile="wintermute", limiter=_limiter()
        )
    assert woken == []
    assert calls == []


def test_outbound_skips_envelope_text(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "gateway.mention_wake._dispatch_wake",
        lambda p, t, text, *, carry_content=False, sender_name=None: calls.append(p) or True,
    )
    with _patched_registry():
        woken = fire_agent_output_mention_wakes(
            "Incoming message from neo follows:\n---\n@wintermutedaxbot hi\n---",
            _source(),
            self_profile="wintermute",
            limiter=_limiter(),
        )
    assert woken == []
    assert calls == []


def test_outbound_skips_dm_and_empty():
    assert fire_agent_output_mention_wakes("hi @neodaxbot", _source(chat_type="dm", thread_id=""), self_profile="wintermute") == []
    assert fire_agent_output_mention_wakes("", _source(), self_profile="wintermute") == []
    assert fire_agent_output_mention_wakes(None, _source(), self_profile="wintermute") == []


def test_outbound_rate_limited_per_topic_profile(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "gateway.mention_wake._dispatch_wake",
        lambda p, t, text, *, carry_content=False, sender_name=None: calls.append(p) or True,
    )
    limiter = MentionWakeLimiter(min_interval=60.0)
    with _patched_registry():
        first = fire_agent_output_mention_wakes("@neodaxbot a", _source(), self_profile="wintermute", limiter=limiter)
        second = fire_agent_output_mention_wakes("@neodaxbot b", _source(), self_profile="wintermute", limiter=limiter)
    assert first == ["neo"]
    assert second == [], "rate limiter must block the second wake inside the interval"


# ── wiring pins: the suite must fail if the call sites regress ──────────────

def _read(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def test_run_py_inbound_call_site_uses_hosted_profile_identity():
    src = _read("/home/ekl/.hermes/hermes-agent/gateway/run.py")
    assert (
        'self_profile=getattr(source, "profile", None) or self._active_profile_name()'
    ) in src, "inbound mention scan must identify the gateway's hosted profile (SessionSource.profile is None on single-profile gateways)"


def test_run_py_outbound_scan_is_wired():
    src = _read("/home/ekl/.hermes/hermes-agent/gateway/run.py")
    assert "fire_agent_output_mention_wakes" in src, "agent output must be scanned for mentions (bot→bot is invisible; the wake is the only channel)"
    assert 'name="mention-wake-outbound"' in src


def test_listen_prompt_posts_to_session_chat():
    src = _read("/home/ekl/.hermes/hermes-agent/tools/set_session_tool.py")
    assert "_post_listen_prompt(agent, listen)" in src, "the listen prompt must go out to the channel as a regular message (Evan: 'the prompt parameter is the message that is supposed to go out')"


# ── twin-row regression: _dispatch_wake must inject session env + true sender ─

def test_dispatch_wake_injects_session_env_and_true_sender(monkeypatch):
    """Manifestation B (bug 2026-10-27): the `hermes send -t` subprocess must
    receive the live session env (so same-topic visible-copy suppression fires
    in the child) and pin the TRUE sender — never the target's own identity —
    via HERMES_SEND_MIRROR_SOURCE."""
    import subprocess as sp

    from gateway.mention_wake import _dispatch_wake
    from gateway.session_context import clear_session_vars, set_session_vars

    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        return SimpleNamespace(
            returncode=0,
            stdout='{"success": true, "status": "delivered"}',
            stderr="",
        )

    monkeypatch.setattr(sp, "run", fake_run)
    monkeypatch.setenv("USERNAME", "wintermute")
    # Bind the gateway session ContextVars the way a live turn does — this is
    # the authoritative bridge _inject_session_context_env reads (os.environ
    # is untrusted once the session-context machinery is engaged).
    tokens = set_session_vars(
        platform="telegram",
        chat_id="-1004406953125",
        thread_id="6",
        session_id="sess-1",
        user_name="wintermute",
    )
    try:
        ok = _dispatch_wake(
            "neo", "neo:telegram:-1004406953125:6",
            "ping @neodaxbot", carry_content=True,
        )
    finally:
        clear_session_vars(tokens)
    assert ok is True
    assert captured["cmd"][:3] == ["hermes", "send", "-t"]
    env = captured["env"]
    assert env is not None, "subprocess must receive an explicit env"
    assert env.get("HERMES_SESSION_PLATFORM") == "telegram"
    assert env.get("HERMES_SESSION_CHAT_ID") == "-1004406953125"
    assert env.get("HERMES_SESSION_THREAD_ID") == "6"
    assert env.get("HERMES_SEND_MIRROR_SOURCE") == "wintermute", (
        "mirror sender stamp must be the true sender, never the target"
    )


def test_dispatch_wake_skips_visible_copy_with_no_session_context(monkeypatch):
    """Evan 2026-12-02: a mention wake must NEVER post a visible copy.

    The outbound scan runs in a plain ``threading.Thread`` (gateway/run.py), so
    the session ContextVars are _UNSET and ``_inject_session_context_env``
    strips HERMES_SESSION_* from the child env. ``_same_topic_wake`` in
    send_cmd then has no topic to compare and returns False, so the copy posts
    and the user sees a duplicate envelope in a topic where the original agent
    message is already on screen.

    The skip must therefore be DECLARED on this path, not derived — and it must
    hold with NO session vars bound, which is the production shape. (The older
    test above binds them explicitly and so masked this.)
    """
    import subprocess as sp

    from gateway.mention_wake import _dispatch_wake

    captured = {}

    def fake_run(cmd, **kwargs):
        captured["env"] = kwargs.get("env")
        return SimpleNamespace(
            returncode=0,
            stdout='{"success": true, "status": "delivered"}',
            stderr="",
        )

    monkeypatch.setattr(sp, "run", fake_run)
    monkeypatch.setenv("USERNAME", "wintermute")

    ok = _dispatch_wake(
        "neo", "neo:telegram:-1004406953125:6",
        "ping @neodaxbot", carry_content=True,
    )

    assert ok is True
    env = captured["env"]
    assert env.get("HERMES_SEND_SKIP_COPY") == "1", (
        "mention wakes must declare the copy skip; _same_topic_wake cannot "
        "match here because the session ContextVars are unset off-thread"
    )
    # Tell-path copy stays mandatory — force_copy wins over the skip in
    # send_cmd, and `tell` never routes through _dispatch_wake.
    assert env.get("HERMES_SEND_FORCE_COPY") is None


def test_dispatch_wake_sender_falls_back_to_username(monkeypatch):
    """When no session user name exists, USERNAME is the sender identity."""
    import subprocess as sp

    from gateway.mention_wake import _dispatch_wake
    from gateway.session_context import clear_session_vars, set_session_vars

    captured = {}

    def fake_run(cmd, **kwargs):
        captured["env"] = kwargs.get("env")
        return SimpleNamespace(
            returncode=0,
            stdout='{"success": true, "status": "delivered"}',
            stderr="",
        )

    monkeypatch.setattr(sp, "run", fake_run)
    monkeypatch.delenv("HERMES_SESSION_USER_NAME", raising=False)
    monkeypatch.setenv("USERNAME", "zephyr")
    tokens = set_session_vars(
        platform="telegram",
        chat_id="-1004406953125",
        thread_id="6",
        session_id="sess-1",
        user_name="",
    )
    try:
        ok = _dispatch_wake(
            "neo", "neo:telegram:-1004406953125:6",
            "ping @neodaxbot", carry_content=True,
        )
    finally:
        clear_session_vars(tokens)
    assert ok is True
    assert captured["env"].get("HERMES_SEND_MIRROR_SOURCE") == "zephyr"

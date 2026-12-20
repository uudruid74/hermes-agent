"""Stop-guard stall notice must reach the DISPATCHER, not just the chat.

ornith t_8ec07b41 (2026-12-15): the worker exited text-only mid-plan; the
in-loop stop-guard logged + emitted a status to the worker's ORIGIN CHAT
(Evan saw the ⚠️ in Telegram) but the sticky dispatcher (zephyr) — the only
agent that can review/re-drive the stalled step — was never woken. The
report channel and the actor channel were different people.

These tests pin the new router: _notify_stall_dispatcher resolves the
sticky dispatcher for the task and wakes it via _bridge_cli_wake; resolves
to None (human gate) → no wake, no crash; any failure → swallowed, never
raised into the exit path.
"""

import sys
import types
from unittest import mock

from agent.conversation_loop import _notify_stall_dispatcher


class _FakeConn:
    def close(self):
        pass


def _fake_kb_module(monkeypatch, **kw):
    """Install the kb fake on BOTH import surfaces (sys.modules + the
    hermes_cli package attribute) — `from hermes_cli import kanban_db`
    prefers getattr on the package, so batch runs that imported the real
    module first otherwise bind the real DB (batch pollution)."""
    import hermes_cli

    fake = types.SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, "hermes_cli.kanban_db", fake)
    monkeypatch.setattr(hermes_cli, "kanban_db", fake, raising=False)
    return fake


def test_stall_notice_wakes_sticky_dispatcher(monkeypatch):
    """Bound plan + sticky dispatcher → verified wake carries task id and
    review instructions."""
    wakes = []

    def fake_wake(target, message, env=None):
        wakes.append((target, message, env))
        return True

    _fake_kb_module(
        monkeypatch,
        connect=lambda: _FakeConn(),
        sticky_dispatcher_for_task=lambda conn, task_id: "zephyr",
    )
    monkeypatch.setitem(sys.modules, "cron.scheduler", types.SimpleNamespace(
        _bridge_cli_wake=fake_wake))
    monkeypatch.setattr("agent.conversation_loop.logger", mock.Mock())

    agent = types.SimpleNamespace(agent_name="ornith", session_id="s1")
    _notify_stall_dispatcher(
        agent, plan_task_id="t_8ec07b41", env_task="", bound=True,
    )

    assert len(wakes) == 1
    target, message, _env = wakes[0]
    assert target == "zephyr"
    assert "t_8ec07b41" in message
    assert "plan advance/fail/block" in message
    assert "plan review t_8ec07b41" in message
    # t_bbee3124: agent-internal wake carries the skip-copy env stamp.
    assert _env is not None and _env.get("HERMES_SEND_SKIP_COPY") == "1"

    # env-spawned (unbound) shape names kanban vocabulary instead
    wakes.clear()
    _notify_stall_dispatcher(
        agent, plan_task_id=None, env_task="t_8ec07b41", bound=False,
    )
    assert len(wakes) == 1
    assert "kanban_complete/kanban_block" in wakes[0][1]


def test_stall_notice_human_gate_no_dispatcher(monkeypatch):
    """No sticky dispatcher (self-created plan) → skip silently; the origin
    chat status is the intended signal for the human gate."""
    wakes = []
    _fake_kb_module(
        monkeypatch,
        connect=lambda: _FakeConn(),
        sticky_dispatcher_for_task=lambda conn, task_id: None,
    )
    monkeypatch.setitem(sys.modules, "cron.scheduler", types.SimpleNamespace(
        _bridge_cli_wake=lambda t, m, env=None: wakes.append((t, m, env)) or True))
    monkeypatch.setattr("agent.conversation_loop.logger", mock.Mock())

    agent = types.SimpleNamespace(agent_name="ornith", session_id="s1")
    # Must not raise and must not attempt a wake.
    _notify_stall_dispatcher(
        agent, plan_task_id="t_selfmade", env_task="", bound=True,
    )
    assert wakes == []


def test_stall_notice_no_task_id_is_noop(monkeypatch):
    """Neither plan binding nor env task → nothing to resolve, return early."""
    wakes = []
    _fake_kb_module(
        monkeypatch,
        connect=lambda: (_ for _ in ()).throw(AssertionError("must not connect")),
        sticky_dispatcher_for_task=lambda *a: None,
    )
    monkeypatch.setattr("agent.conversation_loop.logger", mock.Mock())

    agent = types.SimpleNamespace(agent_name="ornith", session_id="s1")
    _notify_stall_dispatcher(
        agent, plan_task_id=None, env_task="", bound=False,
    )
    assert wakes == []


def test_stall_notice_failure_never_raises(monkeypatch):
    """Dispatcher resolution blows up → swallowed (debug log); the exit path
    continues. A failed wake must never crash turn exit."""
    def boom(*a, **k):
        raise RuntimeError("kanban db locked")

    _fake_kb_module(monkeypatch, 
        connect=boom, sticky_dispatcher_for_task=boom)
    fake_logger = mock.Mock()
    monkeypatch.setattr("agent.conversation_loop.logger", fake_logger)

    agent = types.SimpleNamespace(agent_name="ornith", session_id="s1")
    # Must not raise.
    _notify_stall_dispatcher(
        agent, plan_task_id="t_8ec07b41", env_task="", bound=True,
    )
    assert fake_logger.debug.called

    # Unconfirmed wake (False) also must not raise — logged as a warning.
    _fake_kb_module(monkeypatch, 
        connect=lambda: _FakeConn(),
        sticky_dispatcher_for_task=lambda conn, task_id: "zephyr")
    monkeypatch.setitem(sys.modules, "cron.scheduler", types.SimpleNamespace(
        _bridge_cli_wake=lambda t, m, env=None: False))
    fake_logger.reset_mock()
    _notify_stall_dispatcher(
        agent, plan_task_id="t_8ec07b41", env_task="", bound=True,
    )
    assert fake_logger.warning.called

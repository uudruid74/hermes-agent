"""Worker-error router: model-stopping errors wake the reviewer, not the user.

Evan 2026-12-16: "*anything* that stops the model, like 'Response truncated
due to output length limit', which ornith just hit, be sent to the reviewer?
Only send errors to the user when there is no reviewer/dispatcher."

notify_worker_error_dispatcher (agent/conversation_loop.py) + the gateway
wiring (gateway/run.py _run_agent_inner) implement exactly that contract:

1. Worker with a bound plan / env task + AI dispatcher → verified wake with
   worker name, task id, error text, investigate-and-resume prompt →
   returns True → gateway suppresses the user-facing error.
2. No AI dispatcher (human gate / no task) → returns False → gateway keeps
   the user fallback (Evan's follow-up: "if there is no reviewer, fallback
   to showing the user").
3. Worker is NEVER nudged/continued by this path (2026-10-27 rule).
4. Wake failures never raise.
"""

import sys
import types
from unittest import mock

from agent.conversation_loop import (
    notify_worker_error_dispatcher,
    _notify_stall_dispatcher,
)


class _FakeConn:
    def close(self):
        pass


def _install(monkeypatch, dispatcher, wake_log):
    monkeypatch.setitem(sys.modules, "hermes_cli.kanban_db", types.SimpleNamespace(
        connect=lambda: _FakeConn(),
        sticky_dispatcher_for_task=lambda conn, task_id: dispatcher,
    ))
    monkeypatch.setitem(sys.modules, "cron.scheduler", types.SimpleNamespace(
        _bridge_cli_wake=lambda target, message: (
            wake_log.append((target, message)) or True
        )))
    fake_logger = mock.Mock()
    monkeypatch.setattr("agent.conversation_loop.logger", fake_logger)
    return fake_logger


def test_truncation_error_wakes_reviewer_with_full_brief(monkeypatch):
    """The exact ornith case: 'Response truncated due to output length
    limit' on a plan worker with dispatcher zephyr → wake carries worker,
    task id, error text, and the investigate/continue prompt."""
    wakes = []
    fake_logger = _install(monkeypatch, "zephyr", wakes)
    agent = types.SimpleNamespace(agent_name="ornith", session_id="s1")

    routed = notify_worker_error_dispatcher(
        agent,
        error_text="Response truncated due to output length limit",
        plan_task_id="t_8ec07b41",
        env_task="",
        bound=True,
    )

    assert routed is True
    assert len(wakes) == 1
    target, message = wakes[0]
    assert target == "zephyr"
    assert "ornith" in message
    assert "t_8ec07b41" in message
    assert "Response truncated due to output length limit" in message
    assert "Investigate" in message or "investigate" in message
    assert "safe to continue" in message
    # failure was logged as delivered, not warned
    assert not fake_logger.warning.called


def test_no_reviewer_falls_back_to_user(monkeypatch):
    """Evan's follow-up: no reviewer → False → gateway keeps the user
    fallback. No wake attempted."""
    wakes = []
    _install(monkeypatch, None, wakes)
    agent = types.SimpleNamespace(agent_name="ornith", session_id="s1")

    routed = notify_worker_error_dispatcher(
        agent,
        error_text="Response truncated due to output length limit",
        plan_task_id="t_human_gate",
        env_task="",
        bound=True,
    )

    assert routed is False
    assert wakes == []


def test_no_task_id_falls_back_to_user(monkeypatch):
    """Plain (non-worker) sessions have no task → False, user fallback.
    Must not even connect to the kanban DB."""
    def _boom():
        raise AssertionError("must not touch kanban DB without a task")
    monkeypatch.setitem(sys.modules, "hermes_cli.kanban_db", types.SimpleNamespace(
        connect=_boom, sticky_dispatcher_for_task=_boom))
    monkeypatch.setattr("agent.conversation_loop.logger", mock.Mock())

    agent = types.SimpleNamespace(agent_name="ornith", session_id="s1")
    routed = notify_worker_error_dispatcher(
        agent, error_text="boom", plan_task_id=None, env_task="", bound=False,
    )
    assert routed is False


def test_env_task_worker_routes_even_without_plan_binding(monkeypatch):
    """Dispatcher-spawned one-shot kanban worker (env-armed, unbound) still
    routes to its reviewer with kanban vocabulary."""
    wakes = []
    _install(monkeypatch, "wintermute", wakes)
    agent = types.SimpleNamespace(agent_name="gopher", session_id="s1")

    routed = notify_worker_error_dispatcher(
        agent,
        error_text="Model used all output tokens on reasoning",
        plan_task_id=None,
        env_task="t_envworker",
        bound=False,
    )

    assert routed is True
    target, message = wakes[0]
    assert target == "wintermute"
    assert "gopher" in message
    assert "t_envworker" in message


def test_wake_failure_returns_true_but_does_not_raise(monkeypatch):
    """Unconfirmed wake: worker-side failure must never crash the gateway
    exit path; the reviewer didn't get it so the user fallback still
    applies (logged loudly)."""
    def _wake_boom(target, message):
        return False
    monkeypatch.setitem(sys.modules, "hermes_cli.kanban_db", types.SimpleNamespace(
        connect=lambda: _FakeConn(),
        sticky_dispatcher_for_task=lambda conn, task_id: "zephyr"))
    monkeypatch.setitem(sys.modules, "cron.scheduler", types.SimpleNamespace(
        _bridge_cli_wake=_wake_boom))
    fake_logger = mock.Mock()
    monkeypatch.setattr("agent.conversation_loop.logger", fake_logger)

    agent = types.SimpleNamespace(agent_name="ornith", session_id="s1")
    # Must not raise.
    routed = notify_worker_error_dispatcher(
        agent,
        error_text="Response truncated",
        plan_task_id="t_8ec07b41",
        env_task="",
        bound=True,
    )
    assert routed is True
    assert fake_logger.warning.called


def test_db_failure_does_not_raise(monkeypatch):
    """Kanban DB locked/absent → swallowed (debug), False → user fallback."""
    def _boom(*a, **k):
        raise RuntimeError("db locked")
    monkeypatch.setitem(sys.modules, "hermes_cli.kanban_db", types.SimpleNamespace(
        connect=_boom, sticky_dispatcher_for_task=_boom))
    fake_logger = mock.Mock()
    monkeypatch.setattr("agent.conversation_loop.logger", fake_logger)

    agent = types.SimpleNamespace(agent_name="ornith", session_id="s1")
    routed = notify_worker_error_dispatcher(
        agent, error_text="x", plan_task_id="t_1", env_task="", bound=True,
    )
    assert routed is False
    assert fake_logger.debug.called


def test_stop_guard_notice_still_works_after_refactor(monkeypatch):
    """The existing t_8ec07b41 stop-guard behavior is preserved by the
    shared helpers: stall notice still wakes the sticky dispatcher with
    review vocabulary."""
    wakes = []
    _install(monkeypatch, "zephyr", wakes)
    agent = types.SimpleNamespace(agent_name="ornith", session_id="s1")

    _notify_stall_dispatcher(
        agent, plan_task_id="t_8ec07b41", env_task="", bound=True,
    )

    assert len(wakes) == 1
    target, message = wakes[0]
    assert target == "zephyr"
    assert "plan review t_8ec07b41" in message
    assert "plan advance/fail/block" in message

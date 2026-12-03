"""Kanban wakes must interrupt a busy session immediately (t_42b6f60c).

Regression for the 2026-12-02 stale-kanban-wakes bug: the busy-session
handler demoted every message whose body contains ``"source": "kanban"``
from interrupt to queue, so the wakes drained only at the turn boundary —
three wakes accepted 17:52, delivered 19:00–19:08 on a card done since
18:08. Evan's ruling: a kanban wake on a busy session is handled exactly
like a human TEXT message — whatever that path already does, it now does
for wakes too. The ``demoted_for_kanban`` demotion is deleted; nothing is
sniffed, classified, or split.
"""

from __future__ import annotations

import json
import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

# Minimal telegram stubs so gateway imports cleanly (mirrors sibling tests).
_tg = types.ModuleType("telegram")
_tg.constants = types.ModuleType("telegram.constants")
_ct = MagicMock()
_ct.SUPERGROUP = "supergroup"
_ct.GROUP = "group"
_ct.PRIVATE = "private"
_tg.constants.ChatType = _ct
sys.modules.setdefault("telegram", _tg)
sys.modules.setdefault("telegram.constants", _tg.constants)
sys.modules.setdefault("telegram.ext", types.ModuleType("telegram.ext"))

from gateway.platforms.base import (  # noqa: E402
    MessageEvent,
    MessageType,
    SessionSource,
    build_session_key,
)
from gateway.run import GatewayRunner, _AGENT_PENDING_SENTINEL  # noqa: E402


def _kanban_wake_text() -> str:
    """The exact payload shape the kanban notifier emits today — no class,
    no classification — just source kanban + event fields."""
    return json.dumps({
        "source": "kanban",
        "type": "blocked",
        "task_id": "t_test",
        "title": "T",
        "summary": "s",
        "assignee": "zephyr",
        "seq": 1,
    })


def _make_event(text: str, *, internal: bool = False) -> MessageEvent:
    source = SessionSource(
        platform=MagicMock(value="telegram"),
        chat_id="123",
        chat_type="private",
        user_id="user1",
    )
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=source,
        message_id="msg1",
        internal=internal,
    )


def _make_runner(adapter, parent, *, mode="interrupt", text_mode="interrupt"):
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._busy_ack_ts = {}
    runner._draining = False
    runner.adapters = {adapter.platform: adapter}
    runner.config = MagicMock()
    runner.session_store = None
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = True
    runner._is_user_authorized = lambda source: True
    runner._busy_input_mode = mode
    runner._busy_text_mode = text_mode
    runner._adapter_for_source = lambda source: adapter
    runner._agent_has_active_subagents = lambda running_agent: False
    runner._session_has_compression_in_flight = AsyncMock(return_value=False)
    queued: list = []
    runner._queue_or_replace_pending_event = (
        lambda session_key, event: queued.append(event)
    )
    state = MagicMock()
    state.turn.agent = parent
    state.turn.busy_ack_ts = 0
    state.turn.started_ts = 0
    runner._peek_session_state = lambda session_key: state
    runner._session_state = lambda session_key: state
    return runner, queued


def _make_adapter() -> MagicMock:
    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter._send_with_retry = AsyncMock()
    adapter.config = MagicMock()
    adapter.config.extra = {}
    adapter.platform = MagicMock(value="telegram")
    return adapter


def _make_running_parent(*, steerable: bool = True) -> MagicMock:
    parent = MagicMock()
    parent._active_children = []
    parent._active_children_lock = types.SimpleNamespace()
    parent.get_activity_summary.return_value = {
        "api_call_count": 4,
        "max_iterations": 60,
        "current_tool": "terminal",
    }
    if steerable:
        parent.steer.return_value = True
    return parent


@pytest.fixture(autouse=True)
def _disable_busy_ack(monkeypatch):
    """Return early after the queue/interrupt decision — skip the display-
    config-heavy ack path (the seam right after the decision)."""
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "false")


async def _run_busy(runner, event) -> bool:
    sk = build_session_key(event.source)
    return await runner._handle_active_session_busy_message(event, sk)


@pytest.mark.asyncio
async def test_kanban_wake_interrupts_busy_session() -> None:
    """A kanban wake on a busy session is handled exactly like a human TEXT
    message: interrupt the running agent immediately (mid-turn delivery),
    with the text stored as the next turn."""
    adapter = _make_adapter()
    parent = _make_running_parent(steerable=False)
    runner, queued = _make_runner(adapter, parent, mode="interrupt")
    event = _make_event(_kanban_wake_text())

    handled = await _run_busy(runner, event)

    assert handled is True
    parent.interrupt.assert_called_once_with(event.text)
    assert queued == [event], "interrupt mode still stores the message"


@pytest.mark.asyncio
async def test_kanban_wake_lands_mid_turn_after_interrupt() -> None:
    """The interrupt fires before a return — the wake arrives mid-turn, not
    at the turn boundary (the bug's exact failure mode)."""
    adapter = _make_adapter()
    parent = _make_running_parent(steerable=False)
    runner, queued = _make_runner(adapter, parent, mode="interrupt")
    event = _make_event(_kanban_wake_text())

    await _run_busy(runner, event)

    # Interrupt happened during the busy handler (the wake landed mid-turn);
    # queued text is consumed by the interrupted loop immediately.
    parent.interrupt.assert_called_once()
    assert parent.interrupt.call_args is not None


@pytest.mark.asyncio
async def test_kanban_wake_queued_only_in_config_queue_mode() -> None:
    """busy_text_mode=queue (explicit config) still queues — that is the
    user's chosen knob, untouched by this fix."""
    adapter = _make_adapter()
    parent = _make_running_parent(steerable=False)
    runner, queued = _make_runner(
        adapter, parent, mode="interrupt", text_mode="queue"
    )
    event = _make_event(_kanban_wake_text())

    handled = await _run_busy(runner, event)

    assert handled is False  # base adapter queues silently
    parent.interrupt.assert_not_called()


@pytest.mark.asyncio
async def test_kanban_wake_steers_when_steerable_agent() -> None:
    """In steer-config mode with a live steerable agent, the wake is steered
    into the running run (not queued, not interrupted)."""
    adapter = _make_adapter()
    parent = _make_running_parent(steerable=True)
    runner, queued = _make_runner(adapter, parent, mode="steer")
    event = _make_event(_kanban_wake_text())

    handled = await _run_busy(runner, event)

    assert handled is True
    parent.steer.assert_called_once()
    parent.interrupt.assert_not_called()
    assert queued == [], "successful steer must not also queue a replay"


@pytest.mark.asyncio
async def test_kanban_wake_falls_back_to_queue_when_no_agent() -> None:
    """No running agent yet (sentinel): fall back to queue — delivered late,
    never dropped."""
    adapter = _make_adapter()
    runner, queued = _make_runner(
        adapter, _AGENT_PENDING_SENTINEL, mode="steer"
    )
    event = _make_event(_kanban_wake_text())

    handled = await _run_busy(runner, event)

    assert handled is True
    assert queued == [event], "queue fallback must preserve the wake"


def test_demoted_for_kanban_sniff_removed() -> None:
    """The demotion block is deleted from gateway/run.py — grep returns
    nothing (the expected end state)."""
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[2] / "gateway" / "run.py"
    text = src.read_text(encoding="utf-8")
    assert "demoted_for_kanban" not in text

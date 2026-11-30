"""Background-process notifications must never spawn an autonomous turn.

Background process events (watch matches, watch_disabled, completions) are
injected as synthetic internal message events — which start a new agent turn
when the target session is idle (including right after the user stopped the
agent). Evan 2026-11-30: kill and disable this synthetic rail; an external
wrapper reports progress via `hermes send -t` instead.
"""

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner


class _FakeAdapter:
    def __init__(self):
        self.calls = []
        self.config = type("Cfg", (), {"extra": {}})()

    async def handle_message(self, event):
        self.calls.append(event)


class _FakeSource:
    def __init__(self):
        from gateway.session import SessionSource

        self._src = SessionSource(
            platform=Platform.TELEGRAM,
            chat_id="-1004406953125",
            chat_type="group",
            thread_id="20426",
            user_id="8900123006",
            user_name="Evan",
        )

    def __getattr__(self, name):
        return getattr(self._src, name)


def _make_runner(adapter):
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._build_process_event_source = lambda evt: _FakeSource()
    return runner


@pytest.mark.parametrize("evt_type", ["watch_match", "watch_disabled", "completion"])
@pytest.mark.asyncio
async def test_process_notification_types_never_inject(evt_type):
    adapter = _FakeAdapter()
    runner = _make_runner(adapter)

    result = await runner._inject_watch_notification(
        "note", {"type": evt_type, "session_id": "p1"}
    )

    assert result is None
    # No synthetic message event reached the adapter -> no autonomous turn.
    assert adapter.calls == []


@pytest.mark.asyncio
async def test_async_delegation_completions_still_inject(monkeypatch):
    adapter = _FakeAdapter()
    runner = _make_runner(adapter)

    import gateway.wake as _wake

    monkeypatch.setattr(_wake, "adapter_supports_push", lambda a: True)

    result = await runner._inject_watch_notification(
        "[ASYNC DELEGATION COMPLETE — d1]",
        {"type": "async_delegation", "delegation_id": "d1"},
    )

    assert result is True
    assert len(adapter.calls) == 1

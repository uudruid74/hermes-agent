"""Watch-pattern notifications must never spawn an autonomous turn.

A background process with ``watch_patterns`` that matches output lines is
injected as a synthetic internal message event — which starts a new agent
turn when the target session is idle (including right after the user stopped
the agent). Watch hits are context-only signals; they should be staged as
one-shot sidecar notes that ride the next genuine user turn.

Regression: Evan 2026-11-30 — "something keeps waking Gopher in this topic
and its not messages."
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


class _FakeState:
    class Conversation:
        def __init__(self, notes):
            self.sidecar_notes = notes

    def __init__(self, notes=None):
        self.conversation = self.Conversation(list(notes or []))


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


def _make_runner(adapter, source, state, staged_notes):
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._build_process_event_source = lambda evt: source
    runner._peek_session_state = lambda session_key: state
    runner._set_pending_turn_sidecar_notes = lambda session_key, notes: staged_notes.append((session_key, notes))
    return runner


@pytest.mark.asyncio
async def test_watch_match_is_staged_not_injected(monkeypatch):
    adapter = _FakeAdapter()
    note = "[BACKGROUND CURATOR — persistent file changes made after your last turn.]"
    staged = []
    runner = _make_runner(adapter, _FakeSource(), _FakeState(), staged)

    result = await runner._inject_watch_notification(
        note, {"type": "watch_match", "parent_session_id": "s1"}
    )

    assert result is True
    # No synthetic message event reached the adapter -> no autonomous turn.
    assert adapter.calls == []
    # The note was staged for the session's next genuine user turn.
    assert len(staged) == 1
    session_key, notes = staged[0]
    assert session_key  # builds a real session key for the source
    assert notes == [note]


@pytest.mark.asyncio
async def test_watch_match_appends_to_existing_sidecar_notes(monkeypatch):
    adapter = _FakeAdapter()
    staged = []
    state = _FakeState(["existing-note"])
    runner = _make_runner(adapter, _FakeSource(), state, staged)

    result = await runner._inject_watch_notification(
        "watch-hit", {"type": "watch_match"}
    )

    assert result is True
    assert adapter.calls == []
    assert staged[0][1] == ["existing-note", "watch-hit"]


@pytest.mark.asyncio
async def test_non_watch_events_still_inject(monkeypatch):
    adapter = _FakeAdapter()
    staged = []
    runner = _make_runner(adapter, _FakeSource(), _FakeState(), staged)

    # The legacy injection path consults adapter_supports_push; force push
    # support so the fake adapter is used (not the api_server self-post).
    import gateway.wake as _wake

    monkeypatch.setattr(_wake, "adapter_supports_push", lambda a: True)

    result = await runner._inject_watch_notification(
        "completion text", {"type": "completion", "session_id": "x"}
    )

    assert result is True
    assert len(adapter.calls) == 1
    assert staged == []  # completions keep their existing delivery path

"""Cron FAILURE wakes must reach the OWNING agent, not only the human chat (t_7c62b568).

Spec (Evan, 2026-12-11): "The design decision is wrong. The README clearly
states cron waking the agent is an original goal, and the whole point."
README.md:17 lists "cron returns" among the wake triggers; until this card,
resolve_cron_wake_route woke ONLY journal crons, so a non-journal job failing
12 times in a row (gpu-guard-recorder, 04:19–06:08) never woke its owner —
a dead watchdog looked exactly like clean data.

Contracts pinned here:
1. A failed run fires a verified wake to the owning agent (user-turn wake
   carrying job name/id and the failure text).
2. NO double delivery: the confirmed wake REPLACES the chat alert; when the
   wake cannot fire, the chat alert is kept (the signal is never lost).
3. Success runs are never woken.
4. The job record shows the wake attempt and its result (audit).
5. Journal routing is untouched (covered by test_cron_wake_route.py).
"""
from __future__ import annotations

import subprocess as _real_subprocess

import pytest


@pytest.fixture(autouse=True)
def _no_live_wake(monkeypatch):
    """No test here may reach a real `hermes send` (same guard as the
    journal wake tests): faking cron.scheduler.subprocess.run is mandatory."""

    def blocked(*_a, **_kw):
        raise AssertionError(
            "wake test tried to run a real subprocess — fake "
            "cron.scheduler.subprocess.run before invoking a wake path"
        )

    monkeypatch.setattr(_real_subprocess, "run", blocked)


# ---------------------------------------------------------------------------
# Wake body: identity + failure text, bounded
# ---------------------------------------------------------------------------

def test_failure_wake_body_carries_job_identity_and_error():
    from cron.scheduler import _build_failure_wake_body, _wake_max_chars

    body = _build_failure_wake_body(
        {"id": "c949d1f7e001", "name": "gpu-guard-recorder"},
        "Script not found: gpu_log.sh",
    )
    assert "gpu-guard-recorder" in body
    assert "c949d1f7e001" in body
    assert "Script not found" in body
    assert "[cron-failure]" in body
    assert len(body) <= _wake_max_chars()


def test_failure_wake_body_bounded_for_huge_errors():
    from cron.scheduler import _build_failure_wake_body, _wake_max_chars

    body = _build_failure_wake_body(
        {"id": "j", "name": "n"}, "E" * (_wake_max_chars() * 3)
    )
    assert len(body) <= _wake_max_chars()


# ---------------------------------------------------------------------------
# wake_owner_on_failure: verified target or None
# ---------------------------------------------------------------------------

def test_failure_wake_fires_verified_cli_wake(monkeypatch, tmp_path):
    import subprocess

    calls = []

    def fake_run(argv, **kw):
        calls.append(list(argv))
        return subprocess.CompletedProcess(
            argv, 0, stdout='{"status": "delivered"}', stderr=""
        )

    monkeypatch.setattr("cron.scheduler.subprocess.run", fake_run)
    # The owner is resolved from the ACTIVE profile (get_active_profile_name
    # reads HERMES_HOME) — in production the scheduler fires under the owning
    # profile's home, so mirror that here.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profiles" / "gopher"))
    from cron.scheduler import wake_owner_on_failure

    target = wake_owner_on_failure(
        {"id": "j1", "name": "watchdog"}, "script exploded"
    )
    assert target == "gopher"
    assert calls, "the official CLI wake must run"
    assert calls[0][0:4] == ["hermes", "send", "-t", "gopher"]
    body = " ".join(calls[0][5:])
    assert "watchdog" in body and "script exploded" in body


def test_failure_wake_returns_none_when_cli_cannot_confirm(monkeypatch, tmp_path):
    import subprocess

    monkeypatch.setattr(
        "cron.scheduler.subprocess.run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 1, stdout="", stderr="boom"),
    )
    monkeypatch.setenv(
        "HERMES_HOME", str(tmp_path / "profiles" / "gopher")
    )
    from cron.scheduler import wake_owner_on_failure

    # No adapters/loop: the last-resort optimization is not a candidate.
    assert (
        wake_owner_on_failure({"id": "j1", "name": "w"}, "err", adapters=None, loop=None)
        is None
    )


def test_failure_wake_skipped_without_resolvable_target(monkeypatch):
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    monkeypatch.delenv("USERNAME", raising=False)
    monkeypatch.setattr("cron.scheduler._agent_dm_wake_target", lambda: "")
    from cron.scheduler import wake_owner_on_failure

    assert wake_owner_on_failure({"id": "j1", "name": "w"}, "err") is None


# ---------------------------------------------------------------------------
# run_one_job integration: wake REPLACES the chat alert on confirmed wake
# ---------------------------------------------------------------------------

def _patch_failure_pipeline(monkeypatch, *, success=False, error="boom"):
    """Wire run_one_job's collaborators; record wake + delivery + marks."""
    import cron.scheduler as s

    calls = {"deliver": [], "wakes": [], "marks": [], "finish": []}

    monkeypatch.setattr(
        s, "run_job",
        lambda job, *, defer_agent_teardown=None: (success, "out", "final", error),
    )
    monkeypatch.setattr(s, "save_job_output", lambda jid, out: f"/tmp/{jid}.txt")
    monkeypatch.setattr(
        s, "_deliver_result",
        lambda job, content, adapters=None, loop=None: calls["deliver"].append(content) or None,
    )
    monkeypatch.setattr(
        s, "mark_job_run",
        lambda jid, ok, err=None, delivery_error=None: calls["marks"].append((jid, ok, err)),
    )
    monkeypatch.setattr(
        s, "finish_execution", lambda eid, **kw: calls["finish"].append((eid, kw)),
    )
    return calls


def test_failed_run_wakes_owner_and_skips_chat_alert(monkeypatch):
    """Acceptance 1+2: the failure wake fires and the chat alert is NOT also
    delivered — one failure, one delivery (the wake IS the visible copy)."""
    import cron.scheduler as s

    calls = _patch_failure_pipeline(monkeypatch)
    monkeypatch.setattr(
        s, "wake_owner_on_failure",
        lambda job, error, *, adapters=None, loop=None: (
            calls["wakes"].append((job["id"], error)) or "gopher"
        ),
    )

    ok = s.run_one_job({"id": "jfail", "name": "watchdog", "deliver": "origin"})
    assert ok is True
    # Wake fired exactly once, chat alert never delivered.
    assert calls["wakes"] == [("jfail", "boom")]
    assert calls["deliver"] == []
    # Job record shows the wake attempt + its result (acceptance (c)).
    assert calls["marks"][0][1] is False
    assert "failure wake fired to gopher" in (calls["marks"][0][2] or "")
    # Ledger outcome is agent-visible.
    assert calls["finish"][0][1]["delivery_outcome"] == "woke_agent"


def test_failed_run_keeps_chat_alert_when_wake_cannot_fire(monkeypatch):
    """The signal is never lost: no wake -> the chat alert delivers exactly
    once, and the job record says so."""
    import cron.scheduler as s

    calls = _patch_failure_pipeline(monkeypatch)
    monkeypatch.setattr(
        s, "wake_owner_on_failure",
        lambda job, error, *, adapters=None, loop=None: (
            calls["wakes"].append((job["id"], error)) or None
        ),
    )

    ok = s.run_one_job({"id": "jfail2", "name": "watchdog", "deliver": "origin"})
    assert ok is True
    assert len(calls["wakes"]) == 1  # attempted
    assert len(calls["deliver"]) == 1  # chat alert kept — the only delivery
    assert calls["marks"][0][1] is False
    assert "failure wake did not fire" in (calls["marks"][0][2] or "")
    assert calls["finish"][0][1]["delivery_outcome"] != "woke_agent"


def test_successful_run_is_never_woken(monkeypatch):
    """Success stays on the chat path — no failure wake, no behavior change."""
    import cron.scheduler as s

    calls = _patch_failure_pipeline(monkeypatch, success=True, error=None)
    monkeypatch.setattr(
        s, "wake_owner_on_failure",
        lambda job, error, *, adapters=None, loop=None: (
            calls["wakes"].append((job["id"], error)) or "gopher"
        ),
    )

    ok = s.run_one_job({"id": "jok", "name": "watchdog", "deliver": "origin"})
    assert ok is True
    assert calls["wakes"] == []
    assert len(calls["deliver"]) == 1
    assert calls["finish"][0][1]["delivery_outcome"] != "woke_agent"


# ---------------------------------------------------------------------------
# Job-record note discipline (acceptance (c))
# ---------------------------------------------------------------------------

def test_success_mark_has_no_wake_note(monkeypatch):
    """The success path must never carry a failure-wake note in its record."""
    import cron.scheduler as s

    calls = _patch_failure_pipeline(monkeypatch, success=True, error=None)
    monkeypatch.setattr(
        s, "wake_owner_on_failure",
        lambda job, error, *, adapters=None, loop=None: None,
    )
    ok = s.run_one_job({"id": "jok2", "name": "t", "deliver": "origin"})
    assert ok is True
    jid, ok_flag, err = calls["marks"][0]
    assert ok_flag is True
    assert err is None or "failure wake" not in err

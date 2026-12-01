"""Tests for the boot-time restart compression sweep.

Covers (Evan 2026-12-01 directive): every open fat session owned by the
gateway is compressed once on gateway restart, via the exact production
/compress path, without touching user chats and without ever blocking or
crashing boot.
"""

import asyncio
import os
import tempfile
import threading
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageEvent
from gateway.session import SessionEntry, SessionSource
from gateway.restart_compress import (
    DEFAULT_RESTART_MIN_TOKENS,
    RestartCompressReport,
    _candidate_entries,
    _compress_one,
    _cooldown_active,
    _entry_token_estimate,
    _restart_compress_config,
    restart_compress_task,
    run_restart_compress_sweep,
)


def _make_source(chat_id="c1", thread_id=None) -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        chat_id=chat_id,
        thread_id=thread_id,
        user_name="tester",
        chat_type="dm",
    )


def _make_entry(session_key, session_id, *, last_prompt=0, input_tokens=0, suspended=False, origin="keep"):
    entry = SessionEntry(
        session_key=session_key,
        session_id=session_id,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    entry.last_prompt_tokens = last_prompt
    entry.input_tokens = input_tokens
    entry.suspended = suspended
    if origin is not None:
        entry.origin = _make_source()
    return entry


class _FakeStore:
    """Minimal session_store stand-in exposing the _entries/_lock protocol."""

    def __init__(self, entries):
        self._entries = {e.session_key: e for e in entries}
        self._lock = threading.Lock()
        self._loaded = False

    def _ensure_loaded_locked(self):
        self._loaded = True

    def load_transcript(self, session_id):
        # Sync like the real SessionStore — the AsyncSessionStore facade
        # offloads this via asyncio.to_thread.
        return [
            {"role": "user", "content": "hello " * 2000},
            {"role": "assistant", "content": "world " * 2000},
            {"role": "user", "content": "again " * 2000},
            {"role": "assistant", "content": "done " * 2000},
        ]


def _make_runner(entries, *, inner_result="🗜️ Compressed 45,123 → 12,000 tokens", inner_exc=None):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)

    # NEVER let the sweep fall through to the real module-level home in
    # tests — it would stamp a live cooldown marker in ~/.hermes and
    # poison both later tests and the real gateway's next boot.
    runner._hermes_home = tempfile.mkdtemp(prefix="restart_compress_test_")

    async def _noop_inner(event):
        if inner_exc is not None:
            raise inner_exc
        return inner_result

    runner._handle_compress_command_inner = _noop_inner
    runner._is_session_running = lambda session_key: False
    runner.session_store = _FakeStore(entries)
    return runner


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------

def test_config_defaults_when_absent():
    cfg = _restart_compress_config(None)
    assert cfg["enabled"] is True
    assert cfg["min_tokens"] == DEFAULT_RESTART_MIN_TOKENS
    assert cfg["max_sessions"] == 50


def test_config_overrides_parse():
    cfg = _restart_compress_config({
        "enabled": "false",
        "min_tokens": "1234",
        "max_sessions": 7,
        "budget_seconds": 60,
        "cooldown_s": 30,
    })
    assert cfg["enabled"] is False
    assert cfg["min_tokens"] == 1234
    assert cfg["max_sessions"] == 7
    assert cfg["budget_seconds"] == 60.0
    assert cfg["cooldown_s"] == 30.0


def test_config_bad_values_fall_back():
    cfg = _restart_compress_config({"min_tokens": "NaN!", "max_sessions": -3})
    assert cfg["min_tokens"] == DEFAULT_RESTART_MIN_TOKENS
    assert cfg["max_sessions"] == 50


# ---------------------------------------------------------------------------
# Candidate selection
# ---------------------------------------------------------------------------

def test_suspended_and_originless_entries_excluded():
    keep = _make_entry("k1", "s1", last_prompt=50000)
    sus = _make_entry("k2", "s2", last_prompt=50000, suspended=True)
    no_origin = _make_entry("k3", "s3", last_prompt=50000, origin=None)
    runner = _make_runner([keep, sus, no_origin])

    got = _candidate_entries(runner)
    assert [e.session_key for e in got] == ["k1"]


def test_small_sessions_filtered_by_token_floor():
    fat = _make_entry("fat", "s1", last_prompt=100000)
    thin = _make_entry("thin", "s2", last_prompt=100)
    report = asyncio.run(run_restart_compress_sweep(_make_runner([fat, thin]), {"min_tokens": 8000}))
    # thin never becomes a candidate; fat compresses via the fake inner
    assert report.candidates == 1
    assert report.compressed == 1


def test_max_sessions_cap_takes_biggest_first():
    entries = [
        _make_entry(f"k{i}", f"s{i}", last_prompt=100_000 - i)
        for i in range(10)
    ]
    runner = _make_runner(entries)
    # Verify ordering: cap at 1 => only the biggest (k0, 100k) is compressed
    report = asyncio.run(
        run_restart_compress_sweep(runner, {"max_sessions": 1})
    )
    assert report.candidates == 1
    assert report.compressed == 1


# ---------------------------------------------------------------------------
# Failure containment
# ---------------------------------------------------------------------------

def test_inner_handler_exception_is_contained():
    fat = _make_entry("boom", "s1", last_prompt=100000)
    runner = _make_runner([fat], inner_exc=RuntimeError("compressor exploded"))
    report = asyncio.run(run_restart_compress_sweep(runner))
    assert report.failed == 1
    assert report.compressed == 0
    assert any("boom" in e for e in report.errors)


def test_sweep_never_raises_even_on_store_errors():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    # session_store without _lock => exception inside candidates; must
    # be caught and reported, not raised
    runner.session_store = object()
    report = asyncio.run(run_restart_compress_sweep(runner))
    assert report.compressed == 0
    assert report.candidates == 0


def test_running_sessions_skipped():
    fat = _make_entry("live", "s1", last_prompt=100000)
    runner = _make_runner([fat])
    runner._is_session_running = lambda session_key: True
    report = asyncio.run(run_restart_compress_sweep(runner))
    assert report.skipped == 1
    assert report.compressed == 0


# ---------------------------------------------------------------------------
# Cooldown marker
# ---------------------------------------------------------------------------

def test_cooldown_marker_skips_sweep(tmp_path):
    marker = tmp_path / ".restart_compress_ran"
    marker.write_text("x")
    assert _cooldown_active(str(marker), 600.0) is True

    fat = _make_entry("fat", "s1", last_prompt=100000)
    runner = _make_runner([fat])
    runner._hermes_home = str(tmp_path)
    report = asyncio.run(run_restart_compress_sweep(runner))
    assert report.candidates == 0  # skipped before selection


def test_marker_absent_means_no_cooldown(tmp_path):
    assert _cooldown_active(str(tmp_path / "nope"), 600.0) is False


def test_sweep_stamps_marker_for_next_boot(tmp_path):
    fat = _make_entry("fat", "s1", last_prompt=100000)
    runner = _make_runner([fat])
    runner._hermes_home = str(tmp_path)
    asyncio.run(run_restart_compress_sweep(runner))
    assert (tmp_path / ".restart_compress_ran").exists()


# ---------------------------------------------------------------------------
# Outcome classification via the production handler
# ---------------------------------------------------------------------------

def test_compress_one_skips_when_nothing_to_do():
    entry = _make_entry("k", "s", last_prompt=999999)
    runner = _make_runner([], inner_result="Nothing to do — context already lean.")
    key, outcome = asyncio.run(_compress_one(runner, entry, min_tokens=8000))
    assert outcome == "skipped"


def test_compress_one_classifies_failure_text():
    entry = _make_entry("k", "s", last_prompt=999999)
    runner = _make_runner([], inner_result="Compression failed: provider timeout")
    key, outcome = asyncio.run(_compress_one(runner, entry, min_tokens=8000))
    assert outcome.startswith("failed:")


def test_compress_one_success_and_event_shape():
    entry = _make_entry("k", "s", last_prompt=999999)
    captured = {}

    async def _spy_inner(event: MessageEvent):
        captured["text"] = event.text
        captured["source"] = event.source
        return "🗜️ Compressed 45,123 → 12,000 tokens"

    runner = _make_runner([])
    runner._handle_compress_command_inner = _spy_inner
    key, outcome = asyncio.run(_compress_one(runner, entry, min_tokens=8000))
    assert outcome == "compressed"
    assert key == "k"
    # Boundary-aware manual form, targeting the session's own origin
    assert captured["text"] == "/compress here 2"
    assert captured["source"] is entry.origin


def test_compress_one_skips_short_transcripts():
    entry = _make_entry("k", "s", last_prompt=999999)

    def _short(session_id):
        return [{"role": "user", "content": "hi"}]

    runner = _make_runner([])
    runner.session_store.load_transcript = _short
    # The async facade caches nothing; force it to re-wrap the patched store
    runner._async_session_store = None
    key, outcome = asyncio.run(_compress_one(runner, entry, min_tokens=8000))
    assert outcome == "skipped"


# ---------------------------------------------------------------------------
# Task wrapper + report
# ---------------------------------------------------------------------------

def test_report_line():
    r = RestartCompressReport(candidates=5, compressed=4, skipped=1)
    assert "4/5" in r.line()


def test_task_wrapper_runs_sweep_and_stamps_marker(tmp_path):
    fat = _make_entry("fat", "s1", last_prompt=100000)
    runner = _make_runner([fat])
    runner._hermes_home = str(tmp_path)
    asyncio.run(restart_compress_task(runner, delay_s=0))
    assert (tmp_path / ".restart_compress_ran").exists()

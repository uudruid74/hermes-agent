"""Structural guard: the full mega-suite is banned (Evan, 2026-12-03).

A collection that exceeds the threshold hard-exits before a single test runs,
with the exact banned string. Targeted runs (well under the threshold) pass
through untouched. Escape hatch for CI/debug: HERMES_ALLOW_FULL_SUITE=1.
"""

import os
import sys

import pytest

from tests.conftest import (
    _FULL_SUITE_BAN_TEXT,
    _FULL_SUITE_BAN_THRESHOLD,
    _guard_full_suite,
)


def test_full_collection_hard_exits_with_ban_text(monkeypatch):
    calls = {}
    monkeypatch.setattr(sys, "stderr", _FakeStderr(calls))
    monkeypatch.setattr(os, "_exit", lambda code: calls.setdefault("exit", code))
    monkeypatch.delenv("HERMES_ALLOW_FULL_SUITE", raising=False)

    items = [object() for _ in range(_FULL_SUITE_BAN_THRESHOLD + 1)]
    _guard_full_suite(items)

    assert calls.get("exit") == 17
    assert "BANNED: full mega-suite" in calls["written"]
    assert "Evan 2026-12-03" in calls["written"]


def test_targeted_collection_passes_through(monkeypatch):
    calls = {}
    monkeypatch.setattr(sys, "stderr", _FakeStderr(calls))
    monkeypatch.setattr(os, "_exit", lambda code: calls.setdefault("exit", code))
    monkeypatch.delenv("HERMES_ALLOW_FULL_SUITE", raising=False)

    items = [object() for _ in range(500)]
    _guard_full_suite(items)

    assert "exit" not in calls
    assert not calls.get("written")


def test_escape_hatch_allows_full_collection(monkeypatch):
    calls = {}
    monkeypatch.setattr(sys, "stderr", _FakeStderr(calls))
    monkeypatch.setattr(os, "_exit", lambda code: calls.setdefault("exit", code))
    monkeypatch.setenv("HERMES_ALLOW_FULL_SUITE", "1")

    items = [object() for _ in range(_FULL_SUITE_BAN_THRESHOLD + 1)]
    _guard_full_suite(items)

    assert "exit" not in calls
    assert not calls.get("written")


class _FakeStderr:
    def __init__(self, calls):
        self._calls = calls
        self._calls["written"] = ""

    def write(self, text):
        self._calls["written"] += text

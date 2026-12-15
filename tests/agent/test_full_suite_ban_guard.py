"""Structural guard: the full mega-suite is banned (Evan, 2026-12-03).

Ban is by INVOCATION SHAPE (fires in pytest_configure, before collection):
zero positional args (bare ``pytest``) or any positional arg resolving to the
tests root → hard exit 17 before a single test collects. The post-filter
collection-count check remains as a backstop for glob-expanded shapes like
``pytest tests/*/``. No escape hatch (Evan 2026-12-04: the next person who
runs it successfully gets fired).
"""

import os
import sys

from tests.conftest import (
    _FULL_SUITE_BAN_TEXT,
    _FULL_SUITE_BAN_THRESHOLD,
    _guard_full_suite,
    _guard_full_suite_invocation,
    _hard_exit_full_suite,
)


class _FakeStderr:
    def __init__(self, calls):
        self._calls = calls
        self._calls["written"] = ""

    def write(self, text):
        self._calls["written"] += text


def _capture(monkeypatch):
    calls = {}
    monkeypatch.setattr(sys, "stderr", _FakeStderr(calls))
    monkeypatch.setattr(os, "_exit", lambda code: calls.setdefault("exit", code))
    return calls


def _assert_ban(calls):
    assert calls.get("exit") == 17
    assert "BANNED: full mega-suite" in calls["written"]
    assert "Evan 2026-12-03" in calls["written"]
    assert "NO override" in calls["written"]


# ── Invocation-shape ban (the primary gate) ──


def test_bare_pytest_zero_args_is_banned(monkeypatch, tmp_path):
    root = tmp_path / "tests"
    root.mkdir()
    calls = _capture(monkeypatch)
    _guard_full_suite_invocation([], root)
    _assert_ban(calls)


def test_flag_only_invocation_is_banned(monkeypatch, tmp_path):
    """`pytest -q` / `pytest --tb=no` / `pytest -x -q` — flags-only, no
    path — collects the whole repo and must hard-exit instantly (zephyr's
    38s leak). invocation_params.args contains flags too, so filter first."""
    root = tmp_path / "tests"
    root.mkdir()
    calls = _capture(monkeypatch)
    for flags in (["-q"], ["--tb=no"], ["-x", "-q"]):
        calls = _capture(monkeypatch)
        _guard_full_suite_invocation(flags, root)
        _assert_ban(calls)


def test_repo_root_path_is_banned(monkeypatch, tmp_path):
    """`pytest .` / `pytest <repo-abs>` — same whole-repo walk as tests root."""
    root = tmp_path / "tests"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    for shape in (".", str(tmp_path)):
        calls = _capture(monkeypatch)
        _guard_full_suite_invocation([shape], root)
        _assert_ban(calls)


def test_positional_tests_arg_is_banned(monkeypatch, tmp_path):
    root = tmp_path / "tests"
    root.mkdir()
    monkeypatch.chdir(tmp_path)  # resolve() is CWD-relative, like a real run
    for shape in ("tests", "tests/", "./tests", str(root)):
        calls = _capture(monkeypatch)
        _guard_full_suite_invocation([shape], root)
        _assert_ban(calls)


# ── neo's cases a–f (2026-12-15): the loophole he actually ran through ──
# `pytest tests/agent/ tests/run_agent/` (~5k collected, under the 10k
# backstop) sailed through the pre-2026-12-15 shape ban because only the
# tests ROOT was shape-banned. These pin the "files, never trees" rule.


def test_single_suite_dir_is_banned(monkeypatch, tmp_path):
    """(a) `pytest tests/agent/` alone — one suite dir, dies like the root."""
    root = tmp_path / "tests"
    (root / "agent").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    calls = _capture(monkeypatch)
    _guard_full_suite_invocation(["tests/agent/"], root)
    _assert_ban(calls)


def test_two_subdirs_combo_is_banned(monkeypatch, tmp_path):
    """(b) neo's exact invocation shape: two suite dirs, each under the
    count backstop — must die on shape, before collection."""
    root = tmp_path / "tests"
    (root / "agent").mkdir(parents=True)
    (root / "run_agent").mkdir()
    monkeypatch.chdir(tmp_path)
    calls = _capture(monkeypatch)
    _guard_full_suite_invocation(["tests/agent/", "tests/run_agent/"], root)
    _assert_ban(calls)


def test_file_passes_through(monkeypatch, tmp_path):
    """(c) explicit test file — the only collection shape that runs."""
    root = tmp_path / "tests"
    (root / "agent").mkdir(parents=True)
    (root / "agent" / "test_x.py").touch()
    monkeypatch.chdir(tmp_path)
    calls = _capture(monkeypatch)
    _guard_full_suite_invocation(["tests/agent/test_x.py"], root)
    assert "exit" not in calls
    assert not calls.get("written")


def test_file_with_node_id_passes_through(monkeypatch, tmp_path):
    """(d) `file::node` selectors are still a file path — pass."""
    root = tmp_path / "tests"
    (root / "agent").mkdir(parents=True)
    (root / "agent" / "test_x.py").touch()
    monkeypatch.chdir(tmp_path)
    calls = _capture(monkeypatch)
    _guard_full_suite_invocation(
        ["tests/agent/test_x.py::test_ban_guard_closes_subdir_seam"], root
    )
    assert "exit" not in calls
    assert not calls.get("written")


def test_nested_suite_dir_is_banned(monkeypatch, tmp_path):
    """(e) nested dir under a suite — `tests/agent/lsp` — dies; the rule is
    directory ⇒ die, so no depth re-opens the seam."""
    root = tmp_path / "tests"
    (root / "agent" / "lsp").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    calls = _capture(monkeypatch)
    _guard_full_suite_invocation(["tests/agent/lsp"], root)
    _assert_ban(calls)


def test_no_env_override_for_dir_shapes(monkeypatch, tmp_path):
    """(f) the shape ban never consults the environment — same contract as
    the count backstop (no escape hatch, Evan 2026-12-04)."""
    root = tmp_path / "tests"
    (root / "agent").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_ALLOW_FULL_SUITE", "1")
    calls = _capture(monkeypatch)
    _guard_full_suite_invocation(["tests/agent/"], root)
    _assert_ban(calls)


def test_positional_absolute_tests_arg_is_banned(monkeypatch, tmp_path):
    root = tmp_path / "tests"
    root.mkdir()
    calls = _capture(monkeypatch)
    _guard_full_suite_invocation([str(root)], root)
    _assert_ban(calls)


def test_positional_symlinked_tests_arg_is_banned(monkeypatch, tmp_path):
    root = tmp_path / "tests"
    root.mkdir()
    link = tmp_path / "linked_tests"
    try:
        link.symlink_to(root, target_is_directory=True)
    except OSError:
        import pytest

        pytest.skip("symlinks unsupported on this platform")
    calls = _capture(monkeypatch)
    _guard_full_suite_invocation([str(link)], root)
    _assert_ban(calls)


def test_targeted_paths_pass_through(monkeypatch, tmp_path):
    """Explicit test FILES pass through — the only shape that runs ("files,
    never trees", Evan 2026-12-15). Directory args die (see the tree-ban
    cases); only a .py file, optionally with a ::node id, is targeted."""
    root = tmp_path / "tests"
    root.mkdir()
    calls = _capture(monkeypatch)
    for shape in (
        "tests/agent/test_x.py",
        f"{root}/agent/test_memory_recall_tool_pair.py",
    ):
        calls.clear()
        _guard_full_suite_invocation([shape], root)
        assert "exit" not in calls
        assert not calls.get("written")


def test_flags_are_not_positionals_and_do_not_trip_ban(monkeypatch, tmp_path):
    """--ignore / -m / -x / --deselect are option flags, consumed before
    invocation_params.args; they never appear as positionals, and a targeted
    path stays targeted even with filtering flags present."""
    root = tmp_path / "tests"
    root.mkdir()
    calls = _capture(monkeypatch)
    _guard_full_suite_invocation(
        ["tests/agent/test_x.py", "--ignore=tests/integration", "-m", "not integration"],
        root,
    )
    assert "exit" not in calls
    assert not calls.get("written")


def test_garbage_path_argument_is_ignored(monkeypatch, tmp_path):
    root = tmp_path / "tests"
    root.mkdir()
    calls = _capture(monkeypatch)
    _guard_full_suite_invocation(["no-such-path-anywhere"], root)
    assert "exit" not in calls
    assert not calls.get("written")


# ── Count backstop (insurance for glob-expanded shapes) ──


def test_full_collection_backstop_hard_exits(monkeypatch):
    calls = _capture(monkeypatch)
    items = [object() for _ in range(_FULL_SUITE_BAN_THRESHOLD + 1)]
    _guard_full_suite(items)
    _assert_ban(calls)


def test_targeted_collection_backstop_passes(monkeypatch):
    calls = _capture(monkeypatch)
    items = [object() for _ in range(500)]
    _guard_full_suite(items)
    assert "exit" not in calls
    assert not calls.get("written")


def test_no_override_exists_even_with_env_set(monkeypatch):
    """The guard has no escape hatch: setting any env var does not bypass it."""
    calls = _capture(monkeypatch)
    monkeypatch.setenv("HERMES_ALLOW_FULL_SUITE", "1")
    items = [object() for _ in range(_FULL_SUITE_BAN_THRESHOLD + 1)]
    _guard_full_suite(items)
    _assert_ban(calls)


def test_shared_hard_exit_helper(monkeypatch):
    calls = _capture(monkeypatch)
    _hard_exit_full_suite()
    _assert_ban(calls)

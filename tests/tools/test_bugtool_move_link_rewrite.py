"""Resolving a bug must keep the wiki consistent with the move.

A bug file lives at `bugs/pending/<slug>.md` and every doc that references it
links `[[…bugs/pending/<slug>]]`. `bugtool resolve` moved the FILE and left
every inbound link pointing at the vacated path — 12 dead links in the
2026-12-14 wiki audit traced to two such moves, and the class regenerated on
every resolve. The move is now the point of truth: links are retargeted and
both directory INDEX files follow it.
"""
import importlib.util
import threading
import time
from pathlib import Path

BUGTOOL_PATH = Path(__file__).parents[2] / "scripts" / "bugtool.py"

BUG_TEXT = """---
title: "mirror twin test bug"
type: "bug"
status: "pending"
date: "2026-01-02"
filed_by: "gopher"
assignee: "neo"
summary: "The mirror writes a byte-identical assistant-role twin."
---

# mirror twin test bug

## Description

Something is wrong
"""


def load_bugtool(monkeypatch, tmp_path):
    projects_root = tmp_path / "projects"
    state_root = tmp_path / "state"
    monkeypatch.setenv("BUGTOOL_PROJECTS_ROOT", str(projects_root))
    monkeypatch.setenv("BUGTOOL_STATE_ROOT", str(state_root))
    spec = importlib.util.spec_from_file_location(
        f"bugtool_link_test_{threading.get_ident()}_{time.monotonic_ns()}", BUGTOOL_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, projects_root


def build_vault(projects_root: Path):
    slug = "2026-01-02-mirror-twin"
    bugs = projects_root / "demo" / "bugs"
    pending = bugs / "pending"
    resolved = bugs / "resolved"
    pending.mkdir(parents=True)
    resolved.mkdir(parents=True)
    (pending / f"{slug}.md").write_text(BUG_TEXT, encoding="utf-8")
    (pending / "INDEX.md").write_text(
        "# Index — bugs/pending\n\n_2 files_\n\n"
        f"- **[[bugs/pending/{slug}]]** — The mirror writes a byte-identical assistant-role twin.\n"
        "- **[[bugs/pending/2026-01-03-other]]** — Another bug.\n",
        encoding="utf-8",
    )
    (resolved / "INDEX.md").write_text(
        "# Index — bugs/resolved\n\n_0 files_\n\n", encoding="utf-8"
    )
    note = projects_root / "demo" / "note.md"
    note.write_text(
        f"Stage 1: [[wiki/Projects/demo/bugs/pending/{slug}]] (precondition)\n"
        f"Relative form: [[bugs/pending/{slug}|the twin]]\n"
        f"Prose mention of bugs/pending/{slug} stays as history.\n",
        encoding="utf-8",
    )
    return slug, pending / f"{slug}.md", bugs, note


def test_move_retargets_links_and_refreshes_both_indexes(monkeypatch, tmp_path):
    module, projects_root = load_bugtool(monkeypatch, tmp_path)
    slug, bug_file, bugs, note = build_vault(projects_root)
    target = bugs / "resolved" / bug_file.name

    module.move_bug_file(bug_file, target)

    assert target.exists() and not bug_file.exists()

    note_text = note.read_text(encoding="utf-8")
    assert f"[[wiki/Projects/demo/bugs/resolved/{slug}]]" in note_text
    assert f"[[bugs/resolved/{slug}|the twin]]" in note_text
    assert f"bugs/pending/{slug}" not in note_text.replace(
        f"Prose mention of bugs/pending/{slug} stays as history.", ""
    )
    # prose is history, not a link — left alone
    assert f"Prose mention of bugs/pending/{slug} stays as history." in note_text

    pending_index = (bugs / "pending" / "INDEX.md").read_text(encoding="utf-8")
    assert slug not in pending_index
    assert "_1 files_" in pending_index

    resolved_index = (bugs / "resolved" / "INDEX.md").read_text(encoding="utf-8")
    assert f"[[bugs/resolved/{slug}]]" in resolved_index
    assert "_1 files_" in resolved_index


def test_index_row_carries_the_frontmatter_summary(monkeypatch, tmp_path):
    module, projects_root = load_bugtool(monkeypatch, tmp_path)
    slug, bug_file, bugs, _ = build_vault(projects_root)

    module.move_bug_file(bug_file, bugs / "resolved" / bug_file.name)

    row = [
        line for line in (bugs / "resolved" / "INDEX.md").read_text(encoding="utf-8").split("\n")
        if slug in line
    ]
    assert row and "byte-identical assistant-role twin" in row[0]

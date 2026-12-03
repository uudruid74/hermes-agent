"""Terminal progress previews split ``&&`` into per-line-capped stages.

Evan, 2026-12-03: the single-line preview truncated the whole command at 40
characters, so ``cd /home/ekl/.hermes/hermes-agent && grep ...`` rendered as
``cd /home/ekl/.hermes/hermes-agent && ...`` — the directory and none of the
work. Display only: the executed command is never rewritten.
"""

from gateway.run import _split_command_segments, _terminal_preview_block


def test_cd_and_work_both_visible():
    cmd = "cd /home/ekl/.hermes/hermes-agent && grep -rn 'verify' scripts/"
    out = _terminal_preview_block(cmd, 40)
    lines = out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("cd /home/ekl/.hermes")
    assert lines[1].startswith("grep -rn")
    assert all(len(ln) <= 40 for ln in lines)


def test_quoted_and_is_not_a_segment_boundary():
    cmd = 'grep -rn "a && b" file.txt'
    assert _split_command_segments(cmd) == [cmd]


def test_single_stage_unchanged_shape():
    cmd = "sqlite3 /home/ekl/.hermes/kanban/kanban.db 'SELECT 1'"
    out = _terminal_preview_block(cmd, 40)
    assert out.count("\n") == 0
    assert out.endswith("...")
    assert len(out) == 40


def test_real_newlines_are_segments():
    cmd = "cd /tmp\nls -la"
    assert _split_command_segments(cmd) == ["cd /tmp", "ls -la"]


def test_surplus_stages_collapse_to_a_count():
    cmd = "a && b && c && d && e"
    out = _terminal_preview_block(cmd, 40)
    assert out.splitlines() == ["a", "b", "c", "... (+2 more)"]


def test_empty_command_is_safe():
    assert _terminal_preview_block("", 40) == ""
    assert _split_command_segments("") == []

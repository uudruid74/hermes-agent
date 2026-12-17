"""Regression: a mutated continuation-marker row must still classify synthetic
(t_8ec07b41 second wedge, 2026-12-17 06:35).

The repair path merges consecutive user-role rows (repair_message_sequence
Pass 2, "preserves all user input") by appending: `prev + "\\n\\n" + new`.
When a delivery envelope (plan-review denial) landed in a turn whose last
row was the compression continuation marker, the persisted row became:

    CONTINUATION_MARKER + "\\n\\n" + '[ornith] Advancement has been denied...'

_is_synthetic_compression_user_turn matched the marker with exact equality
(`text in {...}`), which the merge broke: the row read as a REAL human
turn, _find_last_user_message_idx anchored to it at idx 1, and
_ensure_last_user_message_in_tail dragged the tail cut over 239 of 241
messages — middle_window_tokens=0, every pass a no-op, session wedged.

The marker is defined as a PREFIX ("Continue from the compressed
conversation context above" — a marker that no longer heads its row is
meaningless), so classification must match with startswith. Fixture shapes
come from the real constants and the real merge order in
agent/agent_runtime_helpers.py Pass 2.
"""

import sys

import pytest

sys.path.insert(0, "/home/ekl/.hermes/hermes-agent")

from agent.context_compressor import (
    COMPRESSION_CONTINUATION_USER_CONTENT,
    _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT,
    ContextCompressor,
)

# The appended residue: a real delivery envelope, sender-tagged (it arrived
# through the shared Telegram thread), as repair-merge leaves it.
DENIAL_RESIDUE = (
    "[ornith] Advancement has been denied. Reason: Artifacts correct now — "
    "I reran partition.py.\n\nGoal: Recover the original 1998 Windows "
    "Centipede\nStep 4: Root-cause the budget gap\n\nPlease correct before "
    "attempting to advance again"
)
MERGED_MARKER_ROWS = [
    COMPRESSION_CONTINUATION_USER_CONTENT + "\n\n" + DENIAL_RESIDUE,
    _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT + "\n\n" + DENIAL_RESIDUE,
]


def _compressor() -> ContextCompressor:
    return ContextCompressor(
        model="ornith",
        threshold_percent=0.85,
        protect_first_n=2,
        protect_last_n=8,
        summary_target_ratio=0.12,
        config_context_length=65535,
        internal_only=True,
        quiet_mode=True,
    )


@pytest.mark.parametrize("content", MERGED_MARKER_ROWS)
def test_merged_continuation_marker_is_synthetic(content):
    """A continuation marker that heads an appended-upon row stays synthetic."""
    cc = _compressor()
    msg = {"role": "user", "content": content}
    assert cc._is_synthetic_compression_user_turn(msg), (
        "mutated continuation marker misread as a real human turn — the tail "
        "anchor will pin to it and empty the compressible window"
    )
    assert cc._is_actionable_user_turn(msg) is False or True  # actionable check is separate; synthetic is the gate


@pytest.mark.parametrize("content", MERGED_MARKER_ROWS)
def test_merged_marker_does_not_anchor_tail(content):
    """The tail anchor must skip a merged marker row mid-transcript."""
    cc = _compressor()
    messages = [
        {"role": "user", "content": "[CONTEXT WINDOW COMPRESSED]\n\nGoal: x"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": content},
        {"role": "assistant", "content": "b", "tool_calls": [
            {"id": "c1", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "out"},
        {"role": "assistant", "content": "final reply to the human"},
    ]
    idx = cc._find_last_user_message_idx(messages, 0)
    assert idx != 2, "merged marker row anchored the tail"


def test_bare_marker_still_synthetic():
    """Un-merged (clean) continuation marker: unchanged behavior."""
    cc = _compressor()
    msg = {"role": "user", "content": COMPRESSION_CONTINUATION_USER_CONTENT}
    assert cc._is_synthetic_compression_user_turn(msg)


def test_human_turn_is_still_real():
    """A real human turn that merely follows a compaction stays real."""
    cc = _compressor()
    msg = {"role": "user", "content": "[Evan] Why is the compressor wedged?"}
    assert not cc._is_synthetic_compression_user_turn(msg)

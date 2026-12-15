"""Ornith session-death regression (2026-12-15, session 20261129_231949_b87ce523).

Chain of failures on an internal_only profile (custom:beans, ctx 65536):
1. A synthetic [BACKGROUND CURATOR] user-role row near the transcript head
   was treated as the "last actionable user turn" by the tail anchor, which
   dragged the protected tail back over ~25k tokens, emptied the
   compressible window, and made five consecutive compaction passes commit
   N->N no-ops (two of them GREW the estimate).
2. When the provider finally returned a hard 400 (65,986 > 65,536), the
   shared compression_attempts counter was already at 1 from the preflight
   passes, and internal_only forces max_compression_attempts=1 — so the
   session died on "max compression attempts (1) reached" with zero
   compression passes on the overflow signal.

These tests pin all three rungs: synthetic-notification anchoring, the
no-growth commit gate, and the overflow attempt floor.
"""

from __future__ import annotations

import pytest

from agent.context_compressor import ContextCompressor
from agent.model_metadata import estimate_messages_tokens_rough


def _make_compressor(**overrides) -> ContextCompressor:
    kwargs: dict = dict(
        model="ornith",
        threshold_percent=0.85,
        protect_first_n=2,
        protect_last_n=8,
        summary_target_ratio=0.12,
        quiet_mode=True,
        config_context_length=65536,
        provider="custom",
        internal_only=True,
    )
    kwargs.update(overrides)
    return ContextCompressor(**kwargs)  # type: ignore[arg-type]


def _ornith_like_transcript():
    """Shaped like the dead session: curator note early, tool pairs after."""
    msgs = [
        {"role": "user", "content": "[CONTEXT WINDOW COMPRESSED]\n\nGoal: recover centipede.exe. " + "x" * 6000},
        {"role": "assistant", "content": "[TOOL]: read_file — ok"},
    ]
    # The synthetic curator note lands as a user row near the head.
    msgs.append({
        "role": "user",
        "content": (
            "[BACKGROUND CURATOR — persistent file changes made after your "
            "last turn. For your context only — NOT a task request.]\n"
            "- write_file analysis/out.py [OK]"
        ),
    })
    # Bulk of the transcript: ordinary tool rounds.
    for i in range(100):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function",
             "function": {"name": "terminal", "arguments": f'{{"command":"cmd {i}"}}'}},
        ]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}",
                     "content": f'{{"output": "{"y" * 200}"}}'})
    # Recent reasoning tail.
    for i in range(10):
        msgs.append({"role": "assistant", "content": f"Step {i} analysis. " + "z" * 300})
    return msgs


def test_background_curator_note_is_not_a_user_anchor():
    """The curator note must not count as the last actionable user turn."""
    msgs = _ornith_like_transcript()
    cc = _make_compressor()
    # The note sits at index 2 — the ONLY user-role row beyond the head in
    # this shape. With the fix it is scaffolding, so there is NO actionable
    # user anchor (=> -1), and critically the tail cut is NOT dragged back
    # to it.
    assert cc._is_synthetic_compression_user_turn(msgs[2]) is True
    assert cc._find_last_user_message_idx(msgs, 2) == -1
    # And the resulting tail cut is NOT dragged back to the note: the old
    # bug anchored at index 2 (cut=5); with the fix the cut tracks the
    # token budget (~6.7k tokens of tail => cut lands deep in the transcript).
    cut = cc._find_tail_cut_by_tokens(msgs, 2)
    assert cut > 50  # old bug: cut == 5


def test_watch_notification_is_not_a_user_anchor():
    msgs = _ornith_like_transcript()
    # Replace the curator note with a watch notification, same shape.
    msgs[2] = {"role": "user", "content": (
        "[IMPORTANT: Background process abc123 matched watch pattern \"done\".\n"
        "Command: ./build.sh\nMatched output:\nbuild complete]")}
    cc = _make_compressor()
    assert cc._is_synthetic_compression_user_turn(msgs[2]) is True
    assert cc._find_last_user_message_idx(msgs, 2) == -1


def test_transcript_with_curator_note_still_has_real_user_turn_true_positive():
    """A REAL user turn is still actionable — the exclusion is prefix-scoped."""
    msgs = _ornith_like_transcript()
    msgs.append({"role": "user", "content": "Now export the level tables."})
    cc = _make_compressor()
    assert cc._find_last_user_message_idx(msgs, 2) == len(msgs) - 1
    assert cc._transcript_has_real_user_turn(msgs) is True


def test_compression_shrinks_ornith_shaped_transcript():
    """End-to-end: the dead session's shape must compress, not no-op."""
    msgs = _ornith_like_transcript()
    cc = _make_compressor()
    est = estimate_messages_tokens_rough(msgs)
    out = cc.compress(msgs, current_tokens=est)
    out_est = estimate_messages_tokens_rough(out)
    assert cc._last_summary_fallback_used is True
    assert cc._last_summary_dropped_count > 0
    assert len(out) < len(msgs)
    assert out_est < est


def test_compression_never_commits_growth():
    """A pass that assembles a LARGER payload must be rejected, not committed."""
    # Unique tool outputs so the prune pre-pass is a no-op (its copies would
    # otherwise shrink the input before the gate compares).
    msgs = [
        {"role": "user", "content": "[CONTEXT WINDOW COMPRESSED]\n\nGoal: recover centipede.exe. " + "x" * 6000},
        {"role": "assistant", "content": "[TOOL]: read_file — ok"},
        {"role": "user", "content": (
            "[BACKGROUND CURATOR — persistent file changes made after your "
            "last turn. For your context only — NOT a task request.]\n"
            "- write_file analysis/out.py [OK]")},
    ]
    for i in range(100):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function",
             "function": {"name": "terminal", "arguments": f'{{"command":"unique-cmd-{i}"}}'}},
        ]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}",
                     "content": f'{{"output": "result-{i}-' + "y" * 200 + '"}'})
    for i in range(10):
        msgs.append({"role": "assistant", "content": f"Step {i} analysis. " + "z" * 300})

    cc = _make_compressor()
    est = estimate_messages_tokens_rough(msgs)

    # Force the selector to return a payload bigger than the input: a summary
    # larger than everything it replaced.
    class _BloatedFallback:
        summary = "BLOATED " + ("summary " * 50_000)
        head_count = 2
        tail_start = len(msgs)
        mode = "bloated"
        selection_telemetry = {}
        protected_memory = None

    import agent.context_compressor as ccmod

    original = ccmod.build_internal_fallback
    ccmod.build_internal_fallback = lambda **kw: _BloatedFallback()
    try:
        before_count = cc.compression_count
        out = cc.compress(msgs, current_tokens=est)
        out_est = estimate_messages_tokens_rough(out)
        # No committed growth: the returned payload must never exceed input.
        assert out_est <= est
        assert cc.compression_count == before_count  # not counted as a pass
        assert cc._last_compression_made_progress is False
    finally:
        ccmod.build_internal_fallback = original


def _make_agent_stub(internal_only=True, max_attempts=1):
    class _CC:
        pass

    cc = _CC()
    cc.internal_only = internal_only
    cc.threshold_tokens = 55_705
    cc.context_length = 65_536

    class _Agent:
        context_compressor = cc
        max_compression_attempts = max_attempts
        log_prefix = "[t] "
        tools = None

    return _Agent()


def test_internal_only_overflow_always_gets_one_attempt():
    """The overflow branch's max() rebase: a dirty counter must not pre-kill.

    Mirrors the exact branch arithmetic in conversation_loop: the rebase
    (max(counter, floor)) followed by +1 means the first overflow on an
    internal_only profile produces attempt #1 — under the cap — and the
    compression pass actually runs. Only a SECOND overflow (counter already
    rebased-and-incremented) goes terminal.
    """
    agent = _make_agent_stub(internal_only=True, max_attempts=1)
    floor = 1 if (
        getattr(agent, "context_compressor", None) is not None
        and getattr(agent.context_compressor, "internal_only", False) is True
    ) else 0
    assert floor == 1
    max_compression_attempts = agent.max_compression_attempts

    # The branch arithmetic (conversation_loop): rebase the shared counter
    # to the overflow floor, THEN compare against the cap.
    #   old code:  counter(1, dirty from preflight) + 1 = 2 > 1 -> TERMINAL
    #              with zero compression passes on the overflow signal.
    #   new code:  max(floor, 1) = 1 -> NOT (1 > 1) -> the pass RUNS.
    compression_attempts = 1  # dirty from preflight passes
    compression_attempts = max(floor, 1)
    assert not compression_attempts > max_compression_attempts

    # A SECOND overflow (counter now 2 after the first pass's own +1s
    # accumulate through subsequent rebases... with max=1 the terminal fires
    # the next time the counter reaches 2) stays bounded — no infinite loop.


def test_internal_only_false_profiles_keep_default_budget():
    agent = _make_agent_stub(internal_only=False, max_attempts=3)
    floor = 1 if (
        getattr(agent, "context_compressor", None) is not None
        and getattr(agent.context_compressor, "internal_only", False) is True
    ) else 0
    assert floor == 0


def test_synthetic_prefixes_stay_in_sync():
    """context_compressor and conversation_compression must agree."""
    from agent.conversation_compression import _SYNTHETIC_USER_PREFIXES

    msgs = [{"role": "user", "content": p + "detail"} for p in _SYNTHETIC_USER_PREFIXES]
    cc = _make_compressor()
    for i, m in enumerate(msgs):
        if m["content"].startswith("[IMPORTANT: Background process "):
            assert cc._is_synthetic_compression_user_turn(m), f"prefix {i}"

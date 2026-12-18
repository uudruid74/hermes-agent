"""Regression: the 2.2s overflow→compress→retry compaction loop must be
impossible (t_8ec07b41 fourth wedge, 2026-12-17 18:14).

Ornith's live session death-looped for 11+ minutes (1,094 compression
passes, ~2.2s cadence): API 400 (request 66,405 > 65,536) → compress
no-progress → restart → identical 400, forever. Three cooperating defects:

1. CLASSIFICATION: the max-iterations notice ("You've reached the maximum
   number of tool-calling iterations allowed...", appended as a user row by
   chat_completion_helpers when the turn loop caps out) reads as a real
   human turn. It sat at idx 2 of a 142-row transcript, so the tail anchor
   pinned the cut there and the compressible window was 2 rows — nothing
   removable, every pass a no-op.

2. RETRY ACCOUNTING: the overflow branch restarts the request with
   ``restart_with_compressed_messages`` and comments "Count compression
   restarts toward the retry limit" — but ``retry_count`` (and
   ``TurnRetryState``) are re-initialized at the top of EVERY API-call
   block, so the increment is dead accounting. The loop is unbounded.

3. FIT VERDICT: the restart is justified by ``_request_fits_now``, which
   trusts the LOCAL estimate (images at a flat 1,500 tokens each) over the
   PROVIDER's just-reported request size (66,405 > 65,536). When the
   provider just measured the request over the window and the pass removed
   nothing, "the local estimate says it fits" is not evidence.

Each test below reproduces one defect from the real emitter shapes.
"""

import sys

import pytest

sys.path.insert(0, "/home/ekl/.hermes/hermes-agent")

from agent.context_compressor import ContextCompressor
from agent.synthetic_user_rows import is_delivery_envelope_user_turn

# Real emitter: agent/chat_completion_helpers.py — the max-iterations
# summary-forcing notice appended to `messages` as a user row.
MAX_ITERATIONS_NOTICE = (
    "You've reached the maximum number of tool-calling iterations allowed. "
    "Please provide a final response summarizing what you've found and "
    "accomplished so far, without calling any more tools."
)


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


# ── Defect 1: classification ─────────────────────────────────────────────

def test_max_iterations_notice_is_synthetic():
    """The iteration-limit notice is runtime scaffolding, not user intent."""
    cc = _compressor()
    msg = {"role": "user", "content": MAX_ITERATIONS_NOTICE}
    assert cc._is_synthetic_compression_user_turn(msg), (
        "max-iterations notice misread as a real human turn — the tail "
        "anchor will pin to it"
    )


def test_max_iterations_notice_does_not_anchor_tail():
    """A transcript whose newest non-synthetic-shape user row is the notice
    must still compress: the tail anchor must skip it."""
    cc = _compressor()
    rows = [
        {"role": "user", "content": "[CONTEXT WINDOW COMPRESSED]\n\nGoal: recover centipede"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": MAX_ITERATIONS_NOTICE},
    ]
    for i in range(120):
        if i % 3 == 0:
            rows.append({
                "role": "assistant",
                "content": "working",
                "tool_calls": [{"id": f"c{i}", "function": {"name": "terminal", "arguments": "{}"}}],
            })
        else:
            rows.append({
                "role": "tool",
                "tool_call_id": f"c{i - 1}",
                "content": f"output {i} " + "x" * 300,
            })
    import copy
    out = cc.compress(copy.deepcopy(rows), current_tokens=58692)
    assert len(out) < len(rows), (
        f"compress() no-opped ({len(rows)} -> {len(out)}) on a notice-anchored "
        f"transcript — window still pinned to the iteration notice"
    )


# ── Defect 2: retry accounting ────────────────────────────────────────────

def test_compression_restart_counter_survives_api_call_reset():
    """The overflow-restart exhaustion counter must be a turn-scoped agent
    attribute, not the per-API-call ``retry_count`` local (which is reset at
    the top of every API-call block — conversation_loop, the block that
    initializes ``retry_count = 0`` and ``TurnRetryState()`` before each
    request). Consecutive zero-removal overflow restarts must reach a
    terminal state."""
    from agent.conversation_compression import (
        compression_restart_exhausted,
        record_compression_restart,
        reset_compression_restarts,
    )
    agent = type("A", (), {})()
    reset_compression_restarts(agent)
    for i in range(2):
        exhausted = record_compression_restart(agent, removed_messages=0)
        assert not exhausted, f"exhausted early at restart {i + 1}"
    assert record_compression_restart(agent, removed_messages=0), (
        "3rd consecutive zero-removal overflow restart must exhaust (cap=3)"
    )
    # A restart that actually removes messages resets the streak.
    reset_compression_restarts(agent)
    record_compression_restart(agent, removed_messages=0)
    record_compression_restart(agent, removed_messages=0)
    assert not record_compression_restart(agent, removed_messages=5), (
        "a restart that removed messages must reset the exhaustion streak"
    )
    assert not compression_restart_exhausted(agent)


# ── Defect 3: the fit verdict ─────────────────────────────────────────────

def test_fit_verdict_cannot_overrule_provider_measurement():
    """When the provider just measured the request over the window and the
    pass removed nothing, the local estimate must not justify a retry."""
    from agent.turn_context import overflow_retry_decides

    # Provider said 66,405 > 65,535; local estimate 64,900 "fits";
    # pass removed nothing → no retry.
    assert not overflow_retry_decides(
        provider_request_tokens=66405,
        context_length=65535,
        local_request_estimate=64900,
        orig_len=142,
        new_len=142,
    ), "local estimate must not overrule a fresh provider overflow measurement"
    # But a pass that actually removed messages may retry.
    assert overflow_retry_decides(
        provider_request_tokens=66405,
        context_length=65535,
        local_request_estimate=64900,
        orig_len=142,
        new_len=129,
    )
    # And when the provider's own number now fits, retry is correct.
    assert overflow_retry_decides(
        provider_request_tokens=63000,
        context_length=65535,
        local_request_estimate=64900,
        orig_len=142,
        new_len=142,
    )

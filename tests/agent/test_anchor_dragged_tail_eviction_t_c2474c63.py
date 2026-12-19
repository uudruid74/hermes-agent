"""t_c2474c63 round 3 — the unbounded tail anchor must not make an active
turn uncompressable (0-chunk in-place path must still evict).

Ornith 2026-12-19 07:51:01 (session 20261219_042714_1cddb87c), post-gateway-
restart build: provider 400 at 65,988 > 65,536; recovery pass logged
messages=272, middle_window_tokens=0, protected_tail_tokens=42,675 (65% of
the window), total_duration_ms=11 — the tail anchor
(_ensure_last_user_message_in_tail) walked the cut back to the turn's user
row at index 2, so 270 of 272 rows became "protected tail", the middle was
empty, the empty-window early return handed back a prune-only transcript,
and the caller's zero-removal gate aborted before anything could shrink.
The turn died: "Cannot compress further."

Fix: on the empty-window path the compressor now digests the protected
tail's OLDER tool pairs (the same rung Phase-4 applies to assembled
tails), keeping the most recent pairs verbatim — the transcript
materially shrinks and the commit-time provider-authority verdict decides
fit.

This file reproduces zephyr's exact probe shape: last actionable user row
at index 2, ~270 rows / heavy tail behind it, window 65,535.
"""

import json
import math

from agent.context_compressor import ContextCompressor

WINDOW = 65535


def _rough_tokens(messages):
    return sum(
        math.ceil(len(str(m.get("content", ""))) / 4)
        for m in messages
    )


def _build_anchor_dragged_transcript():
    """Zephyr's probe shape: [0] compaction summary (synthetic user),
    [1] assistant ack, [2] the actionable user turn, then ~270 rows of the
    turn's own agentic tool run (user/assistant/tool cycles)."""
    msgs = [
        {"role": "user", "content": "[CONTEXT WINDOW COMPRESSED]\n\nGoal: ThreeJS centipede port. Keep going."},
        {"role": "assistant", "content": "[understood, continuing the port]"},
        {"role": "user", "content": "What the fuck are you talking about?  If compression left 210 messages in place, then it is broken! Fix the eviction path now."},
    ]
    turn = 0
    while len(msgs) < 272:
        turn += 1
        size = 2600 if turn % 3 else 5200
        msgs.append({"role": "assistant", "content": "step: " + ("x" * 120), "tool_calls": [
            {"id": "call_%d" % turn, "type": "function",
             "function": {"name": "terminal",
                          "arguments": json.dumps({"command": "make test %d" % turn})}}]})
        msgs.append({"role": "tool", "tool_call_id": "call_%d" % turn,
                     "tool_name": "terminal",
                     "content": "output " + ("y" * size)})
    return msgs


class TestAnchorDraggedTailMustEvict:
    def _compressor(self):
        c = ContextCompressor(
            model="ornith", threshold_percent=0.85, protect_first_n=2,
            protect_last_n=8, quiet_mode=True,
        )
        c.internal_only = True
        c.context_length = WINDOW
        c.threshold_tokens = int(WINDOW * 0.85)
        return c

    def test_zero_chunk_pass_materially_shrinks(self):
        c = self._compressor()
        msgs = _build_anchor_dragged_transcript()
        assert len(msgs) >= 270  # zephyr's probe shape: ~270-row turn run
        out = c.compress(list(msgs), current_tokens=_rough_tokens(msgs))
        tel = getattr(c, "_last_compression_telemetry", {}) or {}
        # The 0-chunk path must NOT hand back a prune-only transcript.
        assert tel.get("failure_class") != "empty_post_handoff_window", (
            "empty-window path must attempt tail eviction, not skip"
        )
        # Material eviction actually happened.
        assert len(out) < len(msgs), (
            f"active window must shrink: {len(msgs)} -> {len(out)}"
        )
        assert _rough_tokens(out) < _rough_tokens(msgs)

    def test_active_user_row_and_recent_pairs_survive(self):
        c = self._compressor()
        msgs = _build_anchor_dragged_transcript()
        out = c.compress(list(msgs), current_tokens=_rough_tokens(msgs))
        # The actionable user row (index 2) survives verbatim — the active
        # task must never be summarized away.
        assert any(
            m.get("role") == "user"
            and "If compression left 210 messages" in str(m.get("content", ""))
            for m in out
        ), "the actionable user turn must survive compaction"
        # The most recent tool pairs stay verbatim (working state).
        last_tool = [m for m in msgs if m.get("role") == "tool"][-1]
        assert any(
            m.get("role") == "tool" and m.get("content") == last_tool["content"]
            for m in out
        ), "the most recent tool result must stay verbatim"

    def test_collapsed_result_fits_window(self):
        # zephyr's acceptance: the post-compression assembled request fits
        # the configured window (rough request estimate incl. overhead).
        c = self._compressor()
        msgs = _build_anchor_dragged_transcript()
        out = c.compress(list(msgs), current_tokens=_rough_tokens(msgs))
        # Rough request estimate with a system-prompt + tools allowance —
        # the same overhead class the provider counts.
        overhead = 12000  # generous fixed allowance for sys prompt + schemas
        assert _rough_tokens(out) + overhead < WINDOW, (
            f"assembled request must fit: {_rough_tokens(out)} + {overhead} vs {WINDOW}"
        )

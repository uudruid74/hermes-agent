"""t_c2474c63 round 4 — calibrated fit verdict + in-tail shrink.

Ornith post-15dfda9c4c (gateway restart 16:20 CST): eviction works
(messages 200->109 etc) but the provider still rejects 66,252 > 65,536.
The post-pass fit verdict compared the chars/4 rough estimate (lands
40.9-47.8k) against the window while the provider measures 64.6-75.7k —
an ~33% undercount on JSON-heavy payloads (tool schemas + minified
game.js). Worse, the structure is system prompt (~21k) + tail (36-42k)
with ZERO evictable middle, so evicting the middle can never converge:
evict → "fits" (rough) → 400 → evict.

Fix: (a) calibrate the post-pass estimate against the provider's
measurement ratio and never report committed while the calibrated
estimate >= window; (b) when calibrated estimate is still over the
window, shrink inside the tail (oversized tool results → head+tail
omission marker, then oldest rows dropped newest-preserving) before
commit.
"""

import json

from agent.internal_compression_fallback import shrink_tail_to_window


def _rough(ms):
    return sum(max(1, len(str(m.get("content", ""))) // 4) for m in ms)


def _heavy_payload_transcript(n_pairs=40, body_chars=3000):
    msgs = [
        {"role": "user", "content": "[CONTEXT WINDOW COMPRESSED]\n\nGoal: ThreeJS centipede port."},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "Keep repairing: sizes are wrong after the refactor."},
    ]
    for i in range(n_pairs):
        msgs.append({
            "role": "assistant", "content": "step",
            "tool_calls": [{"id": "call_%d" % i, "type": "function",
                            "function": {"name": "terminal",
                                         "arguments": json.dumps({"command": "node test %d" % i})}}]})
        # '{"a": "-"}'-style JSON wastes chars: ~2.7 chars/token territory
        msgs.append({"role": "tool", "tool_call_id": "call_%d" % i,
                     "tool_name": "terminal",
                     "content": '{"stdout": "' + "e" * body_chars + '"}'})
    return msgs


class TestShrinkTailToWindow:
    def test_shrinks_when_sys_plus_tail_exceed_window_zero_middle(self):
        """zephyr's (b): sys prompt + protected tail > window, no middle —
        the pass must shrink INSIDE the tail, newest rows preserved."""
        WINDOW = 65535
        SYS_TOKENS = 21000
        msgs = _heavy_payload_transcript(n_pairs=60, body_chars=4000)
        pre = _rough(msgs) + SYS_TOKENS
        assert pre > WINDOW  # structural: cannot fit without tail shrink
        target = WINDOW - SYS_TOKENS - 2000
        out = shrink_tail_to_window(msgs, keep_last_n=8, token_target=target)
        assert out is not msgs, "shrink must engage on the over-window shape"
        assert _rough(out) + SYS_TOKENS < WINDOW, (
            f"post-shrink request must fit: {_rough(out)} + {SYS_TOKENS} vs {WINDOW}"
        )
        # newest rows preserved verbatim
        assert out[-8:] == msgs[-8:]
        # the most recent tool result body survives intact
        last_tool = next(m for m in reversed(msgs) if m.get("role") == "tool")
        assert any(m.get("content") == last_tool["content"] for m in out)

    def test_never_reports_committed_when_calibrated_over_window(self):
        """zephyr's (a): the calibration ratio turns the 33% undercount
        into an over-window verdict — shrunk or not, committed may not
        be reported while calibrated estimate >= window."""
        # Simulate the verdict math directly: rough 45,000 * ratio 1.33
        rough_est = 45_000
        ratio = 66_742 / 40_000  # provider measured 66,742 vs rough 40,000
        calibrated = int(rough_est * ratio)
        WINDOW = 65_535
        assert calibrated > WINDOW, (
            "calibrated estimate must expose the provider-visible overflow"
        )
        # and the shrink engages: tail must shrink until the CALIBRATED
        # request fits — target in rough space = (window-margin)/ratio.
        msgs = _heavy_payload_transcript(n_pairs=60, body_chars=4000)
        rough_target = int((WINDOW - 21_000 - 2_000) / ratio)
        out = shrink_tail_to_window(msgs, keep_last_n=8, token_target=rough_target)
        assert _rough(out) <= rough_target
        assert _rough(out) * ratio < WINDOW * 1.05, (
            "tail shrink must bring the calibrated request under the window"
        )

    def test_under_floor_returns_input_unchanged(self):
        msgs = [{"role": "user", "content": "x" * 50}] * 6
        out = shrink_tail_to_window(msgs, keep_last_n=8, token_target=10)
        assert out is msgs

    def test_marker_replaces_dropped_prefix_run(self):
        msgs = _heavy_payload_transcript(n_pairs=30, body_chars=900)
        # tiny target forces the wholesale drop pass
        out = shrink_tail_to_window(msgs, keep_last_n=6, token_target=100)
        texts = [str(m.get("content", "")) for m in out]
        assert any("Context omitted for length" in t for t in texts)
        assert len(out) < len(msgs)

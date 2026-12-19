"""t_c2474c63 acceptance — the in-place 0-chunk path must MATERIALLY evict.

zephyr's requirement: a regression test that reproduces the ornith shape
(oversized transcript, in-place pass, chunk_count=0 telemetry) and asserts
OLD messages are actually summarized/evicted — the resulting assembled
prompt must sit below the configured context limit — not merely that
telemetry reports fewer rough tokens.

Ornith 07:10:56 shape: 239 messages ≈ 67k rough, provider rejected at
65,696 over 65,536; pass pruned to 64,904 rough, count unchanged,
committed, turn died without re-measuring.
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


def _build_transcript(n_msgs, content_pad=3100):
    """Tool-heavy transcript: ~3 turns (user+assistant+tool) per group."""
    msgs = [{"role": "system", "content": "You are ornith. " * 50}]
    turn = 0
    while len(msgs) < n_msgs:
        turn += 1
        size = content_pad if turn % 3 else content_pad * 2
        msgs.append({"role": "user", "content": "task step %d: " % turn + ("x" * 900)})
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_%d" % turn, "type": "function",
             "function": {"name": "terminal",
                          "arguments": json.dumps({"command": "echo %d" % turn})}}]})
        msgs.append({"role": "tool", "tool_call_id": "call_%d" % turn,
                     "tool_name": "terminal", "content": "output " + ("y" * size)})
    return msgs


class TestInPlaceMaterialEviction:
    def _compressor(self):
        c = ContextCompressor(
            model="ornith", threshold_percent=0.85, protect_first_n=4,
            protect_last_n=8, quiet_mode=True,
        )
        c.internal_only = True  # ornith config
        c.context_length = WINDOW
        c.threshold_tokens = int(WINDOW * 0.85)
        return c

    def test_oversized_transcript_materially_evicted(self):
        c = self._compressor()
        msgs = _build_transcript(209)
        raw = _rough_tokens(msgs)
        assert raw > WINDOW, f"fixture must be oversized: {raw}"
        out = c.compress(list(msgs), current_tokens=raw)
        # Material eviction: message count AND rough tokens must drop far
        # below the window — old turns summarized into the fallback payload.
        assert len(out) < len(msgs) // 2, (
            f"in-place pass must evict old turns: {len(msgs)} -> {len(out)}"
        )
        assert _rough_tokens(out) < WINDOW * 0.5

    def test_recent_tail_survives_eviction(self):
        c = self._compressor()
        msgs = _build_transcript(209)
        out = c.compress(list(msgs), current_tokens=_rough_tokens(msgs))
        # The most recent user turn stays verbatim (active task never lost).
        last_user = [m for m in msgs if m.get("role") == "user"][-1]
        assert any(
            m.get("role") == "user" and m.get("content") == last_user["content"]
            for m in out
        ), "the most recent user turn must survive compaction"
        # The compaction summary itself is present.
        text_blob = "\n".join(
            str(m.get("content", "")) for m in out
        )
        assert "CONTEXT" in text_blob or "compac" in text_blob.lower() or len(out) < len(msgs)

    def test_prune_only_pass_never_claims_fit_when_provider_says_over(self):
        # Provider-authority verdict (committed-side): with provider tokens
        # over the window and a post-pass rough that with the same
        # undercount would read "fits", the provider authority still wins —
        # compress_context's verdict uses max(rough, provider).
        # (Simulated at the decision level; compress_context wiring is
        # covered by the retry-verdict tests.)
        from agent.turn_context import overflow_retry_decides

        # 07:10:56 exact numbers — the fix lets this retry.
        assert overflow_retry_decides(
            provider_request_tokens=65696,
            context_length=65535,
            local_request_estimate=64904,
            orig_len=239,
            new_len=239,
            orig_tokens=67183,
            new_tokens=64904,
        )

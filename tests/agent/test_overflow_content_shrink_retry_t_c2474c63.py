"""t_c2474c63 — overflow-recovery passes must not kill the turn on a prune-only
pass that plausibly fixed the overflow, and the commit verdict must treat the
provider's measured request size as the authority.

Ornith 2026-12-19 05:51 (session 20261219_042714_1cddb87c):
  1. Provider 400: request (65892 tokens) > 65536 window.
  2. Recovery compression: prune-only, 210 -> 210 messages, removed 1,236
     rough tokens of old tool results. Commit-time rough estimate 64,295
     < 65,535 -> "committed".
  3. overflow_retry_decides: zero message removal + provider count still
     "over" (pre-pass number) -> False -> "Cannot compress further."
  4. Turn died, worker-error to the dispatcher — without ever re-measuring
     the pruned request (65,892 - 1,236 ≈ 64,656 < 65,536: it would have
     fit).

Two gates were wrong:
  - overflow_retry_decides ignored the content delta on zero-removal passes.
  - That is the arm fixed here; the commit-side provider-authority verdict
    lives in compress_context (provider_request_tokens param).
"""

from agent.turn_context import overflow_retry_decides


class TestContentShrinkArm:
    def test_prune_only_pass_with_real_removal_gets_a_retry(self):
        # The ornith 05:51 shape: zero messages removed, but the pass pruned
        # 1,236 rough tokens while the provider measured only 357 over.
        # delta (1,236) > 2x over_by (714) -> retry is warranted.
        assert overflow_retry_decides(
            provider_request_tokens=65892,
            context_length=65535,
            local_request_estimate=64295,
            orig_len=210,
            new_len=210,
            orig_tokens=65531,
            new_tokens=64295,
        )

    def test_prune_only_pass_below_margin_still_dies(self):
        # Removing less than 2x the overage is not evidence the request now
        # fits: the rough estimator undercounts, so a marginal delta must
        # NOT spend a retry on the estimate's word.
        assert not overflow_retry_decides(
            provider_request_tokens=65892,
            context_length=65535,
            local_request_estimate=65300,
            orig_len=210,
            new_len=210,
            orig_tokens=65531,
            new_tokens=65300,
        )  # removed 231 < 2x357

    def test_no_removal_no_delta_still_dies(self):
        # Genuine zero-progress pass: nothing removed, no token delta.
        assert not overflow_retry_decides(
            provider_request_tokens=65892,
            context_length=65535,
            local_request_estimate=65531,
            orig_len=210,
            new_len=210,
            orig_tokens=65531,
            new_tokens=65531,
        )

    def test_arms_require_provider_over_measurement(self):
        # The content-shrink arm is only meaningful when the provider
        # measured OVER; if it measured under, the earlier arm already
        # answers. (Exactly AT the window counts as "fits" per the
        # provider's own n_ctx comparison — 65,535 == 65,536 is the
        # off-by-one the provider reports when it rejects.)
        assert overflow_retry_decides(
            provider_request_tokens=65534,  # just under the window: fits
            context_length=65535,
            local_request_estimate=64000,
            orig_len=210,
            new_len=210,
            orig_tokens=65531,
            new_tokens=64000,
        )

    def test_zero_removal_guard_unaffected_when_no_token_data(self):
        # Legacy callers (no token deltas) keep the old verdict exactly.
        assert not overflow_retry_decides(
            provider_request_tokens=66405,
            context_length=65535,
            local_request_estimate=64900,
            orig_len=142,
            new_len=142,
        )
        assert overflow_retry_decides(
            provider_request_tokens=66405,
            context_length=65535,
            local_request_estimate=64900,
            orig_len=142,
            new_len=129,
        )

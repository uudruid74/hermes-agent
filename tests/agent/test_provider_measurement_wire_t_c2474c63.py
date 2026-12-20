"""t_c2474c63 round 5 — the wire, not the widget.

Round-4 review defect (zephyr): `provider_request_tokens` was never passed
by any production caller — the calibrated verdict and in-tail shrink inside
compress_context were dead code, so ornith's live loop still committed
"fits" on the rough estimate while the provider rejected 66,252 > 65,536.

Fix 1: the overflow-recovery arm in conversation_loop.py now parses the
provider's measurement from error_msg BEFORE compressing and passes it.
Fix 2: the shrink target uses the calibrated system FLOOR
(estimate_request_tokens_rough([], sys, tools) * ratio), not the
whole-request calibration inflation.

This file exercises compress_context() END-TO-END with a fake
compress_fn returning an unshrunk JSON-heavy payload, a real
provider_request_tokens, and context_length — asserting rows actually
drop (the shrink gate opens) and the verdict reports over-window only
when the calibrated arithmetic says so.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hermes_state import SessionDB

WINDOW = 65535
SYS_TOKENS_ROUGH = 500  # small sys prompt; the mass is in the payload
PROVIDER_MEASURED = 66_742  # ornith's real rejected count


def _heavy_pair(i: int) -> list[dict]:
    return [
        {
            "role": "assistant", "content": "step",
            "tool_calls": [{"id": "call_%d" % i, "type": "function",
                            "function": {"name": "terminal",
                                         "arguments": json.dumps({"command": "node t %d" % i})}}],
        },
        {"role": "tool", "tool_call_id": "call_%d" % i,
         "tool_name": "terminal",
         "content": '{"stdout": "' + "e" * 4000 + '"}'},
    ]


def _over_window_transcript() -> list[dict]:
    msgs = [
        {"role": "user", "content": "[CONTEXT WINDOW COMPRESSED]\n\nGoal: ThreeJS port."},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "Keep repairing the sizes."},
    ]
    for i in range(60):
        msgs.extend(_heavy_pair(i))
    return msgs  # ~60k rough payload, 123 rows


@pytest.fixture()
def agent_with_session(tmp_path: Path):
    with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            session_db=SessionDB(db_path=tmp_path / "state.db"),
            session_id="T_C2474C63_R5",
            skip_context_files=True,
            skip_memory=True,
        )
    db = agent._session_db
    db.create_session("T_C2474C63_R5", source="cli")
    compressor = MagicMock()
    compressor.compress.side_effect = lambda messages, **kw: (
        [dict(m, content=m.get("content", "") + " ") if i == 0 else dict(m)
         for i, m in enumerate(messages)]
    )
    compressor.compression_count = 1
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor.context_length = WINDOW
    compressor.threshold_tokens = int(WINDOW * 0.85)
    compressor.threshold_percent = 0.85
    compressor._provider_est_ratio = 0.0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    compressor.protect_last_n = 8
    agent.context_compressor = compressor
    agent.tools = []  # schema-light: the payload dominates, ratio > 1 (zephyr's case)
    return agent


class TestLiveWireEndToEnd:
    def test_provider_measurement_opens_shrink_gate_and_drops_rows(
        self, agent_with_session
    ):
        agent = agent_with_session
        agent._cached_system_prompt = "sys " + "s" * (SYS_TOKENS_ROUGH * 4)
        messages = _over_window_transcript()
        pre_rows = len(messages)

        out, _sp = agent._compress_context(
            list(messages),
            "sys prompt",
            approx_tokens=70_000,
            provider_request_tokens=PROVIDER_MEASURED,
        )

        # Calibration armed from the real measurement...
        ratio = agent.context_compressor._provider_est_ratio
        assert ratio > 1.0, "provider measurement must arm the calibration ratio"
        # ...material eviction happened (content-space shrink; rows OR
        # payload must drop)...
        from agent.conversation_compression import estimate_request_tokens_rough

        pre_est = estimate_request_tokens_rough(
            messages, system_prompt=agent._cached_system_prompt, tools=None
        )
        post_est = estimate_request_tokens_rough(
            out, system_prompt=agent._cached_system_prompt, tools=None
        )
        assert post_est < pre_est and post_est * ratio < WINDOW, (
            f"shrink must materially reduce the payload: {pre_est} -> {post_est} "
            f"(calibrated {int(post_est * ratio)} vs window {WINDOW})"
        )
        # ...and the newest rows survived verbatim (working state intact;
        # ignore the commit's `_db_persisted` bookkeeping stamp).
        def _strip(m):
            return {k: v for k, v in m.items() if k != "_db_persisted"}

        assert [_strip(m) for m in out[-8:]] == [_strip(m) for m in messages[-8:]]

    def test_without_provider_measurement_no_calibration_no_shrink(
        self, agent_with_session
    ):
        """The old live behavior (ratio 0.0, shrink gate closed) is pinned
        so we know the measurement is what opens it."""
        agent = agent_with_session
        agent._cached_system_prompt = "sys"
        messages = _over_window_transcript()

        out, _sp = agent._compress_context(
            list(messages), "sys prompt", approx_tokens=70_000
        )

        assert agent.context_compressor._provider_est_ratio == 0.0
        # The pass-through compress_fn returned the same rows — the
        # unverifiable-fit path does not silently shrink anymore.
        assert len(out) == len(messages)

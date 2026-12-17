"""Regression: peer-agent wake/plan-notice envelopes must not anchor the tail
(t_8ec07b41 residual, 2026-12-17).

ornith's live session wedged: its newest user-role row was a plan-review
delivery envelope ('[ornith] Advancement has been denied. Reason: ...'),
sender-tagged because the wake arrived through the shared Telegram thread.
_is_synthetic_compression_user_turn treated it as a REAL human turn, so
_ensure_last_user_message_in_tail (#10896) pinned the tail cut to index 2,
the compressible window collapsed to 3 rows, and every compression pass
returned the transcript unchanged — a permanent no-op wedge (compress()
honest; the caller gates fire correctly; the WINDOW is the casualty).

Zephyr's dump-based repro (210 rows) missed it because the dump included
the RESUME turn at idx 201 — a late REAL user anchor. The live transcript
at 04:40 had none.

The fixture shapes come from the REAL emitters:
- gateway/mention_wake.py:280 `Incoming message from {who} follows:` —
  the tell/mention wake envelope
- tools/plan_binding_adapter.py:1255 `Advancement has been denied. Reason: `
- tools/plan_binding_adapter.py:1262/1273 `Task {id} Step {n} Approved by {rev}` +
  `Now complete Step {n}`
- tools/plan_binding_adapter.py:1406/1409 `Task ... auto-approved.` /
  `Now complete Step ...`
- tools/plan_binding_adapter.py:1415 `Step {n} summary submitted. Pause and wait for verification.`

And gateway/run.py:16164 sender-prefixes EVERY shared-thread inbound message
as `[profile] `, so each shape can arrive with an optional `[profile] ` tag.
"""

import copy
import json

import pytest

from agent.context_compressor import ContextCompressor
try:
    from agent.synthetic_user_rows import strip_sender_tag
except ImportError:
    def strip_sender_tag(text):
        return text

try:  # real emitter shapes, when the gateway module imports cleanly
    from gateway.mention_wake import _REPLY_HANDLE_FOLLOW_UP  # noqa: F401
    HAVE_MENTION_WAKE = True
except Exception:  # pragma: no cover
    HAVE_MENTION_WAKE = False

WAKE_ENVELOPE = (
    "Incoming message from zephyr follows:\n"
    "---\n"
    "RESUME — context wall cleared. Run: plan(command=\"continue\")\n"
    "---\n"
    "If a reply is required, mention zephyr."
)
DENY_NOTICE = (
    "Advancement has been denied. Reason: Disassembly ACCEPTED — measured: "
    "308,912 insns. Don't redo it.\n\n"
    "Goal: Recover the original 1998 Windows Centipede\n"
    "Step 4: Root-cause the budget gap\n\n"
    "Please correct before attempting to advance again"
)
APPROVE_NOTICE = (
    "Task t_65211a59 Step 5 Approved by zephyr. Now complete Step 6\n\n"
    "Goal: Root-cause the budget gap\n\n"
    "Step 6: Fix the cause\n\n"
    "Please work this step and when this step is complete, use plan to advance to the next"
)
AUTO_APPROVE_NOTICE = (
    "Task t_65211a59 Step 3 auto-approved. Now complete Step 4"
)
SUMMARY_PAUSE_NOTICE = (
    "Step 6 summary submitted. Pause and wait for verification."
)

TAGGED = lambda body: f"[ornith] {body}"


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


@pytest.mark.parametrize(
    "body",
    [
        WAKE_ENVELOPE,
        DENY_NOTICE,
        APPROVE_NOTICE,
        AUTO_APPROVE_NOTICE,
        SUMMARY_PAUSE_NOTICE,
    ],
    ids=["wake", "deny", "approve", "auto-approve", "summary-pause"],
)
@pytest.mark.parametrize("tagged", [False, True], ids=["untagged", "sender-tagged"])
def test_plan_and_wake_envelopes_are_synthetic(body, tagged):
    """All delivery envelopes — tagged or not — classify synthetic."""
    cc = _compressor()
    msg = {"role": "user", "content": TAGGED(body) if tagged else body}
    assert cc._is_synthetic_compression_user_turn(msg), (
        f"delivery envelope misread as a real user turn: {body[:60]!r}"
    )


def test_real_human_turn_is_not_synthetic():
    """A sender-tagged HUMAN message must stay real — the tag strips, the
    human text doesn't match an envelope prefix."""
    cc = _compressor()
    msg = {"role": "user", "content": "[Evan] What happened to the compressor?"}
    assert not cc._is_synthetic_compression_user_turn(msg)


def _ornith_like_transcript(n_middle: int = 197):
    """Live-state shape: handoff head + deny-notice at idx 2 + long
    tool-heavy middle + NO late real user turn."""
    rows = [
        {"role": "user", "content": "[CONTEXT WINDOW COMPRESSED]\n\nGoal: recover centipede"},
        {"role": "assistant", "content": "[TOOL]: patch — ok"},
    ]
    rows.append({"role": "user", "content": TAGGED(DENY_NOTICE)})
    for i in range(n_middle):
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
                "content": f"tool output {i} " + "x" * 400,
            })
    return rows


def test_envelope_tail_does_not_wedge_compression():
    """The production no-op: transcript whose newest user row is an envelope
    must still compress — the tail anchor must skip the envelope and use the
    latest REAL turn (or find none and let the token budget cut)."""
    cc = _compressor()
    messages = _ornith_like_transcript()
    out = cc.compress(copy.deepcopy(messages), current_tokens=63848)
    assert len(out) < len(messages), (
        f"compress() no-opped on an envelope-anchored transcript "
        f"({len(messages)} -> {len(out)}) — the tail anchor pinned the cut "
        f"to the delivery envelope at idx 2 again"
    )


def test_envelope_tail_with_late_real_user_still_compresses():
    """Zephyr's dump shape (late real RESUME turn): sanity — window healthy."""
    cc = _compressor()
    messages = _ornith_like_transcript()
    messages.append({"role": "user", "content": "[Evan] resume the plan"})
    out = cc.compress(copy.deepcopy(messages), current_tokens=63848)
    assert len(out) < len(messages)

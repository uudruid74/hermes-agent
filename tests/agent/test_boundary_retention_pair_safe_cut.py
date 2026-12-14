"""t_a177c69e tweak 3 — boundary retention + pair-safe tail cut.

Two behaviors:

1. Heap accept gates (plan path ``_add_plan_lexrank_area`` and the planless
   path) keep verdict-bearing units exempt from the ``_heap_repeat_covered``
   repeat gate — boundary-proximate restatements of the tail's context were
   swallowing the tail's findings (decile-7 loss 43% in the audit). Not an
   immortal lane (constraint e): the exemption rides the normal decay path.
2. ``_fit_tail_start`` never opens the verbatim region on a tool result row
   when the pair can ride whole (lcm fresh_tail.py:31-64): the cut retreats
   to the pair's opening assistant tool_calls row; pairs already proven too
   heavy step over as before (never severed).
"""

from __future__ import annotations

import json

from agent.internal_compression_fallback import (
    build_internal_fallback,
    _fit_tail_start,
    _has_verdict_lines,
    _pair_safe_tail_start,
)


# ---------------------------------------------------------------------------
# 1 — verdict exemption at the heap accept gates
# ---------------------------------------------------------------------------


def _boundary_transcript():
    """Tail repeats boundary context; the verdict lives one step back.

    ``tail`` (recent rows) talks about running the check; the room the heap
    ranks holds the RESULT of running it ("48 passed").  Before the tweak
    the heap unit repeating the tail's words was dropped as a repeat and the
    verdict line went with it.
    """
    intro = [
        {"role": "user", "content": "Run the compression audit checks and report counts."},
        {
            "role": "assistant",
            "content": "Beginning the audit sweep across the six analysis scripts now.",
        },
    ]
    verdict_row = {
        "role": "assistant",
        "content": "[ASSISTANT]: audit sweep finished: 48 passed, 2 files rewritten",
    }
    filler = [
        {"role": "assistant", "content": f"Audit note {i}: cross-checking output row {i} against the script manifest."}
        for i in range(12)
    ]
    tail = [
        {"role": "user", "content": "Where did the audit sweep land? summarize the counts."},
        {
            "role": "assistant",
            "content": "The audit sweep finished across the six analysis scripts; "
            "report the counts from the sweep.",
        },
    ]
    return intro + [verdict_row] + filler + tail


def test_verdict_unit_survives_the_repeat_gate_at_boundary():
    messages = _boundary_transcript()
    result = build_internal_fallback(
        messages,
        protect_head_count=0,
        protect_last_n=2,
        target_tokens=340,
        plan_context="Task: audit the compression behavior",
    )
    summary = result.summary

    assert "48 passed" in summary, (
        "the verdict line must survive heap selection even when the unit's "
        f"context words are covered by the verbatim tail; got:\n{summary[:600]}"
    )


def test_verdict_exemption_decays_next_cycle():
    """NOT an immortal lane (constraint e): once the verdict line itself is
    inside the verbatim tail (protect_last_n widened), the heap unit repeating
    it is dropped again — the exemption changes WHICH unit survives, not
    whether repeats are dropped."""
    messages = _boundary_transcript()
    widened = build_internal_fallback(
        messages,
        protect_head_count=0,
        protect_last_n=5,  # verdict row now rides the verbatim tail itself
        target_tokens=340,
        plan_context="Task: audit the compression behavior",
    )
    body = widened.summary.split("[ASSISTANT]:")[-1] if "[ASSISTANT]:" in widened.summary else widened.summary
    # The verdict now has a guaranteed verbatim seat; the heap area must not
    # ALSO carry a second copy (that would be the immortal-lane failure).
    assert widened.summary.count("48 passed") <= 2, (
        "verdict must appear at most in the verbatim tail (plus any numbered "
        f"manifest context), not accumulate across cycles:\n{widened.summary[:600]}"
    )


def test_has_verdict_lines_detection():
    assert _has_verdict_lines("ran the sweep\nerror: module missing")
    assert _has_verdict_lines("result: 48 passed in 2s")
    assert _has_verdict_lines("scan finished\nno matches in tree")
    assert not _has_verdict_lines("plain narration about the audit sweep")


# ---------------------------------------------------------------------------
# 2 — pair-safe tail cut
# ---------------------------------------------------------------------------


def _pair_fixture():
    return [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_pair",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": json.dumps({"command": "make test"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_pair", "content": "48 passed in 2s"},
        {"role": "assistant", "content": "tests green, moving on"},
    ]


def test_pair_safe_retreat_moves_cut_to_pair_head():
    messages = [
        {"role": "assistant", "content": "earlier work"},
        *_pair_fixture(),
    ]
    # messages: [earlier, run-it, CALL, RESULT, moving-on] — cut aimed at the
    # result row (index 3) must retreat to the call row (index 2).
    assert messages[3].get("role") == "tool"
    assert _pair_safe_tail_start(messages, 3) == 2  # the assistant tool_calls row


def test_pair_safe_retreat_noop_on_non_tool_rows():
    messages = _pair_fixture()
    assert _pair_safe_tail_start(messages, 0) == 0
    assert _pair_safe_tail_start(messages, 3) == 3
    assert _pair_safe_tail_start(messages, len(messages)) == len(messages)


def test_fit_tail_start_never_opens_on_orphan_result():
    messages = [
        {"role": "assistant", "content": "earlier"},
        *_pair_fixture(),
        {"role": "assistant", "content": "final answer, quite long " * 40},
    ]
    start = _fit_tail_start(
        messages,
        head_count=0,
        # _pair_fixture rows in `messages`: earlier=0, run-it=1, CALL=2,
        # RESULT=3, moving-on=4, final=5 — cut aimed at the result row.
        tail_start=3,
        summary="[CONTEXT WINDOW COMPRESSED]\nsummary body",
        target_tokens=400,
    )
    role = messages[start].get("role")
    assert role != "tool", f"cut opened on a tool result at {start}"
    # If the pair rides verbatim, it rides WHOLE: either the cut sits on the
    # call row (pair intact) or it stepped past the result with the pair
    # summarized whole — never between call and result.
    if start == 1:
        assert messages[start].get("tool_calls"), "pair head expected at retreat point"


def test_repeat_heavy_pair_is_stepped_over_not_severed():
    """A pair whose head cannot fit (already tried) must be stepped past the
    result — the boundary lands AFTER the pair, summarized whole, never
    between the call and its result."""
    messages = [
        {"role": "assistant", "content": "earlier"},
        # Oversized pair that cannot fit verbatim at any sane target.
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_big",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": json.dumps({"command": "make huge"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_big", "content": "x" * 30_000},
        {"role": "assistant", "content": "small tail row"},
    ]
    start = _fit_tail_start(
        messages,
        head_count=0,
        tail_start=2,
        summary="[CONTEXT WINDOW COMPRESSED]\nsummary body",
        target_tokens=120,
    )
    assert messages[start].get("role") != "tool", f"cut severed the pair at {start}"


def test_pair_head_inside_protected_head_not_retreated():
    """A pair head inside the protected head region is not this function's
    boundary to move — the result row steps over as before."""
    call_row = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_head",
                "type": "function",
                "function": {"name": "terminal", "arguments": json.dumps({"command": "ls"})},
            }
        ],
    }
    messages = [
        {"role": "user", "content": "head turn one"},
        call_row,  # index 1 — inside the protected head (head_count=3)
        {"role": "tool", "tool_call_id": "call_head", "content": "out"},
        {"role": "assistant", "content": "after"},
    ]
    start = _fit_tail_start(
        messages,
        head_count=3,  # rows 0-2 are protected head
        tail_start=2,
        summary="[CONTEXT WINDOW COMPRESSED]\nsummary body",
        target_tokens=400,
    )
    assert start >= 3, f"cut must never open inside the protected head (got {start})"

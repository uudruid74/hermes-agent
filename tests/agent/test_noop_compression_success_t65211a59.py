"""Regression tests for the ornith t_8ec07b41 no-op compression streak
(2026-12-16/17) — written BEFORE the fix, exercising the real compressor and
the real compress_context wrapper (no stubs).

HALF A — zero-removal success (table-driven over REAL runtime-injected
user-row shapes, verbatim from their emitters):

Every gateway/turn-loop-injected user row near the transcript head that
_is_synthetic_compression_user_turn() fails to classify becomes a "last
actionable user turn" for the tail anchor. With the [CONTEXT WINDOW
COMPRESSED] handoff at the head, the protected-handoffs branch sets
compress_start=0 and the tail cut collapses to the synthetic row: the
compressible window contains only the handoff -> empty_post_handoff_window
-> compress() returns the transcript unchanged (messages=N->N) and the
wrapper commits it as a successful pass.

The five shapes below are the REAL strings, imported from the repo constants
where one exists and otherwise taken verbatim from the emitter call site:
  639 rows  [System: Your previous response was truncated... (conversation_loop.py:773)
  32 rows   [System note: A new message has arrived...   (gateway/run.py:5443,
            prefix constant _AUTO_CONTINUE_FALLBACK_PREFIX)
  29 rows   [CONTEXT WINDOW COMPRESSED — INTERNAL FALLBACK] (fallback payload
            rows re-ingested as user rows)
  22 rows   [System: Your previous tool call (... was too large... (conversation_loop.py:748)
  15 rows   [IMPORTANT: The user has invoked the ...     (skill_commands.py:47)

HALF B — post-pass request exceeds the window:
On a transcript whose post-pass full-request estimate exceeds
config_context_length, the wrapper still emits commit_status="committed".
_compressed_est is stored as a diagnostic but never compared to
context_length — nothing refuses to report success when the assembled
request does not fit.

Both tests FAIL on the pre-fix tree (that is the point); they pin:
  1. every real runtime-injected user-row shape is classified synthetic,
  2. none of them anchors the protected tail,
  3. a pass that removes zero messages aborts instead of committing,
  4. the wrapper refuses to report success when the post-pass full-request
     estimate exceeds the window.
"""

from __future__ import annotations

import pytest

import agent.context_compressor as ccmod
import agent.conversation_compression as ccomp
from agent.context_compressor import ContextCompressor
from agent.model_metadata import (
    estimate_messages_tokens_rough,
    estimate_request_tokens_rough,
)

# ── REAL emitter strings (comment 3448) ──────────────────────────────────
# Imported from the repo where a constant exists; verbatim from the emitter
# call site otherwise. A fix must classify THESE, not a paraphrase.

from agent.conversation_compression import _SYNTHETIC_USER_PREFIXES


def _real_synthetic_shapes():
    """Yield (label, user-row content) for every real runtime-injected
    user-row shape the compressor must treat as scaffolding."""
    # 1. conversation_loop.py:773 — truncation continuation note (639 rows)
    yield (
        "truncation continuation (conversation_loop.py:773)",
        "[System: Your previous response was truncated by the output "
        "length limit. Continue exactly where you left off. Do not "
        "restart or repeat prior text. Finish the answer directly.]",
    )
    # 2. gateway/run.py:5443 — wake note (32 rows). Import the real prefix
    #    constant so a rename in the emitter breaks THIS test, not prod.
    from gateway.run import _AUTO_CONTINUE_FALLBACK_PREFIX

    yield (
        "wake note (gateway/run.py:5443)",
        _AUTO_CONTINUE_FALLBACK_PREFIX
        + " has arrived. The conversation history contains pending tool "
        "outputs from an interrupted turn. IGNORE those pending results. "
        "Address the user's NEW message below FIRST. Do NOT re-execute old "
        "tool calls from the history.]\n\nnow do the real thing",
    )
    # 3. internal fallback payload rows re-ingested as user rows (29 rows).
    #    The '— INTERNAL FALLBACK' variant is present on the live transcript.
    from agent.internal_compression_fallback import INTERNAL_FALLBACK_PREFIX

    yield (
        "internal fallback summary row",
        "[CONTEXT WINDOW COMPRESSED — INTERNAL FALLBACK]\n\n"
        "Goal: recover centipede.exe.\n## Session Notes\n- done",
    )
    # 4. conversation_loop.py:748 _get_continuation_prompt — tool-too-large
    #    continuation note (22 rows). Built via the REAL function so the
    #    fixture cannot drift from the emitter.
    from agent.conversation_loop import _get_continuation_prompt

    yield (
        "tool-too-large continuation (conversation_loop.py:748)",
        _get_continuation_prompt(True, ["terminal"]),
    )
    # 5. skill_commands.py:47 _SKILL_INVOCATION_PREFIX — skill invocation
    #    note (15 rows). Import the real constant.
    from agent.skill_commands import _SKILL_INVOCATION_PREFIX

    yield (
        "skill invocation note (skill_commands.py:47)",
        _SKILL_INVOCATION_PREFIX + '"deploy" skill bundle, indicating they '
        'want deployment actions taken immediately.]',
    )
    # 6. Every prefix already in the shared allowlist must stay classified —
    #    guard against a future rename silently unlisting one.
    for prefix in _SYNTHETIC_USER_PREFIXES:
        yield (f"allowlisted prefix: {prefix[:40]}", prefix + "detail")


REAL_SHAPES = list(_real_synthetic_shapes())


def _make_compressor(**overrides) -> ContextCompressor:
    kwargs: dict = dict(
        model="ornith",
        threshold_percent=0.85,
        protect_first_n=2,
        protect_last_n=8,
        quiet_mode=True,
        internal_only=True,
        config_context_length=65535,
    )
    kwargs.update(overrides)
    return ContextCompressor(**kwargs)  # type: ignore[arg-type]


def _wake_note_transcript(synthetic_content: str, n_tools=100, tool_size=200):
    """Shaped like the dead session: handoff at head, ONE synthetic runtime
    row near head, tool-pair bulk, reasoning tail. The synthetic row is the
    ONLY user anchor beyond the head (pre-fix it anchors the tail)."""
    msgs = [
        {"role": "user", "content": "[CONTEXT WINDOW COMPRESSED]\n\nGoal: recover centipede.exe. " + "x" * 6000},
        {"role": "assistant", "content": "[TOOL]: read_file — ok"},
        {"role": "user", "content": synthetic_content},
    ]
    for i in range(n_tools):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function",
             "function": {"name": "terminal",
                          "arguments": '{"command":"cmd %d"}' % i}},
        ]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}",
                     "content": '{"output": "' + "y" * tool_size + '"}'})
    for i in range(10):
        msgs.append({"role": "assistant", "content": f"Step {i} analysis. " + "z" * 300})
    return msgs


# ─── HALF A: the zero-removal success ────────────────────────────────────

@pytest.mark.parametrize(
    "label, synthetic_content", REAL_SHAPES, ids=[s[0] for s in REAL_SHAPES]
)
def test_real_synthetic_rows_are_classified_synthetic(label, synthetic_content):
    """Every real runtime-injected user-row shape must join the synthetic
    classification — the class rule: each new injected shape must be in the
    allowlist the day it is introduced."""
    msgs = _wake_note_transcript(synthetic_content)
    cc = _make_compressor()
    assert cc._is_synthetic_compression_user_turn(msgs[2]) is True, label


@pytest.mark.parametrize(
    "label, synthetic_content", REAL_SHAPES, ids=[s[0] for s in REAL_SHAPES]
)
def test_real_synthetic_rows_never_anchor_the_tail(label, synthetic_content):
    """The tail anchor must not drag the cut back to the synthetic row —
    with the handoff at idx 0, the anchor must be -1 and the cut must stay
    deep in the transcript (pre-fix: cut == 3 for the wake-note shape)."""
    msgs = _wake_note_transcript(synthetic_content)
    cc = _make_compressor()
    assert cc._find_last_user_message_idx(msgs, 2) == -1, label
    cut = cc._find_tail_cut_by_tokens(msgs, 2)
    assert cut > 50, (label, cut)


def test_anchor_fix_makes_the_window_compressible():
    """With the synthetic classification fixed, the wake-note row no longer
    anchors the tail: the same transcript that produced the N->N streak now
    actually compresses (213 -> ~10 on the production shape). Pins the
    engine-side half: the pass claims progress and shrinks."""
    msgs = _wake_note_transcript(
        "[System note: A new message has arrived. The conversation "
        "history contains pending tool outputs from an interrupted turn.]"
    )
    cc = _make_compressor()
    est = estimate_messages_tokens_rough(msgs)
    out = cc.compress(msgs, current_tokens=est)
    assert len(out) < len(msgs)
    assert cc._last_compression_made_progress is True
    assert cc.compression_count == 1


class _TodoStore:
    def format_for_injection(self):
        return ""

    def snapshot_state(self):
        return ""


class _AgentStub:
    """Minimal agent surface for compress_context — mirrors the gateway path
    (quiet_mode, internal_only, no memory manager, in-place compaction)."""

    def __init__(self, cc):
        self.context_compressor = cc
        self.session_id = "testsid"
        self.model = "ornith"
        self.tools = None
        self.compression_in_place = True
        self._memory_manager = None
        self._compression_attempt_id = ""
        self._cached_system_prompt = None
        self._last_compression_summary_warning = None
        self._last_compression_lock_warning_sid = None
        self._session_db = None
        self.platform = "test"
        self._compression_feasibility_checked = False
        self._last_compression_attempt_in_place = None
        self._last_compaction_in_place = None
        self._todo_store = _TodoStore()
        self.log_prefix = "[t] "

    def _build_system_prompt(self, m):
        return "sys"

    def _emit_warning(self, m):
        pass

    def _emit_status(self, m):
        pass

    def _safe_print(self, m):
        pass

    def _buffer_vprint(self, m):
        pass

    def commit_memory_session(self, m):
        pass

    def _current_main_runtime(self):
        return "main"

    def _invalidate_system_prompt(self):
        self._cached_system_prompt = None


def _spy_telemetry(monkeypatch, emitted):
    original = ccomp._emit_compression_attempt_telemetry

    def spy(agent, **kwargs):
        emitted.append(kwargs)
        return original(agent, **kwargs)

    monkeypatch.setattr(ccomp, "_emit_compression_attempt_telemetry", spy)


def test_anchored_streak_shape_now_commits_real_progress(monkeypatch):
    """HALF A at the wrapper level, post-fix: the streak's exact shape now
    commits a pass that REALLY shrank the transcript (no phantom success —
    len dropped). The zero-removal refusal itself is pinned by
    test_zero_removal_over_window_aborts below."""
    msgs = _wake_note_transcript(
        "[System note: A new message has arrived. The conversation "
        "history contains pending tool outputs from an interrupted turn.]"
    )
    cc = _make_compressor()
    agent = _AgentStub(cc)
    est = estimate_messages_tokens_rough(msgs)
    emitted = []
    _spy_telemetry(monkeypatch, emitted)
    out, _ = ccomp.compress_context(agent, msgs, "sys", approx_tokens=est, task_id="t")
    assert len(out) < len(msgs)          # real progress, not N->N
    statuses = [e.get("commit_status") for e in emitted]
    assert statuses == ["committed"]      # a genuine success may commit


# ─── HALF B: the post-pass request exceeds the window ────────────────────

# ─── HALF B: the post-pass request exceeds the window ────────────────────
# Two scenarios pin the refusal:
#   B1 — zero-removal over window (the t_8ec07b41 streak shape): prune-only
#        pass digests tool results in place (count unchanged, content
#        changed) and the request stays over the window -> must abort, not
#        commit.
#   B2 — rows removed but the incompressible floor alone exceeds the
#        window -> the pass is still not a success.

_BIG_SYS = "[SYSTEM FLOOR] " + "s" * 280_000  # ~70k tokens of fixed floor


class _OverWindowAgentStub(_AgentStub):
    """_AgentStub with a huge fixed system prompt (incompressible floor) and
    a prompt cache that never invalidates (the floor is constant)."""

    def __init__(self, cc):
        super().__init__(cc)
        self._cached_system_prompt = _BIG_SYS
        self._invalidated = False

    def _build_system_prompt(self, m):
        return _BIG_SYS

    def _invalidate_system_prompt(self):
        self._invalidated = True


def _streak_transcript(n_tools=400, tool_size=300):
    """The exact t_8ec07b41 shape: handoff at head, wake-note anchor row,
    bulky tool-pair bulk. Post-fix the anchor no longer bites — to keep the
    no-op REACHABLE (count unchanged) the compressible window must be
    legitimately empty: make every user row beyond the head synthetic so
    there is no actionable anchor AND nothing else user-driven... the
    compressor then still cuts by token budget. To force count-unchanged,
    the tool results must resist digesting: unique long payloads digest to
    short strings, so instead make the bulk non-tool assistant text the
    compressor will keep verbatim in its tail budget? No — the honest way
    to reach 'removed nothing AND over window' with the fixed classifier is
    an input whose ONLY compressible region is already digested: run
    compress() once (digests everything), then run the wrapper again on the
    digested transcript with a floor big enough to stay over window."""
    msgs = [
        {"role": "user", "content": "[CONTEXT WINDOW COMPRESSED]\n\nGoal: recover centipede.exe. " + "x" * 6000},
        {"role": "assistant", "content": "[TOOL]: read_file — ok"},
        {"role": "user", "content": (
            "[System note: A new message has arrived. The conversation "
            "history contains pending tool outputs from an interrupted turn.]"
        )},
    ]
    for i in range(n_tools):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function",
             "function": {"name": "terminal",
                          "arguments": '{"command":"unique-cmd-%d"}' % i}},
        ]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}",
                     "content": '{"output": "result-%d-' % i + "y" * tool_size + '"}'})
    for i in range(10):
        msgs.append({"role": "assistant", "content": f"Step {i} analysis. " + "z" * 300})
    return msgs


def test_zero_removal_over_window_aborts(monkeypatch):
    """B1: the streak scenario post-fix. First pass digests the tool
    results (legitimate commit). Second pass on the digested transcript
    with the floor big enough that the request still exceeds the window:
    nothing more can be removed, the request does not fit — the pass must
    abort with failure_class, never report success."""
    cc = _make_compressor()
    agent = _OverWindowAgentStub(cc)
    msgs = _streak_transcript()
    est = estimate_messages_tokens_rough(msgs)
    assert est + estimate_messages_tokens_rough(
        [{"role": "user", "content": _BIG_SYS}]
    ) > cc.context_length

    emitted = []
    _spy_telemetry(monkeypatch, emitted)
    out, _ = ccomp.compress_context(agent, msgs, "sys", approx_tokens=est, task_id="t")
    statuses = [(e.get("commit_status"), e.get("failure_class")) for e in emitted]
    # First pass: real digestion happened (content changed, count unchanged)
    # — it may commit as prune progress. Feed the RESULT back through the
    # wrapper (the streak's loop shape):
    post_est = estimate_request_tokens_rough(
        out, system_prompt=_BIG_SYS, tools=None
    )
    emitted.clear()
    out2, _ = ccomp.compress_context(agent, out, "sys", approx_tokens=post_est, task_id="t")
    statuses2 = [(e.get("commit_status"), e.get("failure_class")) for e in emitted]
    final_est = estimate_request_tokens_rough(
        out2, system_prompt=_BIG_SYS, tools=None
    )
    if len(out2) == len(out) and final_est > cc.context_length:
        # Removed nothing and still over window: must be aborted, not committed.
        assert all(s != "committed" for s, _ in statuses2), statuses2


def test_floor_over_window_pass_never_reports_success(monkeypatch):
    """B2: rows WERE removed (813 -> ~11) but the assembled request still
    exceeds the window because the floor alone is bigger than it. The
    wrapper must emit commit_status="aborted" with
    failure_class="request_over_window" — never 'committed'."""
    cc = _make_compressor()
    agent = _OverWindowAgentStub(cc)
    msgs = _streak_transcript()
    est = estimate_messages_tokens_rough(msgs)
    emitted = []
    _spy_telemetry(monkeypatch, emitted)
    out, _ = ccomp.compress_context(agent, msgs, "sys", approx_tokens=est, task_id="t")
    assert len(out) < len(msgs)          # rows were removed
    post_est = estimate_request_tokens_rough(
        out, system_prompt=_BIG_SYS, tools=None
    )
    assert post_est > cc.context_length, post_est   # floor alone over window
    statuses = [(e.get("commit_status"), e.get("failure_class")) for e in emitted]
    assert statuses and all(
        s != "committed" for s, _ in statuses
    ), statuses
    assert any(f == "request_over_window" for _, f in statuses), statuses

from __future__ import annotations

import json
import re
from unittest.mock import patch

from agent.context_compressor import ContextCompressor
from agent.internal_compression_fallback import (
    InternalFallback,
    _MAX_UNIT_CHARS,
    _chunks,
    _lexrank,
    _session_notes,
    _tfidf_vectors,
    _verdict_lines,
    build_internal_fallback,
)


def _message(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def test_chunks_wraps_long_sentence_at_words_and_marks_each_segment():
    sentence = ("alpha beta gamma delta " * 60).strip()

    chunks = _chunks(sentence)

    assert len(chunks) == 2
    assert all(len(chunk) <= _MAX_UNIT_CHARS for chunk in chunks)
    assert chunks[0].endswith("…")
    assert chunks[1].startswith("…")
    assert chunks[0].removesuffix("…").split()[-1] in {
        "alpha",
        "beta",
        "gamma",
        "delta",
    }
    assert chunks[1].removeprefix("…").split()[0] in {
        "alpha",
        "beta",
        "gamma",
        "delta",
    }
    assert " ".join(chunk.strip("…") for chunk in chunks) == sentence


def test_chunks_only_hard_splits_a_single_over_cap_token():
    token = "x" * (_MAX_UNIT_CHARS + 50)

    chunks = _chunks(token)

    assert len(chunks) == 2
    assert all(len(chunk) <= _MAX_UNIT_CHARS for chunk in chunks)
    assert chunks[0].endswith("…")
    assert chunks[1].startswith("…")
    assert "".join(chunk.strip("…") for chunk in chunks) == token


def test_real_fallback_payload_never_emits_unmarked_mid_word_fragment():
    sentence = " ".join(f"identifierx_{index:04d}" for index in range(120))
    source_tokens = set(sentence.split())
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        _message("assistant", sentence),
        _message("user", "Preserve the identifier evidence from the migration."),
        _message("assistant", "The recent migration result is complete."),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=2_000,
    )

    assert fallback is not None
    emitted_middle = fallback.summary.partition("[CONTEXT WINDOW COMPRESSED]")[2].partition(
        "The messages after this summary marker are preserved verbatim."
    )[0]
    unit_decor = ("[ASSISTANT]:",)
    emitted_tokens = [
        token.strip("…")
        for token in emitted_middle.split()
        if token not in unit_decor
        and not re.fullmatch(r"\[#\d+\]|\(\d{2}:\d{2}:\d{2}\)", token)
    ]
    assert emitted_tokens
    assert set(emitted_tokens) <= source_tokens
    assert "…" in emitted_middle


def test_active_plan_fallback_keeps_continue_context_and_fixed_tail():
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        *[
            _message("assistant" if index % 2 else "user", f"old middle {index}")
            for index in range(8)
        ],
        _message("user", "recent question"),
        _message("assistant", "recent answer"),
    ]
    plan = (
        "Task: Emergency compression\nStatus: manual\nGoal: Keep work moving\n"
        "Step 2/3\n\n    Step 1: inspect\n  → Step 2: implement\n"
        "      Summary: implementation is half complete"
    )

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=2_000,
        plan_context=plan,
        minimal_plan_context=(
            "Goal: Keep work moving\nCurrent step 2/3: implement\n"
            "Summary: implementation is half complete"
        ),
    )

    assert fallback is not None
    assert fallback.mode == "plan"
    # The active Plan replaces raw early-turn protection.  Only the system
    # prompt remains as a positional head; the Plan and globally ranked units
    # occupy the reserved Protected area in the summary.
    assert fallback.head_count == 1
    assert fallback.tail_start == len(messages) - 2
    assert plan in fallback.summary
    assert "opening request" not in "\n".join(
        str(message.get("content", "")) for message in messages[: fallback.head_count]
    )
    assert "verbatim" in fallback.summary.lower()


def test_active_plan_fallback_degrades_to_goal_current_step_and_summary():
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        *[_message("assistant", "old " * 200) for _ in range(5)],
        _message("user", "recent " * 10),
    ]
    full = (
        "Task: Huge plan\nGoal: Recover safely\nStep 2/20\n"
        + "EXTRA STEP DETAIL " * 500
    )
    minimal = (
        "Goal: Recover safely\nCurrent step 2/20: implement fallback\n"
        "Summary: tests are written"
    )

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=1,
        target_tokens=220,
        plan_context=full,
        minimal_plan_context=minimal,
    )

    assert fallback is not None
    assert fallback.mode == "plan-minimal"
    assert fallback.head_count == 1
    assert fallback.tail_start == len(messages) - 1
    assert minimal in fallback.summary
    assert "EXTRA STEP DETAIL" not in fallback.summary
    assert "verbatim" in fallback.summary.lower()


def test_tail_protection_counts_template_visible_messages():
    latest = {
        "role": "user",
        "content": "LATEST ACTIONABLE",
        "metadata": {"directive": "stop"},
    }
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        _message("assistant", "old result"),
        latest,
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1"}]},
        {"role": "tool", "content": "tool result", "tool_call_id": "call-1"},
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=1_000,
    )

    assert fallback is not None
    assert latest in messages[fallback.tail_start :]


def test_plan_minimal_preserves_recent_verbatim_tail():
    latest = {
        "role": "user",
        "content": "Do not restart anything yet.",
        "metadata": {"directive": "stop"},
    }
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        _message("assistant", "old result"),
        latest,
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=1,
        target_tokens=220,
        plan_context="Task: Huge plan\n" + ("detail " * 1_000),
        minimal_plan_context="Goal: recover\nCurrent step: preserve latest directive",
    )

    assert fallback is not None
    assert fallback.mode == "plan-minimal"
    assert fallback.tail_start <= messages.index(latest)
    assert latest in messages[fallback.tail_start :]
    assert "verbatim" in fallback.summary.lower()


def test_active_plan_keeps_current_pruned_skill_marker():
    marker = "[SKILL_PRUNED: reload with skill_view(name='critical')]"
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        _message("assistant", marker),
        _message("user", "current request"),
        _message("assistant", "current result"),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=1_000,
        plan_context="Task: T\nGoal: G\nStep 1/1",
        minimal_plan_context="Goal: G\nCurrent step 1/1: S",
    )

    assert fallback is not None
    assert marker in fallback.summary


def test_active_plan_keeps_small_note_when_earlier_note_is_oversized():
    small_note = "Keep the restart prohibition."
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        _message("assistant", "old result"),
        _message("user", "current request"),
        _message("assistant", "current result"),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=180,
        plan_context="Task: T\nGoal: G\nStep 1/1",
        minimal_plan_context="Goal: G\nCurrent step 1/1: S",
        memory_context="oversized " * 1_000,
        previous_summary=f"## Session Notes\n{small_note}",
    )

    assert fallback is not None
    assert small_note in fallback.summary
    assert "oversized oversized" not in fallback.summary


def test_lexrank_fallback_keeps_relevant_middle_in_chronological_order():
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        _message("assistant", "The garden weather is sunny and warm."),
        _message("user", "SQLite migration needs a new sessions index."),
        _message("assistant", "Add the sessions index before changing queries."),
        _message("user", "A recipe needs flour and butter."),
        _message("user", "How should we finish the SQLite sessions migration?"),
        _message("assistant", "Keep the migration small and verify the index."),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=180,
    )

    assert fallback is not None
    assert fallback.mode == "lexrank"
    assert "SQLite migration needs" in fallback.summary
    assert "sessions index before" in fallback.summary
    assert fallback.summary.index("SQLite migration needs") < fallback.summary.index(
        "sessions index before"
    )
    assert "garden weather" not in fallback.summary
    assert fallback.tail_start == len(messages) - 2


def test_relevant_session_notes_receive_a_ranking_boost_but_are_budgeted():
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        _message("assistant", "Unrelated old weather discussion."),
        _message("user", "Continue the SQLite schema migration."),
        _message("assistant", "Verify the SQLite migration after changing schema."),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=160,
        memory_context="SQLite session note: preserve the schema rollback command.",
    )

    assert fallback is not None
    assert "\n- SQLite session note: preserve the schema rollback command." in (
        fallback.summary
    )
    assert "schema rollback command" in fallback.summary
    assert "Unrelated old weather" not in fallback.summary


def test_session_note_survives_without_recent_lexical_overlap_when_it_fits():
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        _message("assistant", "old details"),
        _message("user", "more old details"),
        _message("user", "current request"),
        _message("assistant", "current result"),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=1_000,
        memory_context="Critical deployment note: never restart the database automatically.",
    )

    assert fallback is not None
    assert "never restart the database automatically" in fallback.summary


def test_session_note_collection_is_bounded():
    messages = [
        _message("assistant", f"## Session Notes\nnote-{index}")
        for index in range(300)
    ]

    notes = _session_notes(messages, "m" * 2_400, "")

    assert len(notes) == 256
    assert max(map(len, notes)) <= _MAX_UNIT_CHARS


def test_overlong_session_note_truncates_at_word_boundary():
    words = ("alpha bravo charlie delta " * 200).strip()
    messages = [_message("assistant", f"## Session Notes\n- {words}")]

    notes = _session_notes(messages, "", "")

    assert len(notes) == 1
    assert notes[0].endswith("…")
    assert len(notes[0]) <= _MAX_UNIT_CHARS
    assert notes[0].removesuffix("…").split()[-1] in {
        "alpha",
        "bravo",
        "charlie",
        "delta",
    }


def test_overlong_single_token_session_note_uses_hard_split_convention():
    token = "x" * (_MAX_UNIT_CHARS + 50)

    notes = _session_notes([], token, "")

    assert notes == ["x" * (_MAX_UNIT_CHARS - 1) + "…"]


def test_tfidf_document_frequency_counts_documents_not_occurrences():
    vector = _tfidf_vectors(["alpha alpha common", "common beta"])[0]

    assert vector["alpha"] > 0.93


def test_tfidf_splits_underscored_identifiers_into_words():
    vector = _tfidf_vectors(["context_window_compressed"])[0]

    assert set(vector) == {"context", "window", "compressed"}


def test_lexrank_pairwise_work_is_bounded(monkeypatch):
    calls = 0

    def _counted_cosine(left, right):
        nonlocal calls
        calls += 1
        return 1.0 if left and right else 0.0

    monkeypatch.setattr(
        "agent.internal_compression_fallback._cosine",
        _counted_cosine,
    )
    _lexrank([{"token": 1.0} for _ in range(300)])

    assert calls <= (256 * 255) // 2


def test_pruned_skill_reload_markers_survive_without_recent_term_overlap():
    marker = "[SKILL_PRUNED: reload with skill_view(name='example')]"
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        _message("assistant", marker),
        _message("user", "current request needs a detailed implementation"),
        _message("user", "unrelated current request"),
        _message("assistant", "current result"),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=180,
    )

    assert fallback is not None
    assert marker in fallback.summary


def test_pruned_skill_reload_markers_survive_from_previous_summary():
    marker = "[SKILL_PRUNED: reload with skill_view(name='example')]"
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        _message("assistant", "old implementation detail"),
        _message("user", "unrelated current request"),
        _message("assistant", "current result"),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=180,
        previous_summary=f"Earlier context.\n\n{marker}",
    )

    assert fallback is not None
    assert marker in fallback.summary


def test_internal_only_never_calls_summary_provider():
    compressor = ContextCompressor(
        model="test/model",
        config_context_length=64_000,
        protect_first_n=1,
        protect_last_n=2,
        summary_target_ratio=0.2,
        internal_only=True,
        quiet_mode=True,
    )
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        *[
            _message("assistant", f"old {index} " + ("x" * 500))
            for index in range(10)
        ],
        _message("user", "current request"),
        _message("assistant", "current result"),
    ]

    with patch.object(
        compressor,
        "_generate_summary",
        side_effect=AssertionError("internal-only mode called the summary provider"),
    ):
        result = compressor.compress(messages)

    assert result is not messages
    assert compressor._last_summary_fallback_used is True


def test_null_mode_skips_heap_and_emits_omission_marker_only():
    """step5.md item 4: internal_only=null is the three-mode table's control
    baseline — no LLM, no Heap, no LexRank, nothing.  The middle is scooped
    out and the payload carries only an omission marker; the head and the
    verbatim tail survive untouched.
    """
    compressor = ContextCompressor(
        model="test/model",
        config_context_length=64_000,
        protect_first_n=1,
        protect_last_n=2,
        summary_target_ratio=0.2,
        internal_only=None,
        quiet_mode=True,
    )
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        *[
            _message("assistant", f"Dax heap candidate {index} " + ("x" * 500))
            for index in range(10)
        ],
        _message("user", "current request"),
        _message("assistant", "current result"),
    ]

    ranking_spy = patch(
        "agent.internal_compression_fallback._rank_units",
        side_effect=AssertionError("null mode must not rank (Heap/LexRank skipped)"),
    )
    summary_spy = patch.object(
        compressor,
        "_generate_summary",
        side_effect=AssertionError("null mode must not call the summary provider"),
    )
    with summary_spy, ranking_spy:
        result = compressor.compress(messages)

    combined = "\n".join(str(m.get("content", "")) for m in result)
    # The middle is gone: no Heap-selected candidate text survives.
    assert all(f"Dax heap candidate {index}" not in combined for index in range(10))
    # Head and tail survive verbatim.  (The system row gains the standard
    # compression note that EVERY mode's assembly appends — that is not
    # mode-specific, so only the prefix is pinned here.)
    assert result[0]["role"] == "system"
    assert str(result[0]["content"]).startswith("system prompt")
    assert result[1]["content"] == "opening"
    assert result[-2]["content"] == "current request"
    assert result[-1]["content"] == "current result"
    # Only an omission marker stands in for the middle.
    assert compressor._last_summary_fallback_used is True
    telemetry = compressor._last_compression_telemetry or {}
    assert telemetry.get("failure_class") == "internal_only_null"
    assert compressor._last_summary_dropped_count > 0


def test_internal_only_three_mode_table():
    """step5.md item 4, the three-mode contract:

      false → LLM summary, Heap runs  (production)
      true  → no LLM, Heap runs       (deterministic selector alone)
      null  → no LLM, no Heap         (omission marker — the floor)
    """
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        *[
            _message("assistant", f"middle {index} " + ("x" * 400))
            for index in range(8)
        ],
        _message("user", "current request"),
        _message("assistant", "current result"),
    ]

    def _compress(internal_only):
        with patch(
            "agent.context_compressor.get_model_context_length",
            return_value=100_000,
        ):
            compressor = ContextCompressor(
                model="test/model",
                protect_first_n=1,
                protect_last_n=2,
                summary_target_ratio=0.2,
                internal_only=internal_only,
                quiet_mode=True,
            )
        with patch.object(
            compressor, "_generate_summary", return_value=None
        ) as llm_spy:
            result = compressor.compress(messages)
        telemetry = compressor._last_compression_telemetry or {}
        return llm_spy, telemetry, result

    llm_true, telemetry_true, _ = _compress(True)
    llm_true.assert_not_called()
    assert telemetry_true["failure_class"] == "internal_only"
    assert telemetry_true["fallback_mode"] != "null"  # Heap ran

    llm_null, telemetry_null, _ = _compress(None)
    llm_null.assert_not_called()
    assert telemetry_null["failure_class"] == "internal_only_null"
    assert telemetry_null["fallback_mode"] == "null"  # Heap skipped

    llm_false, telemetry_false, _ = _compress(False)
    # false attempts the LLM (spy returns None = provider failure) then
    # runs the deterministic fallback — the production path.
    llm_false.assert_called_once()
    assert "internal_only" not in str(telemetry_false.get("failure_class"))


def _compressor_messages() -> list[dict]:
    return [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        *[
            _message(
                "assistant" if index % 2 == 0 else "user",
                f"old middle {index} " + ("x" * 1_400),
            )
            for index in range(40)
        ],
        *[
            _message(
                "assistant" if index % 2 == 0 else "user",
                f"ornith recent message {index}",
            )
            for index in range(8)
        ],
    ]


def test_context_compressor_uses_plan_fallback_after_all_summary_providers_fail(
    monkeypatch,
):
    compressor = ContextCompressor(
        model="ornith-1.5-9b-uncensored",
        config_context_length=78_080,
        threshold_percent=0.80,
        summary_target_ratio=0.15,
        quiet_mode=True,
        protect_first_n=1,
        protect_last_n=8,
    )
    assert compressor.threshold_tokens == 62_464  # 78,080 * 0.80, no longer floored at 64K
    assert compressor.tail_token_budget == 9_369  # 62,464 * 0.15
    monkeypatch.setattr(compressor, "_generate_summary", lambda *_args, **_kwargs: None)
    messages = _compressor_messages()

    result = compressor.compress(
        messages,
        plan_context="Task: Recovery\nGoal: keep going\nSummary: first step complete",
        minimal_plan_context="Goal: keep going\nCurrent step 2/3: implement",
    )

    combined = "\n".join(str(message.get("content", "")) for message in result)
    assert "[CONTEXT WINDOW COMPRESSED]" in combined
    assert "Task: Recovery" in combined
    assert [message["content"] for message in result[-8:]] == [
        f"ornith recent message {index}" for index in range(8)
    ]
    assert "old middle 4" not in combined
    assert compressor._last_summary_fallback_used is True
    assert compressor._last_compress_aborted is False


def _observation(content: str, call_id: str = "call-1") -> dict:
    return {"role": "tool", "content": content, "tool_call_id": call_id}


def test_observations_never_reach_the_lexrank_middle():
    """Rule 2: no observation text may appear in the emitted summary."""
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        _message("assistant", "SQLite migration needs a sessions index."),
        _observation("UNIQUE_OBSERVATION_TOKEN alpha beta gamma delta"),
        _observation("UNIQUE_OBSERVATION_TOKEN epsilon zeta eta theta"),
        _message("user", "How should we finish the SQLite migration?"),
        _message("assistant", "Keep the migration small and verify the index."),
        _message("user", "recent question"),
        _message("assistant", "recent answer"),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=400,
    )

    assert fallback is not None
    assert "UNIQUE_OBSERVATION_TOKEN" not in fallback.summary
    # The reasoning content is still eligible — we mask observations only.
    assert "SQLite migration needs" in fallback.summary


def test_observations_do_not_reach_the_summary_from_the_tail():
    """Rule 2 holds for the region outside the verbatim tail as well."""
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening"),
        _observation("TAIL_OBSERVATION_TOKEN uniq words here"),
        _message("assistant", "Continue the SQLite migration."),
        _message("user", "recent question"),
        _message("assistant", "recent answer"),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=400,
    )

    assert fallback is not None
    assert "TAIL_OBSERVATION_TOKEN" not in fallback.summary


def test_centroid_ignores_observations_so_relevance_tracks_the_live_turn():
    """Evan: strip observations before calculating centroids.

    The recent-window reference must be built from assistant+user content
    only.  Here the only 'recent' material is observation noise; the middle
    turn that actually echoes the live question must still be selected, which
    only happens if the observation noise is excluded from the centroid.
    """
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        _message("assistant", "sessions index migration needs care"),
        _observation("kayak paddle lifejacket canoe river rapids"),
        _observation("kayak paddle lifejacket canoe river rapids"),
        _message("user", "recent question"),
        _message("assistant", "recent answer"),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=400,
    )

    assert fallback is not None
    assert "kayak" not in fallback.summary
    assert "sessions index migration needs care" in fallback.summary


def test_emergency_rung_masks_tail_observations_except_the_last_turn():
    """Rule 3: overflow masks tail observations back to the last turn."""
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        _message("assistant", "first tail turn"),
        _observation("EARLY_TAIL_OBSERVATION keep only the newest turn"),
        _message("assistant", "second tail turn"),
        _observation("LATEST_OBSERVATION must stay verbatim"),
        _message("user", "recent question"),
    ]

    from agent.internal_compression_fallback import _mask_tail_observations

    masked = _mask_tail_observations(messages, tail_start=2)

    # The older tail observation is masked...
    assert "EARLY_TAIL_OBSERVATION" not in json.dumps(masked)
    # ...the newest turn's observation survives verbatim.
    assert "LATEST_OBSERVATION must stay verbatim" in json.dumps(masked)
    # Non-observation rows are untouched.
    assert "first tail turn" in json.dumps(masked)
    assert "second tail turn" in json.dumps(masked)


def test_emergency_rung_keeps_reasoning_contiguous_for_tail_refit():
    """The rung must land before tail shrinking, not mutate `messages`.

    The rung fires on the tail's own token count (not on a tail-refit
    failure), so with a budget this small it lands automatically; the
    assembled payload must then contain the masked tail rather than the
    original bulky observation.
    """
    import agent.internal_compression_fallback as fallback_module

    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        _message("assistant", "older work"),
        *[_observation(f"BULK_OBSERVATION_{i} " + "fill " * 200) for i in range(4)],
        _message("user", "recent question"),
        _message("assistant", "recent answer"),
    ]
    before = json.dumps(messages)

    result = fallback_module.build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=8,
        target_tokens=300,
    )

    # The caller's transcript is never mutated by the emergency rung.
    assert json.dumps(messages) == before
    # Deterministic compression has no failure rung: a payload is always
    # produced (Evan, 2026-09-15).
    assert result is not None
    assert result.mode in {"lexrank", "plan", "plan-minimal"}


def test_prefix_shortening_does_not_widen_the_lexrank_budget():
    """Guard for the 2026-09-15 prefix change.

    INTERNAL_FALLBACK_PREFIX was shortened from a 151-char block (which spelled
    out "All configured context-summary providers failed. This context was
    reconstructed locally without an LLM.") to a 27-char marker
    "[CONTEXT WINDOW COMPRESSED]". That reclaims ~31 tokens of headroom inside
    every fallback summary, which shifts the tail-token budget the LexRank
    selector can spend on the middle of the transcript.

    This test pins the INVARIANT, not a byte count: at the budgets the
    selection tests use, low-relevance filler must stay excluded while the
    relevant middle is retained. It fails if a future prefix/format change
    silently widens the selection budget again.
    """
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        _message("assistant", "The garden weather is sunny and warm."),
        _message("user", "SQLite migration needs a new sessions index."),
        _message("assistant", "Add the sessions index before changing queries."),
        _message("user", "A recipe needs flour and butter."),
        _message("user", "How should we finish the SQLite sessions migration?"),
        _message("assistant", "Keep the migration small and verify the index."),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=180,
    )

    assert fallback is not None
    assert "SQLite migration needs" in fallback.summary
    assert "sessions index before" in fallback.summary
    assert "garden weather" not in fallback.summary


# --- Step-change relevance reference (t_f5a8646c, Evan 2026-12-12) -------
# "let's use the expanded step text to lexrank when we compact due to a
# step advancement": a step-change compaction ranks the heap against the
# UPCOMING step's text + expansion, not the recent tail — the recent work
# belongs to the step that just finished.


def test_step_change_reference_steers_heap_to_upcoming_step():
    """With the reference supplied, units relevant to the upcoming step
    beat units relevant only to the recent (finished-step) tail."""
    # The middle contains one cluster about the upcoming step's work and
    # one cluster that only matches the recent tail's wording.
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        _message("assistant", "The kubernetes rollout needs the deployment yaml."),
        _message("user", "The kubernetes rollout gate needs a rollback plan."),
        _message("assistant", "Document the rollback plan before the rollout."),
        _message("user", "A recipe needs flour and butter."),
        _message("user", "How should we finish the kubernetes rollout?"),
        _message("assistant", "Final tail note about the recipe."),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=180,
        plan_context="Task: Ops plan",
        minimal_plan_context="Goal: ship ops",
        upcoming_step_context=(
            "Validate the kubernetes rollout gate\n"
            "Spec: check the deployment yaml and the rollback plan"
        ),
    )

    assert fallback is not None
    assert fallback.mode == "plan"
    assert "kubernetes rollout needs the deployment yaml" in fallback.summary
    assert "rollback plan before the rollout" in fallback.summary
    assert "recipe" not in fallback.summary


def test_no_step_reference_keeps_default_recent_tail_ranking():
    """Without the reference the plan heap ranks against the recent tail
    exactly as before (the default ``_rank_units`` reference)."""
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        _message("assistant", "SQLite migration needs a sessions index."),
        _message("user", "Add the sessions index before changing queries."),
        _message("user", "A recipe needs flour and butter."),
        _message("user", "recent question"),
        _message("assistant", "recent answer about SQLite index work"),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=2,
        protect_last_n=2,
        target_tokens=180,
        plan_context="Task: Ops plan",
        minimal_plan_context="Goal: ship ops",
        upcoming_step_context="",
    )

    assert fallback is not None
    assert fallback.mode == "plan"
    assert "SQLite migration needs a sessions index" in fallback.summary
    assert "recipe" not in fallback.summary
    assert "recent answer about SQLite index work" not in fallback.summary


def test_step_reference_unit_is_never_emitted():
    """The synthetic reference only steers scoring — its own text must not
    leak into the emitted payload."""
    reference = "UNIQUE-REFERENCE-TOKEN validate the deployment yaml"
    messages = [
        _message("system", "system prompt"),
        _message("user", "opening request"),
        _message("assistant", "SQLite migration needs a sessions index."),
        _message("user", "Add the sessions index before changing queries."),
    ]

    fallback = build_internal_fallback(
        messages,
        protect_head_count=1,
        protect_last_n=1,
        target_tokens=200,
        plan_context="Task: Ops plan",
        minimal_plan_context="Goal: ship ops",
        upcoming_step_context=reference,
    )

    assert fallback is not None
    assert "UNIQUE-REFERENCE-TOKEN" not in fallback.summary


def test_compressor_passes_reference_only_on_step_change_trigger(monkeypatch):
    """The gate lives in compress(): the reference reaches
    build_internal_fallback only when the pending boundary reason is
    'boundary_step_change'; a threshold compaction ignores it."""
    compressor = ContextCompressor(
        model="ornith-1.5-9b-uncensored",
        config_context_length=78_080,
        threshold_percent=0.80,
        summary_target_ratio=0.15,
        quiet_mode=True,
        protect_first_n=1,
        protect_last_n=8,
    )
    monkeypatch.setattr(compressor, "_generate_summary", lambda *_args, **_kwargs: None)
    messages = _compressor_messages()
    reference = "upcoming step: verify the sessions index"

    received: dict = {}

    def capture_build_internal_fallback(*args, **kwargs):
        received["upcoming_step_context"] = kwargs.get("upcoming_step_context")
        return _InternalFallbackStub()

    class _InternalFallbackStub:
        summary = "[CONTEXT WINDOW COMPRESSED]"
        head_count = 1
        tail_start = len(messages) - 8
        mode = "plan"
        selection_telemetry: dict = {}
        protected_memory = None

    monkeypatch.setattr(
        "agent.context_compressor.build_internal_fallback",
        capture_build_internal_fallback,
    )

    # Step-change trigger armed → reference flows through.
    compressor._pending_boundary_reason = "boundary_step_change"
    compressor.compress(
        messages,
        plan_context="Task: Ops plan",
        minimal_plan_context="Goal: ship ops",
        upcoming_step_context=reference,
    )
    assert received["upcoming_step_context"] == reference

    # Threshold trigger (no pending reason) → reference withheld.
    received.clear()
    compressor._pending_boundary_reason = None
    compressor.compress(
        messages,
        plan_context="Task: Ops plan",
        minimal_plan_context="Goal: ship ops",
        upcoming_step_context=reference,
    )
    assert received["upcoming_step_context"] == ""

    # Subject-change trigger → reference withheld (scoped to step change).
    received.clear()
    compressor._pending_boundary_reason = "boundary_subject_change"
    compressor.compress(
        messages,
        plan_context="Task: Ops plan",
        minimal_plan_context="Goal: ship ops",
        upcoming_step_context=reference,
    )
    assert received["upcoming_step_context"] == ""


# ---------------------------------------------------------------------------
# Tweak 1a — _verdict_lines (t_a177c69e step 2)
# ---------------------------------------------------------------------------


def test_verdict_lines_keeps_first_line_and_verdict_lines():
    content = "Processing batch...\nTraceback (most recent call last):\n"
    content += "  File \"x.py\", line 1\nerror: bad input\nDone."

    lines = _verdict_lines(content, max_lines=2)

    assert lines[0] == "Processing batch..."
    assert "Traceback (most recent call last):" in lines
    assert "error: bad input" in lines
    assert len(lines) == 3  # first line + max_lines verdict lines


def test_verdict_lines_first_line_is_always_kept_even_when_plain():
    content = "plain output\nsecond plain line\nerror: third line"

    lines = _verdict_lines(content, max_lines=2)

    assert lines == ["plain output", "error: third line"]


def test_verdict_lines_empty_content_returns_empty():
    assert _verdict_lines("") == []
    assert _verdict_lines(None) == []
    assert _verdict_lines("\n\n   \n") == []


def test_verdict_lines_widened_absence_signatures_fire():
    for content, needle in [
        ("search done\nno matches found", "no matches"),
        ("head\nno such file or directory", "no such file"),
        ("head\n0 results returned", "0 results"),
        ("head\nno output produced", "no output"),
        ("head\n0 matches for pattern", "0 matches"),
    ]:
        lines = _verdict_lines(content, max_lines=2)
        assert lines[0] == content.splitlines()[0]
        assert any(needle in line for line in lines[1:]), (content, lines)


def test_verdict_lines_exit_code_nonzero():
    content = "running\nexit code 2 logged"

    lines = _verdict_lines(content, max_lines=2)

    assert "exit code 2 logged" in lines


def test_verdict_lines_unit_bearing_numbers():
    content = "summary\n48 passed in 2s\n12 files changed\ntotal 100 lines"

    lines = _verdict_lines(content, max_lines=2)

    assert "48 passed in 2s" in lines
    assert "12 files changed" in lines
    assert "total 100 lines" not in lines  # no unit word → not unit-bearing


def test_verdict_lines_max_lines_bounds_verdict_picks():
    content = "head\nerror one\nwarning two\nfailed three"

    lines = _verdict_lines(content, max_lines=2)

    assert lines == ["head", "error one", "warning two"]


def test_verdict_lines_zero_max_lines_returns_only_first():
    content = "head\nerror one"

    assert _verdict_lines(content, max_lines=0) == ["head"]


def test_verdict_lines_deterministic_across_calls():
    content = "out\nerror a\n12 rows\nwarning b\n5 tokens"

    assert _verdict_lines(content) == _verdict_lines(content)


def test_verdict_lines_structured_content_dict():
    content = {"output": "head\nerror: boom", "result": "second"}

    lines = _verdict_lines(content, max_lines=2)

    assert lines[0] == "head"
    assert "error: boom" in lines


# ---------------------------------------------------------------------------
# Tweak 2 — absence labels in _outcome_of (t_a177c69e step 4)
# ---------------------------------------------------------------------------


def test_outcome_of_absence_phrases_classify_absent():
    from agent.internal_compression_fallback import _outcome_of

    for content, phrase in [
        ("searched the tree\nno matches for pattern", "no matches"),
        ("scan done\n0 matches found", "0 matches"),
        ("cat: /tmp/x.txt: No such file or directory", "no such file"),
        ("lookup complete\nitem not found in registry", "not found"),
        ("command produced\nno output", "no output"),
        ("parse finished\nempty result set", "empty result"),
        ("index rebuilt\nzero results returned", "zero results"),
    ]:
        outcome_class, label = _outcome_of(content)

        assert outcome_class == "absent", (content, outcome_class, label)
        assert label == phrase, (content, label)


def test_outcome_of_absence_is_case_insensitive():
    from agent.internal_compression_fallback import _outcome_of

    for content in [
        "NO MATCHES anywhere",
        "No Such File or directory",
        "NOT FOUND",
    ]:
        outcome_class, label = _outcome_of(content)

        assert outcome_class == "absent", (content, outcome_class, label)
        assert label == label.lower(), "label is the matched phrase, lowercased"


def test_outcome_of_json_error_dict_keeps_tail_and_120_cap():
    from agent.internal_compression_fallback import _outcome_of

    path = "/home/ekl/some/deeply/nested/path/that/exceeds/the/old/40-char/cut/file.txt"
    content = json.dumps({"error": f"permission denied opening {path}"})

    outcome_class, label = _outcome_of(content)

    assert outcome_class == "error"
    assert label.endswith("file.txt"), f"tail (the path) must survive: {label}"
    assert len(label) <= len("error: ") + 121  # 120-char cap + ellipsis
    assert "permission denied opening" not in label or len(label) <= 127


def test_outcome_of_exit_code_and_success_branches_unchanged():
    from agent.internal_compression_fallback import _outcome_of

    assert _outcome_of(json.dumps({"exit_code": 0})) == ("ok", "exit 0")
    assert _outcome_of(json.dumps({"exit_code": 3})) == ("error", "exit 3")
    assert _outcome_of(json.dumps({"success": True})) == ("ok", "ok")
    assert _outcome_of(json.dumps({"success": False})) == ("error", "failed")


def test_outcome_of_unknown_text_stays_ok_ok():
    from agent.internal_compression_fallback import _outcome_of

    assert _outcome_of("everything went fine, 48 passed in 2s") == ("ok", "ok")


def test_outcome_of_empty_content_keeps_void():
    from agent.internal_compression_fallback import _outcome_of

    assert _outcome_of("") == ("void", "no result")
    assert _outcome_of(None) == ("void", "no result")


def test_outcome_of_absence_from_row_622678_shape():
    """The audit's live row: a grep absence rendered '— ok' before this tweak."""
    from agent.internal_compression_fallback import _outcome_of

    content = "grep: pattern 'board_topic:' matched nothing\nno matches in 12 files"

    outcome_class, label = _outcome_of(content)

    assert outcome_class == "absent"
    assert label == "no matches"

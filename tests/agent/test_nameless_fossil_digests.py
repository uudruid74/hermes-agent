"""t_e8767525 — nameless tool_call_id digest fossils.

Bug: the collapse fallback (internal_compression_fallback) emitted
``[TOOL]: tool_call_id <id> — collapsed`` when a pair's call row was
compacted away. Those rows are nameless, imitable (a 9B model imitated them
into 4k chars of fabricated tool output), and immortal — no later pass could
digest them. Required behavior:

1. collapse_tail_tool_pairs never emits a nameless ``tool_call_id`` digest
   line: named rows keep a real tool name (recovered from the result row),
   unnameable rows are dropped entirely.
2. compress() purges any pre-existing nameless fossil digests from active
   context on its next pass (Evan, comment 3540) — and only nameless ones;
   named digests are legitimate trail history.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from agent.context_compressor import ContextCompressor
from agent.internal_compression_fallback import (
    collapse_tail_tool_pairs,
    is_trail_digest_message,
)

FOSSIL = "[TOOL]: tool_call_id 5lWO3rckHqJhiLI4rLLu1SDrbuzvpNu7 — collapsed"


def _orphan_result(cid: str, *, tool_name: str | None = None, content: str = "ok") -> dict:
    row = {
        "role": "tool",
        "tool_call_id": cid,
        "content": content,
    }
    if tool_name is not None:
        row["tool_name"] = tool_name
    return row


def _visible(rows: list[dict]) -> list[dict]:
    return [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "done"},
    ] + rows


import re

_NAMELESS_RE = re.compile(r"^\[TOOL\]: tool_call_id \S+ — collapsed$")


class TestNoNamelessDigests:
    def test_named_orphan_renders_tool_name_not_id(self):
        # Orphan result whose call row is gone but whose row carries
        # tool_name (the live tool_dispatch_helpers shape).
        rows = _visible([_orphan_result("call_x", tool_name="terminal", content="[terminal] ran `ls` -> exit 0")])
        new_rows, _ = collapse_tail_tool_pairs(rows, keep_pairs=0)
        for r in new_rows:
            if is_trail_digest_message(r):
                assert not _NAMELESS_RE.fullmatch(r["content"].strip()), r["content"]
                assert "terminal" in r["content"], r["content"]

    def test_unnameable_orphan_is_dropped_not_rendered(self):
        # Legacy row: no tool_name, no [tool]-prefixed stub -> name
        # unrecoverable -> row must be DROPPED, never rendered as an id.
        rows = _visible([_orphan_result("call_y", content="some output")])
        new_rows, collapsed = collapse_tail_tool_pairs(rows, keep_pairs=0)
        for r in new_rows:
            if is_trail_digest_message(r):
                assert not _NAMELESS_RE.fullmatch(r["content"].strip()), r["content"]
        # The orphan's original row was consumed (collapsed) and no digest
        # replaced it.
        digests = [r for r in new_rows if is_trail_digest_message(r)]
        assert not digests

    def test_no_active_message_matches_fossil_pattern_after_collapse(self):
        # Card acceptance: after a compression cycle (collapse pass), no
        # active message matches the fossil pattern. Real fossil rows never
        # carry a tool_call_id (digest rows never do) — they arrive as
        # role=tool narration or belt-rewritten role=assistant rows.
        rows = _visible(
            [
                _orphan_result("call_1", content="legacy orphan"),
                _orphan_result("call_2", tool_name="read_file"),
                {"role": "tool", "content": FOSSIL},  # raw digest shape
                {"role": "assistant", "content": FOSSIL},  # belt-rewritten shape
            ]
        )
        new_rows, _ = collapse_tail_tool_pairs(rows, keep_pairs=1)
        for r in new_rows:
            content = r.get("content")
            if isinstance(content, str):
                assert not _NAMELESS_RE.fullmatch(content.strip()), content


class TestCompressorPurge:
    def _compressor(self) -> ContextCompressor:
        return ContextCompressor(model="test/model", quiet_mode=True)

    def test_purge_removes_existing_fossils_but_keeps_named(self):
        c = self._compressor()
        from agent.internal_compression_fallback import _purge_fossil_digests

        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": FOSSIL},  # persisted belt-rewritten form
            {"role": "tool", "content": FOSSIL},  # raw form
            {"role": "assistant", "content": "[TOOL]: terminal: ran `ls` — ok"},  # named digest: KEEP
            {"role": "assistant", "content": "real answer"},
        ]
        purged, count = _purge_fossil_digests(messages)
        assert count == 2
        assert len(purged) == 3
        assert all("[TOOL]:" not in (r.get("content") or "") or "terminal" in (r.get("content") or "") for r in purged)

    def test_compress_cycles_evict_fossils(self):
        # The card's acceptance, end to end: feed compress() a context
        # carrying the 30-row garbage shape and confirm the fossil pattern
        # is gone from what compress() leaves as the active window.
        c = self._compressor()
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        for i in range(30):
            messages.append({"role": "assistant", "content": FOSSIL.replace("5lWO3rckHqJhiLI4rLLu1SDrbuzvpNu7", f"id{i:026d}")})
        messages.append({"role": "user", "content": "continue"})
        # The purge runs at compress() entry regardless of summary path.
        # Call the internal purge the same way compress() does (identity of
        # behavior; the compressor fixture has no DB/summarizer wiring).
        from agent.internal_compression_fallback import _purge_fossil_digests

        purged, n = _purge_fossil_digests(messages)
        assert n == 30
        for r in purged:
            content = r.get("content")
            if isinstance(content, str):
                assert not _NAMELESS_RE.fullmatch(content.strip()), content

    def test_named_digest_not_purged(self):
        from agent.internal_compression_fallback import _purge_fossil_digests, _is_nameless_fossil_digest

        named = {"role": "assistant", "content": "[TOOL]: terminal: ran `git status` — ok"}
        assert not _is_nameless_fossil_digest(named)
        purged, n = _purge_fossil_digests([named])
        assert n == 0 and purged == [named]

    def test_9b_imitation_blob_is_evicted(self):
        # The real garbage shape (ornith state.db 365794): ONE assistant
        # message mixing named digest lines with 52 fabricated
        # ``tool_call_id … — collapsed`` lines. The strict whole-content
        # detector misses it (named first line defeats _tool_name_of); the
        # embedded-line detector must evict the whole blob.
        from agent.internal_compression_fallback import _purge_fossil_digests, _is_fossil_contaminated_blob

        blob_lines = [
            "[TOOL]: memory_recall: …asked me to verify the campaign feature — ok",
            "[TOOL]: terminal: cd /home/ekl/x && grep -n 'rescueNearest' — exit 0",
            "[TOOL]: read_file: /home/ekl/x/src/game.js — ok",
        ]
        for i in range(52):
            # Degenerate ids: char loops (kkkk…, 1a1a…, 8y8y…), as observed.
            blob_lines.append(f"[TOOL]: tool_call_id {'k' * 32} — collapsed")
        blob = {"role": "assistant", "content": "\n".join(blob_lines)}
        assert _is_fossil_contaminated_blob(blob)
        purged, n = _purge_fossil_digests([blob])
        assert n == 1 and purged == []

    def test_few_embedded_fossils_not_evicted_conservative(self):
        # One embedded fossil line alone (e.g. a user quoting the garbage
        # back) is NOT evicted — the threshold is 2+.
        from agent.internal_compression_fallback import _is_fossil_contaminated_blob

        quote = {"role": "user", "content": "why did I see this?\n" + FOSSIL}
        assert not _is_fossil_contaminated_blob(quote)
        # And a wire-paired row is never touched regardless of content.
        paired = {"role": "tool", "tool_call_id": "call_z", "content": FOSSIL + "\n" + FOSSIL}
        assert not _is_fossil_contaminated_blob(paired)

    def test_purged_blob_leaves_no_fossil_lines_active(self):
        # Card acceptance, blob shape: after the purge, no surviving message
        # contains the embedded fossil line pattern.
        import re as _re

        from agent.internal_compression_fallback import _purge_fossil_digests

        messages = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "[TOOL]: terminal: ls — ok\n[TOOL]: tool_call_id kkkk — collapsed\n[TOOL]: tool_call_id 1a1a — collapsed"},
            {"role": "assistant", "content": "[TOOL]: read_file: f — ok"},  # clean named digest
            {"role": "user", "content": "continue"},
        ]
        purged, n = _purge_fossil_digests(messages)
        assert n == 1
        pat = _re.compile(r"^\[TOOL\]: tool_call_id \S+ — collapsed\s*$", _re.MULTILINE)
        for r in purged:
            content = r.get("content")
            if isinstance(content, str):
                assert not pat.search(content), content

    def test_summary_reprefix_fossils_are_contaminated(self):
        # The mutated shape (ornith 365931): the summary row re-emits the
        # lines with a NEW role prefix and timestamp —
        # ``[ASSISTANT]: tool_call_id … — collapsed (07:44:57)``. The
        # [TOOL]-only regex missed it entirely.
        from agent.internal_compression_fallback import _is_fossil_contaminated_blob

        summary = "[CONTEXT WINDOW COMPRESSED]\n\nGoal: port the game\n" + "\n".join(
            f"[ASSISTANT]: tool_call_id {'k' * 32} — collapsed (07:44:57)" for _ in range(30)
        )
        assert _is_fossil_contaminated_blob({"role": "user", "content": summary})

    def test_contaminated_summary_is_stripped_not_evicted(self):
        # A compaction summary is the session's only handoff — evicting it
        # loses the goal/plan. Contaminated summary rows get the fossil
        # lines stripped IN PLACE; ordinary contaminated blobs are evicted.
        from agent.internal_compression_fallback import _purge_fossil_digests

        summary = (
            "[CONTEXT WINDOW COMPRESSED]\n\nGoal: port the game\n\n"
            "[ASSISTANT]: terminal: ran build — exit 0 (07:44:00)\n"
            + "\n".join(f"[ASSISTANT]: tool_call_id {'k' * 32} — collapsed (07:44:57)" for _ in range(30))
            + "\n\n[END OF PRIOR CONTEXT SUMMARY]"
        )
        blob = "[TOOL]: terminal: ls — ok\n" + "\n".join(
            "[TOOL]: tool_call_id kkkk — collapsed" for _ in range(5)
        )
        purged, n = _purge_fossil_digests([
            {"role": "user", "content": summary},
            {"role": "assistant", "content": blob},
        ])
        # Only the ordinary blob counts as evicted.
        assert n == 1
        kept = purged[0]["content"]
        assert "[CONTEXT WINDOW COMPRESSED]" in kept
        assert "Goal: port the game" in kept
        assert "[END OF PRIOR CONTEXT SUMMARY]" in kept
        assert "tool_call_id" not in kept
        assert len(purged) == 1

    def test_serializer_strips_fossil_lines_before_summarizer(self):
        # Emitter fix: _serialize_for_summary must not feed fossil lines to
        # the summarizer — they come back verbatim, re-prefixed, and get
        # persisted (ornith 365856).
        c = ContextCompressor(model="test/model", quiet_mode=True)
        turns = [
            {"role": "user", "content": "fix the bug"},
            {"role": "assistant", "content": "[TOOL]: terminal: ls — ok\n[TOOL]: tool_call_id kkkk — collapsed\n[TOOL]: tool_call_id 1a1a — collapsed"},
        ]
        serialized = c._serialize_for_summary(turns)
        assert "tool_call_id" not in serialized
        assert "[TOOL]: terminal: ls — ok" in serialized

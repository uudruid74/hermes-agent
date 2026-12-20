"""t_06627c37 — named trail digests must not read as tool-call serialization.

Ornith 2026-12-19 20:21 / 21:14 (session 20261219_042714_1cddb87c): after a
compression the model emitted tool calls as PLAIN TEXT — assistant message,
``tool_calls=NULL``, ``finish_reason=stop``, content made of
``[TOOL]: terminal: <cmd> — exit 0`` lines — and the gateway delivered it to
Evan as chat. The template it copied was the legitimate trail-digest shape:
``collapse_tail_tool_pairs`` emits ``[TOOL]: <tool>: <cmd> — <outcome>``
rows, and ``repair_message_sequence``'s pre-pass rewrites ``role=tool``
digest rows (invalid OpenAI wire shape without ``tool_call_id``) to
``role=assistant`` narration — persisted, so the bait lived in every later
request (377043: eight digest lines fused into one assistant blob).

Fixes pinned here:
  1. Digest lines emit with the prose prefix ``[RECAP]: `` — not the
     tool-call-serialization shape — while detection still accepts BOTH
     shapes (legacy rows stay recognized).
  2. Persisted ``[TOOL]: `` digest rows (either role, no tool_calls) are
     re-tagged to ``[RECAP]: `` in place by the belt, scrubbing the
     imitation template from every later request.
  3. ``is_digest_imitation_turn``: an assistant turn made only of digest
     lines with no ``tool_calls`` is recognised as a dropped tool call in
     disguise (never delivered as chat; the loop re-prompts).
"""

import json

from agent.internal_compression_fallback import (
    _TRAIL_DIGEST_EMIT_PREFIX,
    collapse_tail_tool_pairs,
    is_digest_imitation_turn,
    is_trail_digest_message,
    retag_legacy_digest_content,
)


def _pair(i: int, cmd: str = "grep -rn pattern ."):
    return [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_%d" % i, "type": "function",
             "function": {"name": "terminal", "arguments": json.dumps({"command": cmd})}}]},
        {"role": "tool", "tool_call_id": "call_%d" % i,
         "tool_name": "terminal", "content": '{"output": "done", "exit_code": 0}'},
    ]


class TestEmitShapeIsRecapNotSerialization:
    def test_collapsed_pairs_emit_recap_prefix(self):
        msgs = []
        for i in range(10):
            msgs.extend(_pair(i))
        out, _collapsed = collapse_tail_tool_pairs(msgs, 2)
        digests = [
            m for m in out
            if m.get("role") == "tool" and isinstance(m.get("content"), str)
            and (m["content"].startswith("[RECAP]: ") or m["content"].startswith("[TOOL]: "))
        ]
        assert digests, "collapse must emit digest rows"
        for m in digests:
            assert m["content"].startswith(_TRAIL_DIGEST_EMIT_PREFIX), (
                f"digest must use the [RECAP] emit shape, got: {m['content']!r}"
            )
            assert not m["content"].startswith("[TOOL]: "), (
                "no emitted digest may carry the tool-call-serialization prefix"
            )

    def test_detection_accepts_both_shapes(self):
        assert is_trail_digest_message(
            {"role": "tool", "content": "[TOOL]: terminal: x — exit 0"})
        assert is_trail_digest_message(
            {"role": "tool", "content": "[RECAP]: terminal: x — exit 0"})
        assert not is_trail_digest_message(
            {"role": "tool", "content": "[RECAP]: terminal: x — exit 0", "tool_call_id": "c1"})


class TestLegacyRetag:
    def test_assistant_digest_blob_retagged(self):
        # The persisted 377043 shape: belt-rewritten narration, 8 digest lines.
        blob = "\n".join(f"[TOOL]: terminal: cmd {i} — exit 0" for i in range(8))
        msg = {"role": "assistant", "content": blob}
        assert retag_legacy_digest_content(msg) is True
        assert msg["content"].startswith("[RECAP]: ")
        assert "[TOOL]: " not in msg["content"]

    def test_wired_rows_never_retagged(self):
        msg = {"role": "assistant", "tool_calls": [{"id": "c1"}],
               "content": "[TOOL]: terminal: x — exit 0"}
        assert retag_legacy_digest_content(msg) is False
        assert msg["content"].startswith("[TOOL]: ")

    def test_tool_role_digest_rows_retagged_in_place(self):
        msg = {"role": "tool", "content": "[TOOL]: read_file: /a — exit 0"}
        assert retag_legacy_digest_content(msg) is True
        assert msg["content"] == "[RECAP]: read_file: /a — exit 0"
        # Still detected as a digest row afterwards (role=tool, no id).
        assert is_trail_digest_message(msg)


class TestImitationTurnDetection:
    def test_pure_digest_assistant_turn_is_detected(self):
        blob = "\n".join(f"[TOOL]: terminal: cmd {i} — exit 0" for i in range(8))
        assert is_digest_imitation_turn({"role": "assistant", "content": blob})
        assert is_digest_imitation_turn(
            {"role": "assistant", "content": blob.replace("[TOOL]: ", "[RECAP]: ")})

    def test_multiline_heredoc_digest_entries_are_detected(self):
        # The live 377069 shape: two digest ENTRIES spanning ten physical
        # lines (heredoc EOF blocks). Entry-level, not line-level, match.
        blob = (
            "[TOOL]: terminal: cd /x && python3 << 'EOF'\n"
            "import sqlite3\n"
            "rows = conn.execute('SELECT 1')\n"
            "EOF\n"
            "[TOOL]: terminal: cd /x && python3 << 'EOF'\n"
            "rows = conn.execute('SELECT 2')\n"
            "EOF"
        )
        assert is_digest_imitation_turn({"role": "assistant", "content": blob})

    def test_real_content_is_not_flagged(self):
        assert not is_digest_imitation_turn({
            "role": "assistant",
            "content": "I fixed the bug and ran the tests.\n[TOOL]: terminal: make test — exit 0",
        })
        assert not is_digest_imitation_turn({
            "role": "assistant", "content": "plain answer, no digest lines",
        })
        # tool_calls present → a real call turn, never flagged
        assert not is_digest_imitation_turn({
            "role": "assistant", "content": "[TOOL]: terminal: x — exit 0",
            "tool_calls": [{"id": "c1", "type": "function",
                            "function": {"name": "terminal", "arguments": "{}"}}],
        })
        # Single digest line — could be a legitimate quote; leave alone.
        assert not is_digest_imitation_turn({
            "role": "assistant", "content": "[TOOL]: terminal: x — exit 0",
        })

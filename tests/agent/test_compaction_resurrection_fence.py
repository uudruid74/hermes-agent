"""Resurrection fence (t_c2474c63): archive_and_compact must not re-emit
already-compacted rows as active.

Zephyr 2026-12-19: a compaction re-emitted 4 rows that were compacted weeks
earlier as fresh active=1 copies — one a real user message the model obeyed as
a live turn. Root cause: rewrite-flow inserts skip cross-unit dedup by design
(t_4b1721cb — same-content different-clock LIVE pairs must survive), and the
no-duplicates DELETE spans only the active=0+compacted=1 set, so an active
byte-twin of an archived row always survives. The fence skips any input row
whose (role, content, tool_calls) core identity matches a row that was
compacted=1 BEFORE the transaction, and never touches the live tail.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from hermes_state import SessionDB


def _fresh_db(tmp: str) -> SessionDB:
    db = SessionDB(db_path=Path(tmp) / "state.db")
    db.create_session("s1", "test", model="test/model")
    return db


def test_resurrected_user_row_dropped():
    """The card's headline case: an archived REAL user turn must not come back
    as an active row on a later compaction whose input still contains it."""
    with TemporaryDirectory() as tmp:
        db = _fresh_db(tmp)
        db.append_messages_batch("s1", [
            {"role": "user", "content": "Find out why Wintermute is stuck",
             "timestamp": 1000.0},
        ])
        # First compaction: soft-archives the user row, inserts a summary row.
        db.archive_and_compact("s1", [
            {"role": "user", "content": "[SUMMARY] user asked about Wintermute",
             "timestamp": 1001.0},
        ])
        assert all(r["active"] == 1 for r in db.get_messages("s1"))

        # Simulate the scrambled window: the archived user row's byte-twin
        # rides in the next compaction's input. The fence must drop it —
        # the compacted copy stays discoverable, no new active twin appears.
        db.archive_and_compact("s1", [
            {"role": "user", "content": "[SUMMARY] user asked about Wintermute",
             "timestamp": 1001.0},
            {"role": "user", "content": "Find out why Wintermute is stuck",
             "timestamp": 1000.0},
        ])
        active_contents = [r["content"] for r in db.get_messages("s1")]
        assert "Find out why Wintermute is stuck" not in active_contents, (
            "resurrected row re-emitted as active — fence failed"
        )
        assert "[SUMMARY] user asked about Wintermute" in active_contents


def test_tail_carry_forward_not_eaten():
    """Rows that were ACTIVE pre-txn (the protected tail) restaged into
    compacted_messages must survive even though this same transaction
    archives them — the fence only matches rows compacted BEFORE the txn."""
    with TemporaryDirectory() as tmp:
        db = _fresh_db(tmp)
        db.append_messages_batch("s1", [
            {"role": "user", "content": "hello", "timestamp": 1000.0},
            {"role": "assistant", "content": "Hi!", "timestamp": 1001.0},
        ])
        inserted = db.archive_and_compact("s1", [
            {"role": "user", "content": "hello", "timestamp": 1000.0},
            {"role": "assistant", "content": "Hi!", "timestamp": 1001.0},
        ])
        rows = db.get_messages("s1")
        assert inserted == 2
        assert len(rows) == 2
        assert rows[0]["content"] == "hello"
        assert rows[1]["content"] == "Hi!"


def test_different_identity_same_content_kept():
    """Same content under a DIFFERENT core identity (tool result echoing user
    text) is not a twin — must survive the fence (identity is the triple)."""
    with TemporaryDirectory() as tmp:
        db = _fresh_db(tmp)
        db.append_messages_batch("s1", [
            {"role": "user", "content": "same text", "timestamp": 1000.0},
        ])
        db.archive_and_compact("s1", [
            {"role": "user", "content": "[SUMMARY]", "timestamp": 1001.0},
        ])
        db.archive_and_compact("s1", [
            {"role": "user", "content": "[SUMMARY]", "timestamp": 1001.0},
            {"role": "tool", "tool_call_id": "call-x", "content": "same text",
             "timestamp": 2000.0},
        ])
        rows = db.get_messages("s1")
        assert any(
            r["role"] == "tool" and r["content"] == "same text" for r in rows
        ), "different identity wrongly dropped by the fence"


def test_clean_input_untouched():
    """No compacted rows in input, no compacted history → insert count exact,
    zero warnings-worthy drops."""
    with TemporaryDirectory() as tmp:
        db = _fresh_db(tmp)
        db.append_messages_batch("s1", [
            {"role": "user", "content": "q", "timestamp": 1000.0},
        ])
        inserted = db.archive_and_compact("s1", [
            {"role": "user", "content": "sum only", "timestamp": 1001.0},
        ])
        assert inserted == 1
        assert [r["content"] for r in db.get_messages("s1")] == ["sum only"]


def test_tool_calls_twin_also_fenced():
    """Assistant tool-call rows resurrect too — identity includes tool_calls
    JSON. The twin with identical call id + arguments must be dropped."""
    with TemporaryDirectory() as tmp:
        db = _fresh_db(tmp)
        db.append_messages_batch("s1", [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call-1", "type": "function",
                 "function": {"name": "terminal",
                              "arguments": '{"command": "ls"}'}}],
            "timestamp": 1000.0},
        ])
        db.archive_and_compact("s1", [
            {"role": "user", "content": "[SUMMARY]", "timestamp": 1001.0},
        ])
        db.archive_and_compact("s1", [
            {"role": "user", "content": "[SUMMARY]", "timestamp": 1001.0},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call-1", "type": "function",
                 "function": {"name": "terminal",
                              "arguments": '{"command": "ls"}'}}],
            "timestamp": 1000.0},
        ])
        rows = db.get_messages("s1")
        assert not any(
            r["role"] == "assistant" and r.get("tool_calls") for r in rows
        ), "resurrected assistant tool-call carrier re-emitted as active"


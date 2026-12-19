"""Injector-pair purge (t_c2474c63, Fault 3): compaction must drop the
synthetic memory_recall pairs the injector splices into live history —
never persist them, never summarize them into the handoff.
"""

import json

from agent.conversation_compression import (
    _is_memory_recall_call_id,
    _memory_recall_pair_ids,
    _strip_memory_recall_pairs,
)


def _pair(turn_hash="3f9c2d1e88", n=0, query="what broke", content="<memory-context>recalled</memory-context>"):
    """Build the exact pair shape the conversation loop inserts."""
    call_id = f"memory_recall_{turn_hash}_{n}"
    assistant = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": "memory_recall",
                         "arguments": json.dumps({"query": query})},
        }],
        "display_kind": "hidden",
        "timestamp": 1000.0,
    }
    tool = {
        "role": "tool",
        "tool_call_id": call_id,
        "content": content,
        "display_kind": "hidden",
        "timestamp": 1000.5,
    }
    return assistant, tool


def test_real_pair_shape_matches():
    assistant, _tool = _pair(turn_hash="a1b2c3d4e5")
    assert _is_memory_recall_call_id("memory_recall_a1b2c3d4e5_0")
    assert _memory_recall_pair_ids([assistant]) == {
        "memory_recall_a1b2c3d4e5_0"
    }


def test_id_shaped_but_wrong_function_not_paired():
    """A non-injector tool call that happens to LOOK like the id shape (a real
    user tool named memory_recall without the suffix pattern, or another
    function reusing the prefix) must NOT be paired — identity is
    self-verifying via the function name."""
    assistant = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "memory_recall_a1b2c3d4e5_0",
            "type": "function",
            "function": {"name": "terminal", "arguments": "{}"},
        }],
    }
    assert _memory_recall_pair_ids([assistant]) == set()


def test_non_matching_ids_untouched():
    """Real tool calls (random provider ids) must never be dropped."""
    assistant = {
        "role": "assistant", "content": "",
        "tool_calls": [{"id": "call_ab12cd34", "type": "function",
                        "function": {"name": "terminal", "arguments": "{}"}}],
    }
    tool = {"role": "tool", "tool_call_id": "call_ab12cd34",
            "content": "out", "timestamp": 5.0}
    msgs = [
        {"role": "user", "content": "hi"},
        assistant, tool,
        {"role": "assistant", "content": "done"},
    ]
    out = _strip_memory_recall_pairs(msgs)
    assert out is msgs or len(out) == len(msgs)
    assert {id(m) for m in out} == {id(m) for m in msgs}


def test_both_halves_dropped_when_separated():
    """Match by tool_call_id, NOT adjacency — a repair path that separates
    the halves still purges both."""
    assistant, tool = _pair()
    msgs = [
        {"role": "user", "content": "before"},
        assistant,
        {"role": "user", "content": "between"},
        tool,
        {"role": "assistant", "content": "after"},
    ]
    out = _strip_memory_recall_pairs(msgs)
    roles = [m["content"] for m in out]
    assert roles == ["before", "between", "after"]


def test_tool_row_with_matching_id_dropped_even_without_assistant_half():
    _assistant, tool = _pair()
    msgs = [{"role": "user", "content": "keep"}, tool]
    out = _strip_memory_recall_pairs(msgs)
    assert [m["content"] for m in out] == ["keep"]


def test_empty_and_non_dict_rows_pass_through():
    msgs = [{"role": "user", "content": "x"}, None, "raw-string"]
    out = _strip_memory_recall_pairs(msgs)
    assert out == msgs


def test_no_pairs_returns_input_object():
    msgs = [{"role": "user", "content": "plain session"}]
    out = _strip_memory_recall_pairs(msgs)
    assert out is msgs


def test_real_pair_shape_from_live_injection():
    """The exact id format minted by conversation_loop: sha256[:10] hex + '_<n>'."""
    import hashlib
    h = hashlib.sha256(b"2026-12-19-turn").hexdigest()[:10]
    assistant, tool = _pair(turn_hash=h, n=1)
    out = _strip_memory_recall_pairs([
        {"role": "user", "content": "live turn"},
        assistant, tool,
        {"role": "assistant", "content": "real work"},
    ])
    assert [m.get("content") for m in out] == ["live turn", "real work"]

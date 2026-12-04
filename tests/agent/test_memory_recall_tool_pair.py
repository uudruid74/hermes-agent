"""Step 5 (injection-as-tool-result): the synthetic assistant→tool pair is
spliced into the API build after the current-turn user message.

Acceptance: pair presence, position, id stability across two simulated
iterations, and unchanged bytes elsewhere. Gate off ⇒ no pair and legacy
flattening (already covered at the turn_context layer; here wire-level).
"""

import json
import os
import shutil
import tempfile
import threading
from unittest.mock import patch

import pytest

from hermes_state import SessionDB
from tests.agent.test_api_content_sidecar import (
    _MockHandler,
    _chat_requests,
    _text_resp,
    _tc_resp,
    _user_messages,
)

BLOCK_TEXT = (
    '[fabric] {"source":"memoryos","timestamp":"2026-12-04T00:00:00Z",'
    '"blocks":{"fabric":{"count":1,"entries":[{"tag":"abcdef",'
    '"summary":"decided tool-role injection"}]}}}'
)


@pytest.fixture(autouse=True)
def _no_ephemeral_neighbor_injections():
    """Isolate the DB-state-dependent per-turn injections (ego ratings and
    active-plan-state) — they ride the same user-message composition and are
    pinned in test_api_content_sidecar; leaking them here would break the
    byte-exact user-content assertions."""
    with (
        patch("agent.turn_context._build_ratings_injection", lambda agent: ""),
        patch("agent.turn_context.active_plan_api_context", lambda agent: ""),
    ):
        yield


def _payload_hook_result(query):
    return [
        {
            "context": "PLUGIN-CTX",
            "memory_tool_result": {
                "tool_name": "memory_recall",
                "query": query,
                "content": BLOCK_TEXT,
            },
        }
    ]


@pytest.fixture()
def wire_env_payload():
    _MockHandler.captured_requests = []
    _MockHandler.response_queue = []
    from http.server import HTTPServer

    srv = HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    test_home = tempfile.mkdtemp(prefix="hermes_recall_pair_")
    os.makedirs(os.path.join(test_home, ".hermes"))
    prev_home = os.environ.get("HERMES_HOME")
    os.environ["HERMES_HOME"] = os.path.join(test_home, ".hermes")

    from pathlib import Path

    from run_agent import AIAgent

    db = SessionDB(db_path=Path(test_home) / "state.db")
    sid = "sess-wire-pair"

    def make_agent():
        agent = AIAgent(
            api_key="test-key", base_url=f"http://127.0.0.1:{port}/v1",
            provider="openai-compat", model="test-model",
            max_iterations=10, enabled_toolsets=[],
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            save_trajectories=False, platform="cli",
            session_db=db, session_id=sid,
        )
        agent.valid_tool_names = {"read_file"}
        return agent

    try:
        with patch(
            "hermes_cli.plugins.invoke_hook",
            side_effect=lambda hook, **kw: (
                _payload_hook_result(kw.get("user_message", ""))
                if hook == "pre_llm_call"
                else []
            ),
        ):
            yield make_agent, _MockHandler, db, sid
    finally:
        srv.shutdown()
        db.close()
        shutil.rmtree(test_home, ignore_errors=True)
        if prev_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = prev_home


class TestMemoryRecallToolPairSplice:
    def test_pair_spliced_after_current_user_message(self, wire_env_payload):
        make_agent, handler, db, sid = wire_env_payload
        agent = make_agent()
        handler.response_queue.append(_text_resp("done"))

        agent.run_conversation("hello please", conversation_history=[], task_id="t")

        reqs = _chat_requests(handler)
        assert len(reqs) == 1
        msgs = reqs[0]["messages"]

        # The legacy context is NOT flattened (no double injection): the user
        # message goes out clean.
        user_rows = [m for m in msgs if m.get("role") == "user"]
        assert user_rows[0]["content"] == "hello please"

        ui = next(i for i, m in enumerate(msgs) if m.get("role") == "user")
        ast = msgs[ui + 1]
        tool = msgs[ui + 2]

        assert ast["role"] == "assistant"
        assert ast.get("content") == ""
        assert len(ast["tool_calls"]) == 1
        tc = ast["tool_calls"][0]
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "memory_recall"
        assert json.loads(tc["function"]["arguments"]) == {"query": "hello please"}

        assert tool["role"] == "tool"
        assert tool["tool_call_id"] == tc["id"]
        assert tool["content"] == BLOCK_TEXT

    def test_pair_ids_stable_across_iterations(self, wire_env_payload):
        """Two API calls in one turn: identical pair bytes (prompt-cache)."""
        make_agent, handler, db, sid = wire_env_payload
        agent = make_agent()
        handler.response_queue.append(_tc_resp("read_file", '{"file_path": "/x"}'))
        handler.response_queue.append(_text_resp("done"))

        agent.run_conversation("hello please", conversation_history=[], task_id="t")

        reqs = _chat_requests(handler)
        assert len(reqs) == 2
        pairs = []
        for req in reqs:
            msgs = req["messages"]
            ui = next(i for i, m in enumerate(msgs) if m.get("role") == "user")
            ast = msgs[ui + 1]
            tool = msgs[ui + 2]
            pairs.append((ast, tool))
        first_id = pairs[0][0]["tool_calls"][0]["id"]
        assert pairs[1][0]["tool_calls"][0]["id"] == first_id
        assert (
            pairs[0][0]["tool_calls"][0]["function"]["arguments"]
            == pairs[1][0]["tool_calls"][0]["function"]["arguments"]
        )
        assert pairs[0][1]["content"] == pairs[1][1]["content"] == BLOCK_TEXT

    def test_no_sidecar_fields_on_wire(self, wire_env_payload):
        make_agent, handler, db, sid = wire_env_payload
        agent = make_agent()
        handler.response_queue.append(_text_resp("done"))

        agent.run_conversation("hello please", conversation_history=[], task_id="t")

        for req in _chat_requests(handler):
            for m in req.get("messages", []):
                assert "api_content" not in m
                assert "display_kind" not in m

    def test_gate_off_no_pair_legacy_flatten(self, wire_env_payload):
        """Gate off: the payload is not stashed, the legacy context string is
        flattened into the user message exactly as before — and no pair."""
        make_agent, handler, db, sid = wire_env_payload
        agent = make_agent()
        handler.response_queue.append(_text_resp("done"))

        with patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"memory": {"inject_as_tool_result": False}},
        ):
            agent.run_conversation("hello please", conversation_history=[], task_id="t")

        reqs = _chat_requests(handler)
        assert len(reqs) == 1
        msgs = reqs[0]["messages"]
        user_rows = [m for m in msgs if m.get("role") == "user"]
        assert "PLUGIN-CTX" in user_rows[0]["content"]
        assert all(m.get("role") != "tool" for m in msgs)


def _pair_after(msgs, user_content):
    ui = next(
        i for i, m in enumerate(msgs)
        if m.get("role") == "user" and m.get("content") == user_content
    )
    return msgs[ui + 1], msgs[ui + 2]


class TestMemoryRecallToolPairPersistence:
    """Step 6: the synthetic pair persists (display_kind="hidden") and the
    next turn replays the exact bytes — the prompt-cache invariant."""

    def test_pair_round_trips_byte_identical(self, wire_env_payload):
        make_agent, handler, db, sid = wire_env_payload

        # ── Turn N: inject, send, flush ──
        agent1 = make_agent()
        handler.response_queue.append(_text_resp("done"))
        agent1.run_conversation("hello please", conversation_history=[], task_id="t1")

        reqs1 = _chat_requests(handler)
        assert len(reqs1) == 1
        send1_ast, send1_tool = _pair_after(reqs1[0]["messages"], "hello please")
        send1_id = send1_ast["tool_calls"][0]["id"]
        assert send1_id.startswith("memory_recall_")
        assert send1_tool["content"] == BLOCK_TEXT

        # ── Reload from the store: pair rows persisted with hidden kind ──
        history = db.get_messages_as_conversation(sid)
        pair_rows = [
            m for m in history
            if (m.get("role") == "tool" and m.get("tool_call_id")
                and str(m["tool_call_id"]).startswith("memory_recall_"))
        ]
        assert len(pair_rows) == 1
        assert pair_rows[0]["content"] == BLOCK_TEXT
        assert pair_rows[0]["display_kind"] == "hidden"
        ast_rows = [
            m for m in history
            if (m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list)
                and m["tool_calls"]
                and str(m["tool_calls"][0].get("id", "")).startswith("memory_recall_"))
        ]
        assert len(ast_rows) == 1
        assert ast_rows[0]["tool_calls"][0]["id"] == send1_id
        assert ast_rows[0]["display_kind"] == "hidden"

        # ── Turn N+1: fresh agent replays the pair byte-identically ──
        handler.response_queue.append(_text_resp("done"))
        handler.captured_requests = []
        agent2 = make_agent()
        agent2.run_conversation(
            "second question", conversation_history=history, task_id="t2"
        )

        reqs2 = _chat_requests(handler)
        assert len(reqs2) == 1
        msgs2 = reqs2[0]["messages"]
        old_ast, old_tool = _pair_after(msgs2, "hello please")
        assert old_ast["tool_calls"][0]["id"] == send1_id
        assert old_ast["tool_calls"][0]["function"]["arguments"] == (
            send1_ast["tool_calls"][0]["function"]["arguments"]
        )
        assert old_tool["content"] == BLOCK_TEXT
        # The new turn's own pair is spliced after the new user message.
        new_ast, new_tool = _pair_after(msgs2, "second question")
        assert new_ast["tool_calls"][0]["function"]["name"] == "memory_recall"
        assert json.loads(new_ast["tool_calls"][0]["function"]["arguments"]) == {
            "query": "second question"
        }
        assert new_tool["content"] == BLOCK_TEXT
        # No hidden metadata ever reaches the wire.
        for m in msgs2:
            assert "display_kind" not in m


# ---------------------------------------------------------------------------
# Step 8 hardening
# ---------------------------------------------------------------------------


class TestStep8GateOffGolden:
    """(a) Golden: gate off ⇒ the composed current-turn user message and full
    api_messages are byte-identical to the pre-change legacy shape (context
    flattened into the user message, no tool rows anywhere), and stable
    across repeated runs."""

    def test_gate_off_full_request_bytes_match_legacy_snapshot(
        self, wire_env_payload
    ):
        make_agent, handler, db, sid = wire_env_payload
        agent = make_agent()
        handler.response_queue.append(_text_resp("done"))

        with patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"memory": {"inject_as_tool_result": False}},
        ):
            agent.run_conversation("hello please", conversation_history=[], task_id="t")

        reqs = _chat_requests(handler)
        assert len(reqs) == 1
        msgs = reqs[0]["messages"]

        # Full request list: exactly the legacy shape — one user message
        # (with flattened plugin context), no memory_recall rows anywhere.
        users = [m for m in msgs if m.get("role") == "user"]
        assert len(users) == 1
        assert users[0]["content"] == "hello please\n\nPLUGIN-CTX"
        assert all("tool_calls" not in m for m in msgs)
        assert all(m.get("role") != "tool" for m in msgs)

    def test_gate_off_request_deterministic_across_runs(self, wire_env_payload):
        make_agent, handler, db, sid = wire_env_payload
        snapshots = []
        for _ in range(2):
            handler.captured_requests = []
            agent = make_agent()
            handler.response_queue.append(_text_resp("done"))
            with patch(
                "hermes_cli.config.load_config_readonly",
                return_value={"memory": {"inject_as_tool_result": False}},
            ):
                agent.run_conversation(
                    "hello please", conversation_history=[], task_id="t"
                )
            reqs = _chat_requests(handler)
            assert len(reqs) == 1
            snapshots.append(json.dumps(reqs[0], sort_keys=True))
        assert snapshots[0] == snapshots[1]


class TestStep8StrictProviderSanitize:
    """(d) Strict-provider sanitize: the pair must survive
    _sanitize_tool_calls_for_strict_api (Mistral-shape model) and
    _canonicalize_api_tool_calls untouched — the pair is a real tool call and
    must not be mangled or dropped."""

    def _make_pair(self):
        ast = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "memory_recall_abc123_0",
                    "type": "function",
                    "function": {
                        "name": "memory_recall",
                        "arguments": '{"query": "hello please"}',
                    },
                }
            ],
        }
        tool = {"role": "tool", "tool_call_id": "memory_recall_abc123_0", "content": BLOCK_TEXT}
        return ast, tool

    def test_strict_sanitize_keeps_pair(self):
        from run_agent import AIAgent

        ast, tool = self._make_pair()
        for m in (ast, tool):
            out = AIAgent._sanitize_tool_calls_for_strict_api(
                m, model="mistral-large-latest"
            )
            assert out is not None
            if m["role"] == "assistant":
                assert out["tool_calls"][0]["id"] == "memory_recall_abc123_0"
                assert out["tool_calls"][0]["type"] == "function"
                assert out["tool_calls"][0]["function"]["name"] == "memory_recall"
                assert json.loads(out["tool_calls"][0]["function"]["arguments"]) == {
                    "query": "hello please"
                }
            else:
                assert out["tool_call_id"] == "memory_recall_abc123_0"
                assert out["content"] == BLOCK_TEXT

    def test_canonicalize_keeps_pair_bytes(self):
        from agent.conversation_loop import _canonicalize_api_tool_calls

        ast, tool = self._make_pair()
        msgs = [ast, tool]
        _canonicalize_api_tool_calls(msgs)  # in-place; returns None
        assert len(msgs) == 2
        assert msgs[0]["tool_calls"][0]["id"] == "memory_recall_abc123_0"
        assert json.loads(msgs[0]["tool_calls"][0]["function"]["arguments"]) == {
            "query": "hello please"
        }
        assert msgs[1]["tool_call_id"] == "memory_recall_abc123_0"
        assert msgs[1]["content"] == BLOCK_TEXT


class TestStep8AnthropicTransport:
    """(e) Anthropic transport: the pair must convert to well-formed
    tool_use/tool_result content blocks (request-builder unit test — no live
    key required). Anthropic pairing strictness is the known hazard."""

    def test_pair_converts_to_tool_use_tool_result(self):
        from agent.anthropic_adapter import convert_messages_to_anthropic

        messages = [
            {"role": "user", "content": "hello please"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "memory_recall_abc123_0",
                        "type": "function",
                        "function": {
                            "name": "memory_recall",
                            "arguments": '{"query": "hello please"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "memory_recall_abc123_0",
                "content": BLOCK_TEXT,
            },
        ]

        system, converted = convert_messages_to_anthropic(messages)

        # assistant → tool_use content block
        ast_msg = next(m for m in converted if m["role"] == "assistant")
        blocks = ast_msg["content"]
        tool_use = [b for b in blocks if b.get("type") == "tool_use"]
        assert len(tool_use) == 1
        assert tool_use[0]["id"] == "memory_recall_abc123_0"
        assert tool_use[0]["name"] == "memory_recall"
        assert tool_use[0]["input"] == {"query": "hello please"}

        # tool → tool_result inner block
        user_msg = next(m for m in reversed(converted) if m["role"] == "user")
        assert isinstance(user_msg["content"], list)
        tool_result = [
            b for b in user_msg["content"] if b.get("type") == "tool_result"
        ]
        assert len(tool_result) == 1
        assert tool_result[0]["tool_use_id"] == "memory_recall_abc123_0"
        assert tool_result[0]["content"] == BLOCK_TEXT

    def test_pair_survives_orphan_strip(self):
        """The pair must not be stripped as an orphan: both sides are present
        and adjacent. (Regression guard for _strip_orphan_tool_pairs.)"""
        from agent.anthropic_adapter import convert_messages_to_anthropic

        messages = [
            {"role": "user", "content": "hello please"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "memory_recall_abc123_0",
                        "type": "function",
                        "function": {
                            "name": "memory_recall",
                            "arguments": '{"query": "hello please"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "memory_recall_abc123_0",
                "content": BLOCK_TEXT,
            },
        ]

        _, converted = convert_messages_to_anthropic(messages)
        all_content = [
            b
            for m in converted
            for b in (m["content"] if isinstance(m["content"], list) else [])
        ]
        assert any(b.get("type") == "tool_use" for b in all_content)
        assert any(b.get("type") == "tool_result" for b in all_content)


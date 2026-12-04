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


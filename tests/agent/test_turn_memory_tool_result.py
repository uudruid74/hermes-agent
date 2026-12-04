"""Step 4 (injection-as-tool-result): thread memory_tool_result payloads through
build_turn_context without double injection (t_6fc6c9e0).

Acceptance: gate on + payload present ⇒ agent._turn_memory_tool_results is set
AND plugin_user_context does NOT contain the block text; gate off ⇒ attribute
empty and the context string is appended exactly as today.
"""

from unittest.mock import patch

import pytest

from tests.agent.test_turn_context import _FakeAgent, _build  # noqa: E402

BLOCK_TEXT = '[fabric] {"source":"memoryos","timestamp":"2026-12-04T00:00:00Z","blocks":{"fabric":{"count":1,"entries":[{"tag":"abcdef","summary":"decided tool-role injection"}]}}}'


def _hook_result(with_payload: bool) -> list[dict]:
    r: dict = {"context": BLOCK_TEXT}
    if with_payload:
        r["memory_tool_result"] = {
            "tool_name": "memory_recall",
            "query": "hello",
            "content": BLOCK_TEXT,
        }
    return [r]


def _run(with_payload: bool, gate: bool):
    agent = _FakeAgent()
    with (
        patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"memory": {"inject_as_tool_result": gate}},
        ),
        patch(
            "hermes_cli.lifecycle.invoke_hook",
            return_value=_hook_result(with_payload),
        ),
    ):
        ctx = _build(agent)
    return agent, ctx


def test_gate_on_payload_present_stashes_and_skips_context():
    agent, ctx = _run(with_payload=True, gate=True)
    assert len(agent._turn_memory_tool_results) == 1
    payload = agent._turn_memory_tool_results[0]
    assert payload["tool_name"] == "memory_recall"
    assert payload["query"] == "hello"
    assert payload["content"] == BLOCK_TEXT
    # No double injection: plugin_user_context must NOT contain the block.
    assert BLOCK_TEXT not in (ctx.plugin_user_context or "")


def test_gate_off_payload_present_legacy_append():
    agent, ctx = _run(with_payload=True, gate=False)
    assert agent._turn_memory_tool_results == []
    assert BLOCK_TEXT in (ctx.plugin_user_context or "")


def test_gate_on_no_payload_legacy_append():
    agent, ctx = _run(with_payload=False, gate=True)
    assert agent._turn_memory_tool_results == []
    assert BLOCK_TEXT in (ctx.plugin_user_context or "")


def test_attribute_cleared_at_turn_start():
    # A stale payload from a previous turn must not leak: the prologue
    # resets the attribute before the hook runs.
    agent = _FakeAgent()
    agent._turn_memory_tool_results = [{"dummy": "stale"}]
    with (
        patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"memory": {"inject_as_tool_result": True}},
        ),
        patch(
            "hermes_cli.lifecycle.invoke_hook",
            return_value=_hook_result(with_payload=False),
        ),
    ):
        _build(agent)
    assert agent._turn_memory_tool_results == []

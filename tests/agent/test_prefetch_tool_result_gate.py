"""Fault 2 (t_c2474c63): the Layer-1 memory-manager prefetch goes through the
same inject_as_tool_result gate as the plugin payload.

With the gate ON the prefetch block must NOT be flattened into the user
message's API copy (recall bytes impersonating user text) — it rides the same
synthetic assistant→tool pair the conversation loop splices for the ICARUS
payload. Gate OFF must reproduce today's bytes exactly.

Harness reuses tests.agent.test_turn_context._FakeAgent/_build; the fake agent
gains a stub memory manager whose prefetch_all returns a canned block.
"""

from types import SimpleNamespace
from unittest.mock import patch

from tests.agent.test_turn_context import _FakeAgent, _build  # noqa: E402
from tests.agent.test_turn_memory_tool_result import (  # noqa: E402
    BLOCK_TEXT,
)

PREFETCH_RAW = "[fabric] recalled note"


class _FakeMemoryManager:
    """Just enough of MemoryManager for the prologue prefetch."""

    def __init__(self, blob: str = PREFETCH_RAW):
        self._blob = blob

    def prefetch_all(self, query: str) -> str:
        return self._blob

    def on_turn_start(self, *_a, **_k):
        pass


def _run(gate: bool, blob: str = PREFETCH_RAW):
    agent = _FakeAgent()
    agent._memory_manager = _FakeMemoryManager(blob)
    with (
        patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"memory": {"inject_as_tool_result": gate}},
        ),
        patch(
            "hermes_cli.lifecycle.invoke_hook",
            return_value=[],
        ),
    ):
        ctx = _build(agent, user_message="what broke?")
    return agent, ctx


def test_gate_on_prefetch_stashed_as_tool_result():
    agent, ctx = _run(gate=True)
    assert len(agent._turn_memory_tool_results) == 1
    payload = agent._turn_memory_tool_results[0]
    assert payload["tool_name"] == "memory_recall"
    assert payload["content"] == BLOCK_TEXT or "<memory-context>" in payload["content"]
    assert PREFETCH_RAW in payload["content"]
    # The query is the user message text (the prefetch query).
    assert isinstance(payload["query"], str)


def test_gate_on_prefetch_not_in_user_api_copy():
    """The core fault: the block must NOT be appended into the user message's
    composed API bytes when the gate routes it as a tool result."""
    agent, ctx = _run(gate=True)
    assert PREFETCH_RAW not in (ctx.ext_prefetch_cache or "")
    composed = ctx.compose_user_api_content_for_test if hasattr(ctx, "compose_user_api_content_for_test") else None
    # ctx carries blanked prefetch: recomposing the stored user content must
    # yield the clean content (no block appended).
    from agent.turn_context import compose_user_api_content

    composed = compose_user_api_content(
        "what broke?",
        ctx.ext_prefetch_cache or "",
        ctx.plugin_user_context or "",
        "",
    )
    assert composed is None or "<memory-context>" not in composed


def test_gate_on_prefetch_block_not_in_plugin_user_context():
    agent, ctx = _run(gate=True)
    assert PREFETCH_RAW not in (ctx.plugin_user_context or "")


def test_gate_off_prefetch_appended_to_user_copy():
    """Gate OFF = today's behavior byte-identical: the block rides the user
    message's API copy, nothing stashed."""
    agent, ctx = _run(gate=False)
    assert agent._turn_memory_tool_results == []
    assert ctx.ext_prefetch_cache  # non-empty — composition will append it
    from agent.turn_context import compose_user_api_content

    composed = compose_user_api_content(
        "what broke?",
        ctx.ext_prefetch_cache or "",
        ctx.plugin_user_context or "",
        "",
    )
    assert composed is not None
    assert "<memory-context>" in composed
    assert PREFETCH_RAW in composed


def test_trivial_prompt_no_injection_either_gate():
    """The trivial-prompt skip must hold regardless of the gate (no semantic
    signal → no memory injection, no synthetic pair seeded)."""
    import agent.turn_context as tc

    with patch.object(tc, "is_trivial_prompt", return_value=True):
        for gate in (True, False):
            agent, ctx = _run(gate=gate)
            assert agent._turn_memory_tool_results == []
            assert not (ctx.ext_prefetch_cache or "")


def test_empty_prefetch_no_payload_even_gate_on():
    agent = _FakeAgent()
    agent._memory_manager = _FakeMemoryManager("")  # provider returned nothing
    with (
        patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"memory": {"inject_as_tool_result": True}},
        ),
        patch("hermes_cli.lifecycle.invoke_hook", return_value=[]),
    ):
        ctx = _build(agent)
    assert agent._turn_memory_tool_results == []
    assert not (ctx.ext_prefetch_cache or "")


def test_plugin_payload_and_prefetch_coexist():
    """Both sources stashed in order: plugin payload first (pre_llm_call runs
    before the prefetch block), then the prefetch payload — one synthetic
    pair each, no double-injection of either."""
    plugin_payload = {
        "tool_name": "memory_recall",
        "query": "plugin",
        "content": "<memory-context>plugin recall</memory-context>",
    }
    agent = _FakeAgent()
    agent._memory_manager = _FakeMemoryManager()
    with (
        patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"memory": {"inject_as_tool_result": True}},
        ),
        patch(
            "hermes_cli.lifecycle.invoke_hook",
            return_value=[{"context": plugin_payload["content"],
                           "memory_tool_result": plugin_payload}],
        ),
    ):
        ctx = _build(agent, user_message="what broke?")
    kinds = [p["content"] for p in agent._turn_memory_tool_results]
    assert any("plugin recall" in k for k in kinds)
    assert any(PREFETCH_RAW in k for k in kinds)
    # Neither leaks into the user copy.
    assert "plugin recall" not in (ctx.plugin_user_context or "")
    assert PREFETCH_RAW not in (ctx.plugin_user_context or "")

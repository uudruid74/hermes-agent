"""Step 7 (injection-as-tool-result): memory_recall tool registration + behavior."""

import json
from unittest.mock import patch

import pytest

from tools.memory_recall_tool import MEMORY_RECALL_SCHEMA, memory_recall_tool
from tools.registry import registry

BLOCK = (
    '{"source":"memoryos","timestamp":"2026-12-04T00:00:00Z",'
    '"blocks":{"fabric":{"count":1,"entries":[{"tag":"abcdef",'
    '"summary":"decided tool-role injection"}]}}}'
)


class TestMemoryRecallToolRegistry:
    def test_registered_under_memory_toolset(self):
        assert "memory_recall" in registry.get_tool_names_for_toolset("memory")

    def test_schema_shape(self):
        assert MEMORY_RECALL_SCHEMA["name"] == "memory_recall"
        params = MEMORY_RECALL_SCHEMA["parameters"]
        assert params["type"] == "object"
        assert "query" in params["properties"]
        assert params["required"] == ["query"]
        # Strict-backend constraint (mirrors the memory tool schema guard).
        for key in ("allOf", "anyOf", "oneOf", "enum", "not"):
            assert key not in params


class TestMemoryRecallToolBehavior:
    def test_direct_call_returns_block_shaped_text(self):
        with patch("tools.memory_recall_tool._recall_block", return_value=(BLOCK, None)):
            out = memory_recall_tool(query="memory redesign")
        payload = json.loads(out)
        assert payload["success"] is True
        assert payload["matches"] == 1
        assert payload["block"]["source"] == "memoryos"
        assert "fabric" in payload["block"]["blocks"]

    def test_no_matches_returns_zero(self):
        with patch("tools.memory_recall_tool._recall_block", return_value=("", None)):
            out = memory_recall_tool(query="nothing here")
        payload = json.loads(out)
        assert payload["success"] is True
        assert payload["matches"] == 0

    def test_missing_query_errors(self):
        out = memory_recall_tool(query=None)
        assert json.loads(out)["success"] is False
        out2 = memory_recall_tool(query="   ")
        assert json.loads(out2)["success"] is False

    def test_plugin_unavailable_errors_cleanly(self):
        with patch(
            "tools.memory_recall_tool._recall_block",
            return_value=(None, "memory_recall unavailable: ICARUS plugin not loadable"),
        ):
            out = memory_recall_tool(query="memory redesign")
        payload = json.loads(out)
        assert payload["success"] is False
        assert "ICARUS" in payload.get("error", "")

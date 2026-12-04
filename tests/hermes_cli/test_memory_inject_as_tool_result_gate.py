"""Step 2 (injection-as-tool-result): config gate memory.inject_as_tool_result.

The gate defaults to True and is read through the same accessor the
conversation loop uses: `cfg.get("memory", {}).get("inject_as_tool_result", True)`.
Gate off (False) reproduces today's user-message-append behavior.
"""

from hermes_cli.config import DEFAULT_CONFIG


def _gate_from_cfg(cfg):
    """Exact accessor expression the conversation loop will use."""
    return cfg.get("memory", {}).get("inject_as_tool_result", True)


class TestInjectAsToolResultGate:
    def test_default_config_has_gate_true(self):
        assert DEFAULT_CONFIG["memory"]["inject_as_tool_result"] is True

    def test_accessor_reads_true_from_defaults(self):
        assert _gate_from_cfg(DEFAULT_CONFIG) is True

    def test_accessor_defaults_true_when_key_absent(self):
        # Absent key = gate off = legacy user-message-append path.
        assert _gate_from_cfg({}) is True
        assert _gate_from_cfg({"memory": {}}) is True

    def test_accessor_honors_explicit_false(self):
        assert _gate_from_cfg({"memory": {"inject_as_tool_result": False}}) is False

    def test_accessor_honors_explicit_true(self):
        assert _gate_from_cfg({"memory": {"inject_as_tool_result": True}}) is True

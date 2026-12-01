"""Import-safety tests for the Discord gateway adapter."""

import builtins
import importlib
import sys


class TestDiscordImportSafety:
    def test_module_imports_even_when_discord_dependency_is_missing(self, monkeypatch):
        original_import = builtins.__import__
        module_name = "plugins.platforms.discord.adapter"
        # Ensure the module is loaded before we tamper with the import hook.
        module = sys.modules.get(module_name)
        if module is None:
            module = importlib.import_module(module_name)

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "discord" or name.startswith("discord."):
                raise ImportError("discord unavailable for test")
            return original_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        try:
            # Re-run the module body with discord.py simulated-missing on the
            # SAME module object (reload), so external references stay valid —
            # unmounting the module from sys.modules instead would leave later
            # imports with a poisoned module (discord=None).
            importlib.reload(module)
            assert module.DISCORD_AVAILABLE is False
            assert module.discord is None
        finally:
            builtins.__import__ = original_import
            # Reload once more with the real import hook: the discord.py stub
            # in sys.modules binds again, leaving a clean module for later
            # tests (discord.File monkeypatches must see a real binding).
            importlib.reload(module)


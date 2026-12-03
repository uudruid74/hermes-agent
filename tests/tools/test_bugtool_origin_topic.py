"""Origin refresh must anchor to the current dispatcher's topic
(t_c5ff6025): bugtool's `_refresh_origin` (re-dispatch path) stores real
platform coordinates when the dispatcher session resolves to a shared
chat/topic, else falls back to the session pointer."""

import importlib.util
import threading
import time
from pathlib import Path

import pytest


BUGTOOL_PATH = Path(__file__).parents[2] / "scripts" / "bugtool.py"


def load_module(monkeypatch, tmp_path):
    monkeypatch.setenv("BUGTOOL_PROJECTS_ROOT", str(tmp_path / "projects"))
    monkeypatch.setenv("BUGTOOL_STATE_ROOT", str(tmp_path / "state"))
    spec = importlib.util.spec_from_file_location(
        f"bugtool_origin_{threading.get_ident()}_{time.monotonic_ns()}",
        BUGTOOL_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _bug_text(session_id: str, task_id: str) -> str:
    return (
        "---\n"
        'title: "slug"\n'
        'type: "bug"\n'
        'status: "pending"\n'
        'assignee: "neo"\n'
        f'session: "{session_id}"\n'
        "---\n\n"
        "# slug\n\n"
        "## Kanban tasks\n\n"
        f"- {task_id}\n"
    )


@pytest.fixture
def _kb(tmp_path, monkeypatch):
    import hermes_cli.kanban_db as kb

    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / "kb"))
    kb.init_db()
    return kb


def test_refresh_origin_stamps_creating_topic(monkeypatch, tmp_path, _kb):
    """A live task's origin refresh inside a group topic anchors to that topic
    (telegram:chat:thread), never the bare session pointer."""
    import hermes_cli.kanban_db as kb

    conn = kb.connect()
    task_id = kb.create_task(conn, title="probe", assignee="neo")
    conn.close()

    monkeypatch.setenv("USERNAME", "neo")
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "neo")
    monkeypatch.setattr(
        "hermes_cli.kanban._resolve_session_chat",
        lambda profile, session_id: ("telegram", "-1004406953125", "group", "6"),
    )

    bugtool = load_module(monkeypatch, tmp_path)
    monkeypatch.setattr(bugtool, "status_for_task", lambda task_id: "running")

    path = tmp_path / "bugs" / "pending" / "2026-12-03-slug.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _bug_text("20260923_010101_abcdef", task_id)

    bugtool._refresh_origin(text, path)

    origin = kb.get_origin_routing(kb.connect(), task_id)
    assert origin is not None
    assert origin["platform"] == "telegram"
    assert origin["chat_id"] == "-1004406953125"
    assert origin["thread_id"] == "6"
    assert origin["profile"] == "neo"
    assert f"{origin['platform']}:{origin['chat_id']}:{origin['thread_id']}" == (
        "telegram:-1004406953125:6"
    )


def test_refresh_origin_falls_back_to_session_pointer(monkeypatch, tmp_path, _kb):
    """A private-DM dispatcher session has no shared topic, so the origin
    stays the session pointer (platform='session')."""
    import hermes_cli.kanban_db as kb

    conn = kb.connect()
    task_id = kb.create_task(conn, title="probe", assignee="neo")
    conn.close()

    monkeypatch.setenv("USERNAME", "neo")
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "neo")
    monkeypatch.setattr(
        "hermes_cli.kanban._resolve_session_chat",
        lambda profile, session_id: ("telegram", "8900123006", "private", ""),
    )

    bugtool = load_module(monkeypatch, tmp_path)
    monkeypatch.setattr(bugtool, "status_for_task", lambda task_id: "running")

    path = tmp_path / "bugs" / "pending" / "2026-12-03-slug.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _bug_text("20260923_010101_abcdef", task_id)

    bugtool._refresh_origin(text, path)

    origin = kb.get_origin_routing(kb.connect(), task_id)
    assert origin is not None
    assert origin["platform"] == "session"
    assert origin["chat_id"] == "20260923_010101_abcdef"
    assert origin["thread_id"] == ""
    assert origin["profile"] == "neo"

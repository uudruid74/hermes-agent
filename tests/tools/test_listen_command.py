"""Phase 2 step 5: the ``listen`` command on the session tool.

Covers validation (must mention another agent; self-mention is an error
listing known profiles), AIC storage on the project/board record, the
prompt post that fires mention wakes, and the listen bump/timeout sweep.
"""

from __future__ import annotations

import json
import sqlite3

from unittest.mock import patch

import pytest

from gateway.mention_aliases import AliasRegistry

REGISTRY = AliasRegistry(
    handle_to_profile={"clearview_hermes_bot": "gopher", "neodaxbot": "neo"},
    profiles=frozenset({"gopher", "neo", "zephyr", "wintermute"}),
)

from tools.set_session_tool import set_session_tool  # noqa: E402


class _FakeAgent:
    agent_name = "neo"


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _board_db(isolated_home):
    path = isolated_home / "kanban" / "kanban.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(path))


class TestListenValidation:
    @pytest.fixture(autouse=True)
    def _registry(self):
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            yield

    def test_self_mention_rejected(self, isolated_home, monkeypatch):
        posted = []
        monkeypatch.setattr(
            "tools.set_session_tool._post_listen_prompt",
            lambda agent, msg: posted.append(msg),
        )
        out = json.loads(set_session_tool(_FakeAgent(), listen="@neo decide this"))
        # Self-mention is an error: the prompt itself is never posted (only
        # the standard params echo may appear), and nothing is stored.
        assert "rejected" in json.dumps(out)
        assert all("set_session:" in p for p in posted)
        db = _board_db(isolated_home)
        table = db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='board_state'"
        ).fetchone()
        row = None
        if table:
            row = db.execute("SELECT value FROM board_state WHERE key='aic:default'").fetchone()
        db.close()
        assert row is None

    def test_no_mention_rejected(self, isolated_home, monkeypatch):
        monkeypatch.setattr(
            "tools.set_session_tool._post_to_session_chat",
            lambda agent, msg: None,
        )
        out = json.loads(set_session_tool(_FakeAgent(), listen="no agents here"))
        assert "must @-mention" in json.dumps(out)


class TestListenSuccess:
    @pytest.fixture(autouse=True)
    def _registry(self):
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            yield

    def test_stores_aic_and_posts_prompt(self, isolated_home, monkeypatch):
        posted = []
        monkeypatch.setattr(
            "tools.set_session_tool._post_listen_prompt",
            lambda agent, msg: posted.append(msg),
        )
        out = json.loads(
            set_session_tool(_FakeAgent(), listen="@gopher and @zephyr: review the plan")
        )
        text = json.dumps(out)
        assert '"listen"' in text
        assert "AIC=neo" in text
        assert "gopher, zephyr" in text
        # One post: the listen prompt itself (fires the mention wakes). The
        # params echo is a SEPARATE call to _post_to_session_chat, which is
        # intentionally not patched here — the prompt must go out as a plain
        # message, not wrapped in the echo (Evan 2026-12-02).
        assert posted[0] == "@gopher and @zephyr: review the plan"
        assert len(posted) == 1

        db = _board_db(isolated_home)
        row = db.execute("SELECT value FROM board_state WHERE key='aic:default'").fetchone()
        db.close()
        assert row is not None
        assert row[0] == "neo"

    def test_board_slug_from_env(self, isolated_home, monkeypatch):
        monkeypatch.setenv("HERMES_KANBAN_BOARD", "hermes-agent")
        monkeypatch.setattr(
            "tools.set_session_tool._post_to_session_chat",
            lambda agent, msg: None,
        )
        set_session_tool(_FakeAgent(), listen="@gopher hi")
        db = _board_db(isolated_home)
        row = db.execute(
            "SELECT value FROM board_state WHERE key='aic:hermes-agent'"
        ).fetchone()
        db.close()
        assert row is not None
        assert row[0] == "neo"


class TestListenTrackingRow:
    """Finding 1 (Zephyr review): ``set_session(listen=...)`` must create the
    ``listen_state`` row via ``start_for_current_session()``; a DM/CLI session
    reports "NO tracking" explicitly and creates nothing."""

    @pytest.fixture(autouse=True)
    def _registry(self):
        with patch("gateway.mention_aliases.load_registry", return_value=REGISTRY):
            yield

    def test_creates_listen_state_row_when_topic_env(self, isolated_home, monkeypatch):
        monkeypatch.setenv(
            "HERMES_KANBAN_DB", str(isolated_home / "kanban" / "kanban.db")
        )
        monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
        monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "-1001234567890")
        monkeypatch.setenv("HERMES_SESSION_THREAD_ID", "6")
        monkeypatch.setattr(
            "tools.set_session_tool._post_listen_prompt", lambda agent, msg: None
        )
        out = json.loads(set_session_tool(_FakeAgent(), listen="@gopher review this"))
        text = json.dumps(out)
        assert "tracking started" in text
        assert "AIC=neo" in text
        db = _board_db(isolated_home)
        row = db.execute(
            "SELECT topic_key, aic, expected, status FROM listen_state "
            "WHERE status='active'"
        ).fetchone()
        db.close()
        assert row is not None
        assert row[0] == "telegram:-1001234567890:6"
        assert row[1] == "neo"
        assert json.loads(row[2]) == ["gopher"]

    def test_no_tracking_reported_on_dm_cli(self, isolated_home, monkeypatch):
        monkeypatch.setenv(
            "HERMES_KANBAN_DB", str(isolated_home / "kanban" / "kanban.db")
        )
        monkeypatch.setattr(
            "tools.set_session_tool._post_listen_prompt", lambda agent, msg: None
        )
        out = json.loads(set_session_tool(_FakeAgent(), listen="@gopher hi"))
        assert "NO tracking" in json.dumps(out)
        db = _board_db(isolated_home)
        table = db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='listen_state'"
        ).fetchone()
        count = (
            db.execute("SELECT COUNT(*) FROM listen_state").fetchone()[0]
            if table
            else 0
        )
        db.close()
        assert count == 0


class TestListenBump:
    """Evan 2026-12-02: an agent that has not replied by the bump point gets
    one nudge to send a summary to the AIC via @-mention."""

    def test_bump_fires_for_silent_agent_only(self, tmp_path, monkeypatch):
        from gateway import listen as listen_mod

        db_path = tmp_path / "kanban.db"
        monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
        store = listen_mod.ListenStore(db_path=str(db_path))
        now = 1_000_000
        lid = store.start(
            board_slug="default",
            topic_key="telegram:-1:6",
            aic="wintermute",
            expected=["gopher", "neo"],
            deadline=now + 1000,
            deadline_seconds=1000,
        )
        store.mark_reply("telegram:-1:6", "gopher")  # neo stays silent
        sent = []
        monkeypatch.setattr(
            "gateway.listen.subprocess.run",
            lambda cmd, **kw: sent.append(cmd) or _Run(0, '{"ok": true}', ""),
        )
        bumped = listen_mod.maybe_bump_unanswered(now=now + 600)  # past bump point
        assert bumped == ["neo"]
        # the nudge targets the silent agent in the topic
        assert any("neo:telegram:-1:6" in cmd for cmd in sent)
        # idempotent: a second sweep does not re-bump
        assert listen_mod.maybe_bump_unanswered(now=now + 700) == []
        store.finalize(lid, expired=True)

    def test_no_bump_before_the_bump_point(self, tmp_path, monkeypatch):
        from gateway import listen as listen_mod

        db_path = tmp_path / "kanban.db"
        monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
        store = listen_mod.ListenStore(db_path=str(db_path))
        now = 1_000_000
        store.start(
            board_slug="default",
            topic_key="telegram:-1:6",
            aic="wintermute",
            expected=["gopher"],
            deadline=now + 1000,
            deadline_seconds=1000,
        )
        monkeypatch.setattr(
            "gateway.listen.subprocess.run",
            lambda cmd, **kw: (_ for _ in ()).throw(AssertionError("must not run")),
        )
        assert listen_mod.maybe_bump_unanswered(now=now + 100) == []


class _Run:
    def __init__(self, returncode, stdout, stderr):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr

"""Phase 2 step 5: the ``listen`` command on the session tool.

Covers validation (must mention another agent; self-mention is an error
listing known profiles), AIC storage on the project/board record, the
prompt post that fires mention wakes, and the listen bump/timeout sweep.
"""

from __future__ import annotations

import json
import sqlite3
import time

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
    one nudge. The bump point is REAL ELAPSED time since the listen began
    (``created_at`` + max(fraction of the window, a hard floor)) — NOT derived
    from the stored deadline, which produced an instant bump when the deadline
    was 0/stale ("That listen nudge should also be after a few minutes, not 2
    seconds"). The nudge copy must NOT tell the agent to reply by @-mention
    (that produced the mention-reply loop)."""

    def test_bump_fires_for_silent_agent_only(self, tmp_path, monkeypatch):
        from gateway import listen as listen_mod

        db_path = tmp_path / "kanban.db"
        monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
        store = listen_mod.ListenStore(db_path=str(db_path))
        # created_at is real wall-clock time (start() stamps time.time()), so
        # the sweep clock must be built from the same epoch.
        now = int(time.time())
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
        # Past the bump point: max(1000*0.25, 180s) = 250s after creation.
        bumped = listen_mod.maybe_bump_unanswered(now=now + 600)
        assert bumped == ["neo"]
        # the nudge targets the silent agent in the topic
        assert any("neo:telegram:-1:6" in cmd for cmd in sent)
        # idempotent: a second sweep does not re-bump
        assert listen_mod.maybe_bump_unanswered(now=now + 700) == []
        store.finalize(lid, expired=True)

    def test_bump_never_fires_within_the_floor_window(self, tmp_path, monkeypatch):
        """The hard floor: no bump sooner than LISTEN_BUMP_MIN_SECONDS, even
        when the fraction math would allow it earlier."""
        from gateway import listen as listen_mod

        db_path = tmp_path / "kanban.db"
        monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
        store = listen_mod.ListenStore(db_path=str(db_path))
        now = int(time.time())
        # Small window so the FRACTION (25% of 400s = 100s) is below the
        # 180s hard floor — the floor is what governs the bump point.
        store.start(
            board_slug="default",
            topic_key="telegram:-1:6",
            aic="wintermute",
            expected=["neo"],
            deadline=now + 400,
            deadline_seconds=400,
        )
        monkeypatch.setattr(
            "gateway.listen.subprocess.run",
            lambda cmd, **kw: (_ for _ in ()).throw(AssertionError("must not run")),
        )
        # 2 seconds after creation — the exact case that used to nudge instantly
        assert listen_mod.maybe_bump_unanswered(now=now + 2) == []
        # still inside the 180s floor
        assert listen_mod.maybe_bump_unanswered(now=now + 179) == []
        # exactly at the floor it fires
        sent = []
        monkeypatch.setattr(
            "gateway.listen.subprocess.run",
            lambda cmd, **kw: sent.append(cmd) or _Run(0, '{"ok": true}', ""),
        )
        assert listen_mod.maybe_bump_unanswered(now=now + 180) == ["neo"]

    def test_no_bump_before_the_bump_point(self, tmp_path, monkeypatch):
        from gateway import listen as listen_mod

        db_path = tmp_path / "kanban.db"
        monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
        store = listen_mod.ListenStore(db_path=str(db_path))
        now = int(time.time())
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


class TestStaleListenPurge:
    """Evan 2026-12-02: "stale listeners should never survive a restart"."""

    def _store(self, tmp_path, monkeypatch):
        from gateway import listen as listen_mod

        db_path = tmp_path / "kanban.db"
        monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
        return listen_mod, listen_mod.ListenStore(db_path=str(db_path))

    def test_expired_listen_is_purged(self, tmp_path, monkeypatch):
        listen_mod, store = self._store(tmp_path, monkeypatch)
        now = int(time.time())
        store.start(
            board_slug="default", topic_key="telegram:-1:6", aic="wintermute",
            expected=["gopher"], deadline=now - 1, deadline_seconds=1000,
        )
        assert listen_mod.purge_stale_listens() == 1

    def test_live_listen_survives(self, tmp_path, monkeypatch):
        listen_mod, store = self._store(tmp_path, monkeypatch)
        now = int(time.time())
        store.start(
            board_slug="default", topic_key="telegram:-1:6", aic="wintermute",
            expected=["gopher"], deadline=now + 5000, deadline_seconds=1000,
        )
        assert listen_mod.purge_stale_listens() == 0

    def test_orphaned_aic_is_purged_even_before_deadline(self, tmp_path, monkeypatch):
        """A listen whose owner profile is not hosted here can never emit its
        completion — a zombie even inside the deadline window."""
        listen_mod, store = self._store(tmp_path, monkeypatch)
        now = int(time.time())
        store.start(
            board_slug="default", topic_key="telegram:-1:6", aic="gone-agent",
            expected=["gopher"], deadline=now + 5000, deadline_seconds=1000,
        )
        assert listen_mod.purge_stale_listens(active_profiles=["wintermute"]) == 1
        # and the same row survives when its AIC IS hosted
        store.start(
            board_slug="default", topic_key="telegram:-1:7", aic="wintermute",
            expected=["gopher"], deadline=now + 5000, deadline_seconds=1000,
        )
        assert listen_mod.purge_stale_listens(active_profiles=["wintermute"]) == 0

    def test_purge_is_idempotent(self, tmp_path, monkeypatch):
        listen_mod, store = self._store(tmp_path, monkeypatch)
        now = int(time.time())
        store.start(
            board_slug="default", topic_key="telegram:-1:6", aic="wintermute",
            expected=["gopher"], deadline=now - 1, deadline_seconds=1000,
        )
        assert listen_mod.purge_stale_listens() == 1
        assert listen_mod.purge_stale_listens() == 0


class _Run:
    def __init__(self, returncode, stdout, stderr):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr

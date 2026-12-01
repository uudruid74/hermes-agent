#!/usr/bin/env python3
"""Listen state: per-topic Agent-In-Charge listening session.

Phase 2, t_4aacbaac step 6. Tracks listen sessions started by the ``listen``
command (AIC + mentioned agents). Completion rules (Evan H1/H6 rulings):
- a listen completes when EVERY mentioned agent has posted a reply in the
  topic, OR the deadline / quiet-topic timeout expires;
- completion wakes the AIC with a summary (participants + who replied) and
  the "Listen complete." review prompt;
- replies are detected on ``on_processing_complete``: the profile whose
  gateway finished processing a message in the topic counts as replied.

Storage lives in the shared kanban DB (same file as board_state) — table
``listen_state``.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import subprocess
import time
import uuid
from typing import Optional

logger = logging.getLogger(__name__)

LISTEN_TABLE = "listen_state"

_SHARED_CHAT_TYPES = {"group", "supergroup", "channel"}

_LISTEN_COMPLETE_PROMPT = (
    "Listen complete. Review your goals and evaluate responses to minimize "
    "work. If no consensus has been reached, use a new listen prompt."
)


def _platform_value(platform) -> str:
    val = getattr(platform, "value", platform)
    return str(val or "").strip()


def topic_key_for_source(source) -> Optional[str]:
    """Stable topic key for a chat source; None outside shared chats."""
    chat_type = str(getattr(source, "chat_type", "") or "").strip().lower()
    chat_id = str(getattr(source, "chat_id", "") or "").strip()
    thread_id = str(getattr(source, "thread_id", "") or "").strip()
    platform = _platform_value(getattr(source, "platform", None))
    if not chat_id:
        return None
    if chat_type not in _SHARED_CHAT_TYPES and not thread_id:
        return None
    return f"{platform}:{chat_id}:{thread_id}"


def _wake_target(profile: str, source) -> Optional[str]:
    platform = _platform_value(getattr(source, "platform", None))
    chat_id = str(getattr(source, "chat_id", "") or "").strip()
    thread_id = str(getattr(source, "thread_id", "") or "").strip()
    if not platform or not chat_id:
        return None
    target = f"{profile}:{platform}:{chat_id}"
    if thread_id:
        target = f"{target}:{thread_id}"
    return target


class ListenStore:
    """SQLite-backed listen state (kanban consolidated DB)."""

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            from hermes_cli.kanban_db import kanban_db_path

            db_path = str(kanban_db_path())
        self.db_path = db_path
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {LISTEN_TABLE} (
                        listen_id    TEXT PRIMARY KEY,
                        board_slug   TEXT NOT NULL,
                        topic_key    TEXT NOT NULL,
                        aic          TEXT NOT NULL,
                        expected     TEXT NOT NULL,  -- JSON list of profiles
                        replies      TEXT NOT NULL,  -- JSON dict profile -> 0/1
                        deadline     INTEGER NOT NULL,
                        status       TEXT NOT NULL DEFAULT 'active',
                        created_at   INTEGER NOT NULL,
                        finished_at  INTEGER
                    )
                    """
                )
        finally:
            conn.close()

    def start(
        self,
        *,
        board_slug: str,
        topic_key: str,
        aic: str,
        expected: list[str],
        deadline: int,
    ) -> str:
        listen_id = uuid.uuid4().hex[:12]
        replies = {p: 0 for p in expected}
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    f"INSERT INTO {LISTEN_TABLE} "
                    "(listen_id, board_slug, topic_key, aic, expected, replies, "
                    " deadline, status, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        listen_id,
                        board_slug,
                        topic_key,
                        aic,
                        json.dumps(expected),
                        json.dumps(replies),
                        deadline,
                        "active",
                        int(time.time()),
                    ),
                )
        finally:
            conn.close()
        return listen_id

    def active_for_topic(self, topic_key: str) -> list[sqlite3.Row]:
        conn = self._connect()
        try:
            return conn.execute(
                f"SELECT * FROM {LISTEN_TABLE} WHERE topic_key=? AND status='active'",
                (topic_key,),
            ).fetchall()
        finally:
            conn.close()

    def mark_reply(self, topic_key: str, profile: str) -> Optional[str]:
        """Mark ``profile`` as replied in an active listen; returns the
        completed listen_id when all expected agents have replied."""
        conn = self._connect()
        completed: Optional[str] = None
        try:
            rows = self.active_for_topic(topic_key)
            for row in rows:
                expected = json.loads(row["expected"])
                if profile not in expected:
                    continue
                replies = json.loads(row["replies"])
                if replies.get(profile):
                    continue
                replies[profile] = 1
                with conn:
                    conn.execute(
                        f"UPDATE {LISTEN_TABLE} SET replies=? WHERE listen_id=?",
                        (json.dumps(replies), row["listen_id"]),
                    )
                if all(replies.get(p) for p in expected):
                    completed = self.finalize(row["listen_id"], expired=False)
            return completed
        finally:
            conn.close()

    def finalize(self, listen_id: str, *, expired: bool) -> str:
        """Mark done; wake the AIC. Returns the listen_id."""
        conn = self._connect()
        try:
            row = conn.execute(
                f"SELECT * FROM {LISTEN_TABLE} WHERE listen_id=?", (listen_id,)
            ).fetchone()
            if row is None or row["status"] != "active":
                return listen_id
            with conn:
                conn.execute(
                    f"UPDATE {LISTEN_TABLE} SET status='done', finished_at=? "
                    "WHERE listen_id=?",
                    (int(time.time()), listen_id),
                )
        finally:
            conn.close()
        _wake_aic_for_completion(row, expired=expired)
        return listen_id

    def finalize_expired(self, now: Optional[int] = None) -> list[str]:
        """Finalize every active listen past its deadline."""
        now = int(time.time()) if now is None else int(now)
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT * FROM {LISTEN_TABLE} WHERE status='active' AND deadline<=?",
                (now,),
            ).fetchall()
        finally:
            conn.close()
        finalized = []
        for row in rows:
            finalized.append(self.finalize(row["listen_id"], expired=True))
        return finalized


def _wake_aic_for_completion(row, *, expired: bool) -> None:
    """Wake the AIC with the listen-complete summary in the topic."""
    replies = json.loads(row["replies"])
    expected = json.loads(row["expected"])
    replied = [p for p in expected if replies.get(p)]
    missing = [p for p in expected if not replies.get(p)]
    if expired:
        state = (
            f"Your listen deadline expired. {len(replied)}/{len(expected)} "
            f"mentioned agents replied."
        )
    else:
        state = "All mentioned agents replied."
    message = (
        f"{_LISTEN_COMPLETE_PROMPT}\n"
        f"\n{state}\n"
        f"Participants: {', '.join(expected)}\n"
        f"Replied: {', '.join(replied) if replied else '(none)'}\n"
    )
    if missing:
        message += f"Did not reply: {', '.join(missing)}\n"

    # Build a minimal source-like object for the wake target.
    topic = row["topic_key"]
    parts = topic.split(":")
    if len(parts) >= 3:
        platform, chat_id, thread_id = parts[0], parts[1], ":".join(parts[2:])
    elif len(parts) == 2:
        platform, chat_id, thread_id = parts[0], parts[1], ""
    else:
        logger.warning("listen completion wake skipped: bad topic_key %s", topic)
        return
    source = type(
        "Source",
        (),
        {
            "platform": platform,
            "chat_id": chat_id,
            "thread_id": thread_id or None,
        },
    )()
    target = _wake_target(row["aic"], source)
    if not target:
        logger.warning("listen completion wake skipped: no target for %s", row["aic"])
        return
    try:
        run = subprocess.run(
            ["hermes", "send", "-t", target, "--json", message],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("listen completion wake to %s failed: %s", row["aic"], exc)
        return
    if run.returncode != 0:
        logger.warning(
            "listen completion wake to %s failed (exit %d): %s",
            row["aic"],
            run.returncode,
            (run.stderr or run.stdout or "")[-300:],
        )


def maybe_process_complete(event, profile: Optional[str] = None) -> Optional[str]:
    """Hook for ``on_processing_complete``: mark the acting agent as replied.

    Returns the listen_id completed by this reply, if any.
    """
    if getattr(event, "internal", False):
        return None
    source = getattr(event, "source", None)
    if source is None:
        return None
    topic_key = topic_key_for_source(source)
    if topic_key is None:
        return None
    prof = (profile or getattr(source, "profile", "") or "").strip().lower()
    if not prof:
        return None
    try:
        store = ListenStore()
        return store.mark_reply(topic_key, prof)
    except Exception:
        logger.warning("listen reply marking failed", exc_info=True)
        return None

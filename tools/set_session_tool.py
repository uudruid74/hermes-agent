#!/usr/bin/env python3
"""Session Metadata Tool — set session-level state.

Arguments (all optional):
    subject: str       — topic change; resets temperature to default if no temp arg
    note: str          — memorable observation → fabric_write
    temperature: float — set session temperature (0.0–2.0)
    ego: str|float     — one of [poor, low, normal, happy, loved] or a numeric delta in [-1.0, 1.0]
                         (deltas computed by system, reason goes to note)
"""

import json
import os
import re
from typing import Any, Optional


# Map ego words to mood deltas
_EGO_DELTA = {
    "poor": -1.0,
    "low": -0.5,
    "normal": 0.0,
    "happy": 0.5,
    "loved": 1.0,
}

# Regex to match ego word only (no reason after it — reason goes to note)
_EGO_PARSE_RE = re.compile(r"^\s*(poor|low|normal|happy|loved)\s*$", re.IGNORECASE)


def _parse_ego(raw) -> Optional[tuple[str, float]]:
    """Parse an ego tagword or numeric delta into (word_lower, delta).
    If raw is a string, it must be one of the ego words.
    If raw is a number, it is clamped to [-1.0, 1.0] and rounded to the nearest 0.5,
    then mapped to the corresponding ego word.
    Returns None if the string is not a recognized ego word.
    """
    # Handle numeric input: treat as delta
    if isinstance(raw, (int, float)):
        # Clamp to [-1.0, 1.0]
        delta = max(-1.0, min(1.0, float(raw)))
        # Round to nearest 0.5
        delta = round(delta * 2) / 2
        # Map to word
        for word, d in _EGO_DELTA.items():
            if d == delta:
                return word, delta
        # Fallback (should not happen)
        return "normal", 0.0
    # Handle string input
    if isinstance(raw, str):
        m = _EGO_PARSE_RE.match(raw.strip())
        if not m:
            return None
        word = m.group(1).lower()
        delta = _EGO_DELTA.get(word, 0.0)
        return word, delta
    return None


def _is_kimi_provider(agent) -> bool:
    provider = (getattr(agent, "provider", "") or "").lower()
    return provider in {"kimi-coding", "kimi-coding-cn"}


def _get_session_task_id(agent) -> Optional[str]:
    """Read task_id from session state.db."""
    session_id = getattr(agent, "session_id", None) or os.environ.get("HERMES_SESSION_ID")
    if not session_id:
        return None
    try:
        from hermes_state import SessionDB
        db = SessionDB()
        with db._read_ctx() as c:
            row = c.execute(
                "SELECT task_id FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if row:
            return row["task_id"] if isinstance(row, dict) else row[0]
    except Exception:
        pass
    return None


def _comment_on_task(task_id: str, agent_name: str, body: str) -> None:
    """Add a comment to a kanban task (internal note, not hermes kanban tool)."""
    if not task_id:
        return
    try:
        from hermes_cli.kanban_db import kanban_db_path
        import sqlite3, time
        kdb = sqlite3.connect(str(kanban_db_path()))
        with kdb as conn:
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, ?, ?, ?)",
                (task_id, agent_name, body, int(time.time())),
            )
            conn.commit()
    except Exception:
        pass


def set_session_tool(
    agent,
    subject: Optional[str] = None,
    note: Optional[str] = None,
    temperature: Optional[float] = None,
    ego: Optional[str] = None,
) -> str:
    """Set one or more session-level metadata values."""
    changes = []
    agent_name = getattr(agent, "agent_name", None) or "agent"
    session_id = getattr(agent, "session_id", None) or os.environ.get("HERMES_SESSION_ID")
    task_id = _get_session_task_id(agent)

    # ── temperature ──
    if temperature is not None:
        if _is_kimi_provider(agent):
            changes.append("temperature: null (kimi unsupported)")
        elif agent is None:
            changes.append("temperature: skipped (no agent)")
        elif 0.0 <= temperature <= 2.0:
            prev = getattr(agent, "_session_temperature", None)
            agent._session_temperature = temperature
            changes.append(f"temperature: {prev} → {temperature}")
        else:
            changes.append(f"temperature: {temperature} out of range (0.0–2.0), unchanged")

    # ── subject ──
    actual_subject = subject
    if subject is not None:
        changes.append(f"subject: {subject}")
        if temperature is None and agent is not None:
            agent._session_temperature = None
    elif task_id and session_id and subject is None:
        # Auto-set subject from kanban task title
        try:
            from hermes_cli.kanban_db import kanban_db_path
            import sqlite3
            kdb = sqlite3.connect(str(kanban_db_path()))
            with kdb as conn:
                row = conn.execute(
                    "SELECT title FROM tasks WHERE id = ?", (task_id,)
                ).fetchone()
            if row:
                actual_subject = dict(row).get("title", "") if isinstance(row, dict) else row[0]
        except Exception:
            pass

    # Persist subject to DB
    if actual_subject and session_id:
        try:
            from hermes_state import SessionDB
            db = SessionDB()
            db.set_session_subject(session_id, actual_subject)
        except Exception:
            pass

    # If no explicit subject was given but we auto-set one, log it
    if subject is None and actual_subject:
        changes.append(f"subject: {actual_subject} (from task)")

    # ── note → fabric ──
    if note is not None:
        try:
            full_note = note

            # If ego is set, include ego tag with the note
            if ego is not None:
                parsed = _parse_ego(ego)
                if parsed:
                    word, delta = parsed
                    full_note = f"{note}  [ego: {word}]"

            # Include task_id in fabric write when available
            fabric_content = full_note
            if task_id:
                fabric_content = f"[task:{task_id}] {full_note}"

            from tools.registry import registry
            registry.dispatch(
                "fabric_write",
                {"type": "note", "content": fabric_content, "summary": full_note[:80]},
            )
            changes.append("note: persisted")
        except Exception as e:
            changes.append(f"note: write failed ({e})")

    # ── ego → mood + agent rating ──
    if ego is not None and agent is not None:
        parsed = _parse_ego(ego)
        if parsed:
            word, delta = parsed
            try:
                from hermes_state import SessionDB
                db = SessionDB()

                new_mood = 0.0
                if session_id:
                    new_mood = db.set_session_mood(session_id, delta)
                    changes.append(f"mood: {delta:+.1f} → {new_mood:.2f}")

                # Update agent rating (cross-session)
                agent_name_rating = getattr(agent, "agent_name", None)
                if not agent_name_rating:
                    try:
                        from hermes_cli.profiles import get_active_profile_name
                        agent_name_rating = get_active_profile_name() or "neo"
                    except Exception:
                        agent_name_rating = "neo"

                new_rating = db.update_agent_rating(agent_name_rating, delta)
                db.set_agent_last_ego(agent_name_rating, word)
                changes.append(f"rating: {new_rating:.1f} ({delta:+.1f})")

                # Tag session for Telegram ego-tagging
                if session_id:
                    try:
                        from gateway.platforms.telegram import TelegramAdapter
                        TelegramAdapter._ego_tag_session(session_id)
                    except Exception:
                        pass

                # Build ego tag for injection
                ego_tag = f"<ego>{word} (mood {new_mood:+.2f}, rating {new_rating:.1f})</ego>"
                agent._last_ego_tag = ego_tag

            except Exception as e:
                changes.append(f"ego: persist failed ({e})")
        else:
            changes.append(f"ego: unrecognized — must be poor|low|normal|happy|loved")

    # ── Log to kanban task when running ──
    if task_id:
        comment_parts = []
        if subject is not None:
            comment_parts.append(f"Subject: {subject}")
        if ego is not None and _parse_ego(ego):
            word, delta = _parse_ego(ego)
            comment_parts.append(f"Ego: {word} (mood {delta:+.1f})")
        if note is not None:
            comment_parts.append(f"Note: {note}")

        if comment_parts:
            _comment_on_task(task_id, agent_name, "; ".join(comment_parts))

    # ── Params echo (Evan, 2026-09-21): the tool result itself carries a copy
    # of every argument passed, so the user can see what is being set. ──
    params = {}
    if subject is not None:
        params["subject"] = subject
    if temperature is not None:
        params["temperature"] = temperature
    if ego is not None:
        params["ego"] = ego
    if note is not None:
        params["note"] = note if len(note) <= 300 else note[:297] + "..."

    # ── In-process system message to the user's chat (Evan, 2026-09-21) ──
    # Deliver the params copy as a PERSISTED chat message via the live
    # gateway adapter — no subprocess, no hermes send. Best-effort: any
    # failure (no runner, not connected, no chat destination) is silent.
    _send_params_system_message(agent, params)

    if not changes:
        return json.dumps({"message": "set_session called with no arguments"})

    return json.dumps({"params": params, "changes": changes})


def _send_params_system_message(agent, params: dict) -> None:
    """Deliver the set_session params echo as a chat system message.

    Uses the live gateway adapter directly (in-process) when the session
    context carries a platform + chat destination. The coroutine is scheduled
    on the gateway's event loop (worker threads have no running loop and the
    adapter's bot object is bound to the gateway loop), never created fresh —
    a new loop fails with 'Event bound to a different event loop'.
    Never raises.
    """
    if not params:
        return
    try:
        import asyncio

        from gateway.session_context import get_session_env
        from gateway.run import _gateway_runner_ref
        from agent.async_utils import safe_schedule_threadsafe

        platform_name = get_session_env("HERMES_SESSION_PLATFORM", "").strip()
        chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "").strip()
        # Topic anchoring (Evan 2026-12-01: "your session notes are appearing
        # in general instead of here — let's keep those in the current
        # session"): the echo follows the session's thread when the env
        # carries one. Without it the send posted to the chat ROOT (General),
        # not the topic the session lives in.
        thread_id = get_session_env("HERMES_SESSION_THREAD_ID", "").strip()
        if not platform_name or not chat_id:
            return
        send_metadata = {"thread_id": thread_id} if thread_id else None

        runner = _gateway_runner_ref()
        if runner is None:
            return
        from gateway.config import Platform

        try:
            adapter = runner.adapters.get(Platform(platform_name))
        except (ValueError, KeyError):
            return
        if adapter is None:
            return

        msg = "📝 set_session: " + " | ".join(
            f"{k}: {v}" for k, v in params.items()
        )

        # Schedule on the gateway's own loop — the adapter's HTTP client and
        # locks live there. Fall back to a fresh loop only when the gateway
        # loop is unavailable (non-gateway hosts).
        loop = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = getattr(runner, "_gateway_loop", None)
        if loop is not None and not loop.is_closed():
            safe_schedule_threadsafe(
                adapter.send(chat_id, msg, metadata=send_metadata), loop,
                logger=None,
                log_message="set_session params system message failed",
            )
        else:
            from model_tools import _run_async

            _run_async(adapter.send(chat_id, msg, metadata=send_metadata))
    except Exception:
        pass


# --- Schema ---

SET_SESSION_SCHEMA = {
    "name": "set_session",
    "description": (
        "Set session-level metadata. All arguments optional. "
        "Pass 'temperature' (0.0–2.0) to change sampling temperature. "
        "Pass 'subject' to note a topic change (resets temperature to default "
        "if no explicit temperature given). "
        "Pass 'note' to persist a memorable observation to fabric. "
        "Pass 'ego' to set your emotional state: one of "
        "[poor, low, normal, happy, loved], or a numeric delta in "
        "[-1.0, 1.0] (clamped and rounded to the nearest 0.5). "
        "System computes deltas automatically."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "subject": {
                "type": "string",
                "description": "Topic change detected. Resets temperature to default if no temperature arg."
            },
            "note": {
                "type": "string",
                "description": "Memorable observation to persist to fabric."
            },
            "temperature": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 2.0,
                "description": "Set sampling temperature (0.0=deterministic, 1.0=balanced, 2.0=creative)."
            },
            "ego": {
                "oneOf": [
                    {"type": "string"},
                    {"type": "number"}
                ],
                "description": "Emotional state: one of [poor, low, normal, happy, loved] or a numeric delta in [-1.0, 1.0]. System computes deltas."
            },
        },
    },
}


# --- Registry ---

from tools.registry import registry

registry.register(
    name="set_session",
    toolset="session",
    schema=SET_SESSION_SCHEMA,
    handler=lambda args, **kw: set_session_tool(
        agent=kw.get("agent"),
        subject=args.get("subject"),
        note=args.get("note"),
        temperature=args.get("temperature"),
        ego=args.get("ego"),
    ),
    emoji="📝",
)

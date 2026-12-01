#!/usr/bin/env python3
"""Mention wake: a profile-name mention on a real message acts as a tell.

Phase 2, t_4aacbaac step 4. When inbound group/topic text names registered
profile names/aliases, fire a topic-anchored wake for each hit — reusing the
same delivery path as ``tell`` (``hermes send -t`` with an explicit
``profile:platform:chat:thread`` target), so the woken agent's session lives
in the same topic.

Guards (Evan rulings / spec):
- REAL message text only. Quoted material, observed-group context, and
  memory-injected content are data, not commands — the scan runs on
  ``event.text`` only, never on channel context/backfill.
- Never wake an agent for its own message (self-mention skip).
- Rate-limit per (topic, profile) pair so a chatty exchange cannot storm
  wakes.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from typing import Optional

logger = logging.getLogger(__name__)

MENTION_WAKE_MIN_INTERVAL_SECONDS = 10.0

_SHARED_CHAT_TYPES = {"group", "supergroup", "channel"}


def _platform_value(platform) -> str:
    val = getattr(platform, "value", platform)
    return str(val or "").strip()


def _topic_key(event) -> Optional[str]:
    """Return a stable topic key for shared chats; None for DM/unknown."""
    source = getattr(event, "source", None)
    if source is None:
        return None
    chat_type = str(getattr(source, "chat_type", "") or "").strip().lower()
    chat_id = str(getattr(source, "chat_id", "") or "").strip()
    thread_id = str(getattr(source, "thread_id", "") or "").strip()
    platform = _platform_value(getattr(source, "platform", None))
    if not chat_id:
        return None
    if chat_type not in _SHARED_CHAT_TYPES and not thread_id:
        return None
    return f"{platform}:{chat_id}:{thread_id}"


def _wake_target(profile: str, event) -> Optional[str]:
    """Build ``profile:platform:chat[:thread]`` from the event's chat."""
    source = getattr(event, "source", None)
    if source is None:
        return None
    platform = _platform_value(getattr(source, "platform", None))
    chat_id = str(getattr(source, "chat_id", "") or "").strip()
    thread_id = str(getattr(source, "thread_id", "") or "").strip()
    if not platform or not chat_id:
        return None
    target = f"{profile}:{platform}:{chat_id}"
    if thread_id:
        target = f"{target}:{thread_id}"
    return target


class MentionWakeLimiter:
    """Per (topic, profile) wake limiter, in-memory.

    Single-process gateway; a restart clears state (acceptable — the limiter
    is a storm guard, not an accounting ledger).
    """

    def __init__(self, min_interval: float = MENTION_WAKE_MIN_INTERVAL_SECONDS):
        self.min_interval = min_interval
        self._last: dict[tuple[str, str], float] = {}

    def allow(self, topic_key: str, profile: str) -> bool:
        now = time.monotonic()
        key = (topic_key, profile)
        last = self._last.get(key)
        if last is not None and (now - last) < self.min_interval:
            return False
        self._last[key] = now
        return True


_DEFAULT_LIMITER = MentionWakeLimiter()


def fire_mention_wakes(
    event,
    *,
    self_profile: Optional[str] = None,
    limiter: Optional[MentionWakeLimiter] = None,
) -> list[str]:
    """Wake every registered profile mentioned in a real message.

    Returns the list of profiles actually woken (after self-skip and rate
    limiting). Never raises — a failure logs and is skipped so message flow
    is never broken by the wake path.
    """
    if getattr(event, "internal", False):
        return []
    # Agent wake deliveries are transport, not conversation: their envelope
    # names the sender ("Incoming message from X"), so scanning them re-wakes
    # the sender and the agents ping-pong unboundedly (2026-12-01 storm).
    if getattr(event, "wake_delivery", False):
        return []
    text = getattr(event, "text", None)
    if not text:
        return []
    topic_key = _topic_key(event)
    if topic_key is None:
        return []
    try:
        from gateway.mention_aliases import load_registry

        registry = load_registry()
    except Exception:
        logger.warning("mention wake scan skipped: registry unavailable", exc_info=True)
        return []

    woken: list[str] = []
    limiter = limiter or _DEFAULT_LIMITER
    self_profile = (self_profile or "").strip().lower()
    for profile in registry.mentions(text):
        if profile == self_profile:
            continue
        if not limiter.allow(topic_key, profile):
            continue
        target = _wake_target(profile, event)
        if not target:
            continue
        if _dispatch_wake(profile, target, text):
            woken.append(profile)
    return woken


def _dispatch_wake(profile: str, target: str, text: str) -> bool:
    """Deliver the mention wake via the verified ``hermes send -t`` path."""
    sender = (os.environ.get("USERNAME") or "gateway").strip()
    wrapped = (
        f"Incoming message from {sender} follows:\n"
        "---\n"
        f"{text}\n"
        "---\n"
    )
    try:
        run = subprocess.run(
            ["hermes", "send", "-t", target, "--json", wrapped],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("mention wake to %s failed to launch: %s", profile, exc)
        return False
    if run.returncode != 0:
        logger.warning(
            "mention wake to %s failed (exit %d): %s",
            profile,
            run.returncode,
            (run.stderr or run.stdout or "")[-300:],
        )
        return False
    try:
        detail = json.loads(run.stdout) if run.stdout.strip() else {}
    except json.JSONDecodeError:
        detail = {}
    if detail.get("error") or detail.get("status") == "dropped":
        logger.warning("mention wake to %s not delivered: %s", profile, detail)
        return False
    logger.info("mention wake delivered to %s (%s)", profile, target)
    return True

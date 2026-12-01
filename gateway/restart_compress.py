"""Boot-time context compression sweep (Evan 2026-12-01).

A gateway restart is a stopping point: caches be damned, every session's
context window owned by that gateway gets compressed on boot so prefill is
cheap and restarts don't spend minutes rehydrating old nonsense.

Design (Zephyr, 2026-12-01):
- Reuses the EXACT production /compress path — the sweep synthesizes a
  MessageEvent (``/compress here 2``) per candidate session origin and calls
  ``_handle_compress_command_inner`` directly. No duplicated compression
  logic, no drift between manual and boot compression.
- Per-session errors are contained: one session's failure never aborts the
  sweep and never blocks gateway startup.
- Runs as a supervised background task AFTER startup restore completes, so
  resume/redelivery always win the race against the sweep.
- Selection: open (not ended, not suspended) sessions with >=4 messages
  whose token estimate exceeds the configured floor. The floor keeps LLM
  cost proportional to value — tiny sessions aren't worth a compressor call.
- VISIBILITY (Evan 2026-12-01: "I have to see it and know it happened. Do
  not keep it a secret"): every compressed session posts the same 🗜️
  summary the manual /compress path returns to the chat where that session
  lives, prefixed with the profile name — exact parity with /compress-all.
  Failures to POST are contained (logged, never raised) and never undo the
  compression. A sweep report line also goes to the profile's home channel
  when one is configured.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from gateway.platforms.base import MessageEvent

logger = logging.getLogger(__name__)

# Rough-estimate token floor for eligibility. Sessions below this cost more
# to compress than they save on prefill. Overridable via config
# (compression.restart_min_tokens).
DEFAULT_RESTART_MIN_TOKENS = 8000

# Hard cap on how many sessions one boot sweep will compress, protecting
# against a pathological store of thousands of fat sessions burning LLM
# credits on a boot loop. Biggest-first: max savings per compressor call.
DEFAULT_RESTART_MAX_SESSIONS = 50

# Total wall-clock budget for the sweep. Excess sessions are left
# un-compressed; the next restart gets them.
DEFAULT_RESTART_BUDGET_SECONDS = 900.0

# Crash-loop guard: if the last sweep ran within this window, skip this boot.
DEFAULT_RESTART_SWEEP_COOLDOWN_S = 600.0


@dataclass
class RestartCompressReport:
    """Outcome of one boot sweep — logged, never chatty."""

    candidates: int = 0
    compressed: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list = field(default_factory=list)

    def line(self) -> str:
        parts = [f"restart-compress: {self.compressed}/{self.candidates} compressed"]
        if self.skipped:
            parts.append(f"{self.skipped} skipped")
        if self.failed:
            parts.append(f"{self.failed} failed")
        return ", ".join(parts)


def _restart_compress_config(raw: Optional[dict]) -> dict:
    """Merge compression.restart_* settings over defaults (all optional)."""
    cfg = {
        "enabled": True,
        "min_tokens": DEFAULT_RESTART_MIN_TOKENS,
        "max_sessions": DEFAULT_RESTART_MAX_SESSIONS,
        "budget_seconds": DEFAULT_RESTART_BUDGET_SECONDS,
        "cooldown_s": DEFAULT_RESTART_SWEEP_COOLDOWN_S,
    }
    if not isinstance(raw, dict):
        return cfg
    if "enabled" in raw:
        cfg["enabled"] = str(raw.get("enabled")).lower() in {"1", "true", "yes", "on"}
    for key, cast in (
        ("min_tokens", int),
        ("max_sessions", int),
        ("budget_seconds", float),
        ("cooldown_s", float),
    ):
        val = raw.get(key)
        if val is None:
            continue
        try:
            parsed = cast(val)
        except (TypeError, ValueError):
            logger.warning("restart-compress: bad value for %s: %r", key, val)
            continue
        if parsed > 0:
            cfg[key] = parsed
    return cfg


def _entry_token_estimate(entry) -> int:
    """Cheap token estimate for an entry without loading full history.

    ``last_prompt_tokens`` (when > 0) is the exact prefill figure from the
    last real turn — the best available signal. ``input_tokens`` (cumulative
    API-reported) is the fallback proxy.
    """
    last = getattr(entry, "last_prompt_tokens", 0) or 0
    if last > 0:
        return last
    return getattr(entry, "input_tokens", 0) or 0


def _candidate_entries(runner) -> list:
    """Open, non-suspended entries with a live origin.

    The >=4-message check happens in ``_compress_one`` against the loaded
    transcript (the in-memory entry carries no message_count); the token
    floor here is the primary size filter.
    """
    store = runner.session_store
    with store._lock:  # noqa: SLF001 — same pattern as the resume path
        store._ensure_loaded_locked()  # noqa: SLF001
        return [
            entry
            for entry in store._entries.values()  # noqa: SLF001
            if not entry.suspended and entry.origin is not None
        ]


async def _compress_one(runner, entry, *, min_tokens: int) -> tuple:
    """Compress one session via the production /compress path.

    Returns ``(session_key, outcome, result_text)`` where outcome is
    "compressed", "skipped", or "failed:<msg>" and result_text is the
    handler's return string (the same 🗜️ summary a manual /compress shows
    the user) when outcome == "compressed", else the outcome text / None.
    """
    session_key = entry.session_key

    history = await runner.async_session_store.load_transcript(entry.session_id)
    if not history or len(history) < 4:
        return session_key, "skipped", None

    from agent.model_metadata import estimate_messages_tokens_rough

    msgs = [m for m in history if m.get("role") in {"user", "assistant", "tool"}]
    approx_tokens = estimate_messages_tokens_rough(msgs)
    if approx_tokens < min_tokens:
        return session_key, "skipped", None

    # Synthesize the exact event shape the manual handler expects. "here 2"
    # keeps the last two exchanges verbatim — recent context survives, the
    # fat middle gets summarized.
    event = MessageEvent(text="/compress here 2", source=entry.origin)
    try:
        result = await runner._handle_compress_command_inner(event)  # noqa: SLF001
    except Exception as exc:  # noqa: BLE001 — per-session containment
        return session_key, f"failed:{exc}", None

    lowered = (result or "").lower()
    if "nothing to do" in lowered or "not enough" in lowered:
        return session_key, "skipped", None
    if "failed" in lowered or "error" in lowered or "unable" in lowered:
        return session_key, f"failed:{(result or '')[:160]}", None
    return session_key, "compressed", result


def _cooldown_active(marker_path: Optional[str], cooldown_s: float) -> bool:
    """True when a recent sweep's marker says we're inside the cooldown."""
    if not marker_path:
        return False
    try:
        age = time.time() - os.path.getmtime(marker_path)
    except FileNotFoundError:
        return False
    except OSError:
        return False
    return age < cooldown_s


async def run_restart_compress_sweep(runner, config_raw: Optional[dict] = None) -> RestartCompressReport:
    """One boot sweep. NEVER raises — failures are logged into the report."""
    report = RestartCompressReport()
    try:
        cfg = _restart_compress_config(config_raw)
        if not cfg["enabled"]:
            logger.info("restart-compress: disabled via config")
            return report

        marker_home = getattr(runner, "_hermes_home", None)
        if marker_home is None:
            from gateway import run as _run_mod

            marker_home = getattr(_run_mod, "_hermes_home", None)
        marker_path = os.path.join(str(marker_home), ".restart_compress_ran") if marker_home else None
        if _cooldown_active(marker_path, cfg["cooldown_s"]):
            logger.info("restart-compress: previous sweep inside cooldown window; skipping")
            return report

        entries = _candidate_entries(runner)
        entries = [e for e in entries if _entry_token_estimate(e) >= cfg["min_tokens"]]
        entries.sort(key=_entry_token_estimate, reverse=True)
        entries = entries[: cfg["max_sessions"]]
        report.candidates = len(entries)
        if not entries:
            logger.info("restart-compress: no eligible sessions")
            _stamp_marker(marker_path)
            return report

        loop = asyncio.get_event_loop()
        deadline = loop.time() + cfg["budget_seconds"]
        processed = 0
        for entry in entries:
            if loop.time() > deadline:
                logger.warning(
                    "restart-compress: budget exhausted, %d sessions left for next boot",
                    len(entries) - processed,
                )
                break
            # A session that started/resumed mid-sweep is live — never touch.
            try:
                if runner._is_session_running(entry.session_key):  # noqa: SLF001
                    report.skipped += 1
                    processed += 1
                    continue
            except Exception:
                logger.debug("restart-compress: liveness check failed", exc_info=True)

            _key, outcome, vis_result = await _compress_one(
                runner, entry, min_tokens=cfg["min_tokens"]
            )
            if outcome == "compressed":
                report.compressed += 1
                logger.info("restart-compress: compressed %s", _key)
                # Visibility (Evan 2026-12-01): post the same 🗜️ summary the
                # manual command produces to the session's own chat. The
                # compression stands regardless of whether the post lands.
                await _post_session_visibility(runner, entry, vis_result)
            elif outcome == "skipped":
                report.skipped += 1
            else:
                report.failed += 1
                report.errors.append(f"{_key}: {outcome}")
                logger.warning("restart-compress: %s", outcome)
            processed += 1

        _stamp_marker(marker_path)
    except Exception:
        logger.exception("restart-compress: sweep crashed (non-fatal)")
    return report


def _stamp_marker(marker_path: Optional[str]) -> None:
    if not marker_path:
        return
    try:
        with open(marker_path, "w", encoding="utf-8") as fh:
            fh.write(str(time.time()))
    except OSError:
        logger.debug("restart-compress: could not stamp cooldown marker", exc_info=True)


def _profile_name() -> str:
    """Display name for fleet-prefixed posts (parity with /compress-all)."""
    return (
        os.environ.get("HERMES_AGENT_NAME")
        or os.environ.get("HERMES_PROFILE")
        or "agent"
    )


def _session_visibility_line(result: Optional[str]) -> str:
    """Build the per-session visible post from the inner handler's result.

    The sweep gets the SAME string the manual /compress command returns to
    the user, so the user sees identical output whether they typed the
    command or the boot sweep did the work. Prefix with the profile name so
    fleet members are distinguishable, exactly like /compress-all replies.
    """
    text = (result or "").strip() or "🗜️ restart compression ran (no detail returned)"
    return f"[{_profile_name()}] {text}"


async def _post_session_visibility(runner, entry, result: Optional[str]) -> bool:
    """Post the compression summary to the session's own chat.

    Best-effort and fully contained: a missing adapter, a disconnected
    platform, or a send failure is logged and swallowed — it must never
    raise into the sweep (the compression already happened and stands)
    and must never block or crash boot. Returns True when a post went out.
    """
    origin = getattr(entry, "origin", None)
    platform = getattr(origin, "platform", None)
    chat_id = getattr(origin, "chat_id", None)
    if platform is None or not chat_id:
        return False

    adapters = getattr(runner, "adapters", None) or {}
    adapter = adapters.get(platform) if hasattr(adapters, "get") else None
    if adapter is None:
        logger.info(
            "restart-compress: no adapter for %s; summary not posted", platform
        )
        return False

    message = _session_visibility_line(result)
    metadata = None
    try:
        build_meta = getattr(runner, "_thread_metadata_for_target", None)
        if callable(build_meta):
            thread_id = getattr(origin, "thread_id", None)
            metadata = build_meta(platform, chat_id, thread_id, adapter=adapter)
    except Exception:
        logger.debug("restart-compress: metadata build failed", exc_info=True)

    try:
        await adapter.send(str(chat_id), message, metadata=metadata)
        logger.info(
            "restart-compress: posted summary to %s:%s", platform, chat_id
        )
        return True
    except Exception as exc:  # noqa: BLE001 — visibility is best-effort
        logger.warning(
            "restart-compress: summary post to %s:%s failed: %s",
            platform,
            chat_id,
            exc,
        )
        return False


async def _post_home_report(runner, report: RestartCompressReport) -> None:
    """Post the single sweep report line to the profile's home channel.

    Resolves the configured home channel per platform (same source the
    startup notification uses) and sends one line. Best-effort: no home
    channel configured, missing adapter, or send trouble means the report
    stays log-only. Never raises.
    """
    try:
        line = f"[{_profile_name()}] {report.line()}"
        config = getattr(runner, "config", None)
        platforms = getattr(config, "platforms", None) or {}
        adapters = getattr(runner, "adapters", None) or {}
        posted = False
        for platform, platform_cfg in platforms.items():
            home = getattr(platform_cfg, "home_channel", None)
            chat_id = getattr(home, "chat_id", None) if home else None
            if not chat_id:
                continue
            adapter = adapters.get(platform) if hasattr(adapters, "get") else None
            if adapter is None:
                continue
            metadata = None
            build_meta = getattr(runner, "_thread_metadata_for_target", None)
            if callable(build_meta):
                try:
                    metadata = build_meta(
                        platform,
                        chat_id,
                        getattr(home, "thread_id", None),
                        adapter=adapter,
                    )
                except Exception:
                    logger.debug("restart-compress: report metadata build failed", exc_info=True)
            try:
                await adapter.send(str(chat_id), line, metadata=metadata)
                posted = True
            except Exception as exc:  # noqa: BLE001 — best-effort
                logger.warning(
                    "restart-compress: home report post to %s:%s failed: %s",
                    platform,
                    chat_id,
                    exc,
                )
        if not posted:
            logger.info("restart-compress: no reachable home channel for report line")
    except Exception:  # noqa: BLE001 — report delivery is best-effort
        logger.debug("restart-compress: home report post skipped", exc_info=True)


async def restart_compress_task(runner, delay_s: float = 5.0) -> None:
    """Settle-after-boot wrapper: wait, sweep, log the report line."""
    await asyncio.sleep(delay_s)
    config_raw = None
    try:
        from gateway.run import _load_gateway_config

        comp_cfg = (_load_gateway_config() or {}).get("compression", {}) or {}
        config_raw = comp_cfg.get("restart", {})
    except Exception:
        logger.debug("restart-compress: config load failed; using defaults", exc_info=True)
    report = await run_restart_compress_sweep(runner, config_raw)
    logger.info(report.line())
    # Visibility (Evan 2026-12-01): one report line to the profile's home
    # channel so the user sees that the boot sweep ran and what it did.
    await _post_home_report(runner, report)

"""Plan step generator — turn a title+goal into steps with per-step expansions.

Invoked by ``plan new`` when no explicit steps are supplied (Step 9 of the
unified plan API). Mirrors ``kanban_decompose.py`` exactly: lazy aux client
import inside the function, a JSON response, a lenient parse, never raises on
expected failure modes. The reasoning shape is sequential-thinking (draft,
critique, refine) internalised in the prompt — not an MCP round-trip, which
the handler cannot make.

The returned titles/expansions are NOT validated here: the caller runs them
through the same ``plan_limits`` hard-refusal checks as hand-authored steps
(128-byte titles, 2K expansions, 2K goal, 12 steps) before anything is
written, so both paths produce the same bounded object.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are the Hermes Plan planner. A user wants a multistep Plan given a title and goal. You produce a JSON list of steps, each with a short title and an expansion (the spec section governing that step).

Reason internally in three passes before writing output:
1. DRAFT — free-associate the full work implied by the goal.
2. CRITIQUE — cut noise: merge overlapping items, drop anything not required by the goal, reorder so each step builds on the one before.
3. REFINE — check every step is self-contained (a fresh agent with only this step's expansion can execute it), and keep the sequence the smallest set that achieves the goal.

Output ONLY the refined result — never the draft or critique.

Output a single JSON object with this exact shape:

  {
    "steps": [
      {"title": "<imperative, <= 128 bytes>", "expansion": "<spec section for this step>"},
      ...
    ]
  }

Constraints (hard limits):
- 1 to 12 steps total. More than 12 should use subplans.
- Each title: imperative voice, at most 128 UTF-8 bytes.
- Each expansion: the step's spec ground truth, at most 2048 characters, written for a worker who has NO other context about the plan.
- Do not number titles. Do not add meta-sections like "Steps:" inside an expansion. The expansion is the instruction.

No preamble, no closing remarks, no code fences. Output only the JSON object.
"""

_USER_TEMPLATE = """Title: {title}
Goal:
{goal}
"""

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


@dataclass
class GeneratePlanOutcome:
    """Result of generating plan steps from a title+goal."""

    ok: bool
    reason: str = ""
    titles: Optional[list[str]] = None
    expansions: Optional[list[str]] = None


def _extract_json_blob(raw: str) -> Optional[dict]:
    if not raw:
        return None
    stripped = _FENCE_RE.sub("", raw.strip())
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first == -1 or last == -1 or last <= first:
        return None
    candidate = stripped[first : last + 1]
    try:
        val = json.loads(candidate)
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(val, dict):
        return None
    return val


def generate_plan_steps(
    title: str,
    goal: str,
    *,
    timeout: Optional[int] = None,
) -> GeneratePlanOutcome:
    """Generate plan steps + per-step expansions from a title and goal.

    Returns an outcome describing what happened. Never raises for expected
    failure modes (aux client unavailable, API error, malformed response,
    no steps returned) — those surface via ``ok=False``.
    """
    try:
        from agent.auxiliary_client import call_llm  # type: ignore
    except Exception as exc:
        logger.debug("plan_generate: auxiliary client import failed: %s", exc)
        return GeneratePlanOutcome(False, "auxiliary client unavailable")

    user_msg = _USER_TEMPLATE.format(
        title=(title or "")[:400],
        goal=(goal or "")[:2000],
    )
    try:
        resp = call_llm(
            task="plan_planner",
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=4000,
            timeout=timeout or 180,
        )
    except Exception as exc:
        logger.info("plan_generate: API call failed (%s)", exc)
        return GeneratePlanOutcome(False, f"LLM error: {type(exc).__name__}")

    try:
        raw = resp.choices[0].message.content or ""
    except Exception:
        raw = ""

    parsed = _extract_json_blob(raw)
    if parsed is None:
        return GeneratePlanOutcome(False, "generator returned malformed JSON")

    raw_steps = parsed.get("steps") or []
    if not isinstance(raw_steps, list) or not raw_steps:
        return GeneratePlanOutcome(False, "generator returned no steps")

    titles: list[str] = []
    expansions: list[str] = []
    for idx, entry in enumerate(raw_steps):
        if not isinstance(entry, dict):
            return GeneratePlanOutcome(False, f"steps[{idx}] is not an object")
        step_title = entry.get("title")
        if not isinstance(step_title, str) or not step_title.strip():
            return GeneratePlanOutcome(
                False, f"steps[{idx}].title is missing or empty"
            )
        expansion = entry.get("expansion")
        if not isinstance(expansion, str):
            expansion = ""
        titles.append(step_title.strip())
        expansions.append(expansion.strip())
    return GeneratePlanOutcome(True, "", titles, expansions)

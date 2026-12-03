# Bugtool dispatch queue

`bugtool` is the wiki-backed bug tracker for the Hermes fleet (`scripts/bugtool.py`).
Bug reports live as dated, front-mattered markdown under `wiki/Projects/<project>/bugs/`;
`bugtoold` (`scripts/bugtoold.py`) watches them, commits watched changes, and dispatches
checked bugs to the kanban board through the normal dispatch gates.

This page documents the dispatch queue and the targeted-verification policy that sits on
top of it.

## Verification lane (Evan)

Every change gets code-review-graph blast-radius analysis, agent review, and the named
test files that change touched. There is no slow lane and there is no suite — the
22,000-test battery is never run (policy below).

## Verification policy: targeted tests only (Evan, 2026-12-03)

**The full suite is never run from bugtool.** `bugtool verify`, its `VERIFY_SUITES`
registry, the drain hook that spawned it, and the `red-test-10am` cron arming were all
removed in `1092c00da3` (t_692a4d51). Evan, verbatim:

> "Don't run that fucking test battery of 22000 tests ever again. We do targeted tests,
> not 22000."

What replaces it:

- **Per change, targeted.** Verification runs the named files a change touched, in
  seconds. Code-review-graph supplies the blast radius; it does not imply a suite run.
- **Reds are fixed when they are seen.** No "pre-existing" / "environmental" verdict: a
  red is either fixed at its cause or named with its cause. Leaving it red is a failure
  of the change, not a note in a summary.
- **No auto-dispatched fix cards.** Nothing spawns a fixer from a test run. A red found
  during work is that work's job; anything else is filed by a human.

## One-at-a-time per assignee

`MAX_LIVE_BUG_TASKS = 1` per assignee (Evan 2026-11-17): at most one live bug task per
assignee before further dispatches for that agent are **deferred** — never dropped.

- Different assignees run in parallel; the same assignee drains **newest-first**
  (Evan 2026-11-17: "NEWEST first. Those are the important ones" — the sweep
  scans date-sorted descending, so the freshest checked bug goes when the slot
  frees; the stale old tail waits for triage).
- **DEFER, never drop** — a deferred file stays `pending` + checked and the next pass
  picks it up when the slot frees.
- `bugtool redispatch --directive` (force) bypasses the gate — the human asked for it.
- **Non-bug tasks don't hold the bug queue.** `live_bug_task_count` counts only tasks
  titled `BUG: <slug>` (the tool's own convention).
- **Blocked tasks don't count toward the cap** (Evan 2026-10-14) — a blocked bug task is
  not consuming attention, so it does not hold the slot.
- A separate, broader cap, `MAX_LIVE_TASKS_PER_AGENT = 5`, applies to all live tasks per
  agent (not just bugs), also defer-never-drop and force-bypassed by redispatch.

## Completion triggers

A kanban task completion fires `kick_dispatch` (`hermes_cli/kanban.py`) — every mutation
that can enable dispatch work, including `complete`, kicks one dispatch tick. So each
completion is a dispatch event: the queue self-drains and the next checked bug goes out
automatically. Nothing else fires at the drain — no suite run, no auto-filed fix card.

## Per-test ceiling

`pyproject.toml` sets a global `timeout = 120` (pytest-timeout): no single test may
outlast real usage. Offenders fail loud as Timeout instead of silently grinding.

## State / logs

Everything lives under `BUGTOOL_STATE_ROOT` (default `~/.local/state/bugtool`):

- `bugs-dispatched.log` — dispatch records (one JSON line per dispatch attempt).

The `suite-verify.json` / `suite-verify.log` state files are gone with the verify run
(`1092c00da3`); nothing writes them any more.

#!/usr/bin/env python3
"""Pre-training checks: memory, swap, Ollama, and scheduled or running heavy jobs.

Exits 0 only if every check passes. Run through scripts/preflight.sh.
Heavy-job schedules are read from their launchd plists, so they stay correct
when a job's time changes.
"""

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

# The checks themselves live in agent-rules (shared with heavy-guard since 2026-11-13).
# AGENT_RULES_SCRIPTS overrides the folder. This file keeps Local.Trainer's flags and thresholds.
SHARED = os.environ.get("AGENT_RULES_SCRIPTS", str(Path.home() / "agent-rules" / "scripts"))
sys.path.insert(0, SHARED)
if not Path(SHARED, "heavy_checks.py").is_file():  # one copy only (heavy-guard design, 2026-11-13): no local fallback
    sys.exit(f"preflight: {SHARED}/heavy_checks.py is missing. Clone ndabney562/agent-rules to ~/agent-rules "
             "(or set AGENT_RULES_SCRIPTS); training stays blocked until it's there.")

from heavy_checks import (  # noqa: E402,F401  (re-exported: tests and callers use pf.<name>)
    HEAVY_JOBS,
    HEAVY_PROCESS_PATTERNS,
    LAUNCH_AGENTS,
    _run,
    drop_finished,
    heavy_processes,
    load_schedules,
    next_starts,
    ollama_loaded_models,
    parse_memory_free_pct,
    parse_swap_used_mb,
    running_jobs,
    schedule_conflicts,
    schedule_entries,
)


def run_checks(args, now=None):
    """Return a list of (name, ok, detail)."""
    now = now or dt.datetime.now()
    results = []

    free = parse_memory_free_pct(_run(["memory_pressure"]) or "")
    results.append(("memory", free is not None and free >= args.min_free_pct,
                    f"{free}% free (need {args.min_free_pct}%)"))

    swap = parse_swap_used_mb(_run(["sysctl", "vm.swapusage"]) or "")
    results.append(("swap", swap is not None and swap <= args.max_swap_mb,
                    f"{swap:.0f} MB used (max {args.max_swap_mb})" if swap is not None else "unreadable"))

    ollama = _run(["ollama", "ps"])
    loaded = ollama_loaded_models(ollama) if ollama else []
    results.append(("ollama", not loaded,
                    "no model loaded" if not loaded else
                    f"loaded: {', '.join(loaded)} (free with: ollama stop <model>)"))

    procs = heavy_processes(_run(["ps", "-axo", "pid=,command="]) or "")
    launchctl = _run(["launchctl", "list"])
    jobs = running_jobs(launchctl or "")
    busy = jobs + procs
    results.append(("running jobs", not busy, "none" if not busy else "; ".join(busy)))

    conflicts = schedule_conflicts(load_schedules(), now, args.minutes, args.job_minutes)
    if launchctl and launchctl.strip():  # only trust "not running" when launchctl answered
        conflicts = drop_finished(conflicts, now, jobs)
    results.append(("schedule", not conflicts,
                    f"clear for the next {args.minutes} min" if not conflicts else
                    "; ".join(f"{label.split('.')[-1]} at {start:%a %H:%M}" for label, start in conflicts)))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minutes", type=int, default=120, help="expected training run length")
    parser.add_argument("--job-minutes", type=int, default=90,
                        help="assumed length of each heavy job (overruns are caught by the running-jobs check)")
    parser.add_argument("--min-free-pct", type=int, default=50)
    parser.add_argument("--max-swap-mb", type=float, default=2048)
    args = parser.parse_args(argv)

    results = run_checks(args)
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    failed = [name for name, ok, _ in results if not ok]
    print("preflight: OK" if not failed else f"preflight: FAILED ({', '.join(failed)})")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

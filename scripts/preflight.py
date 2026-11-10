#!/usr/bin/env python3
"""Pre-training checks: memory, swap, Ollama, and scheduled or running heavy jobs.

Exits 0 only if every check passes. Run through scripts/preflight.sh.
Heavy-job schedules are read from their launchd plists, so they stay correct
when a job's time changes.
"""

import argparse
import datetime as dt
import plistlib
import re
import subprocess
import sys
from pathlib import Path

LAUNCH_AGENTS = Path.home() / "Library" / "LaunchAgents"
HEAVY_JOBS = (
    "com.noahdabney.night-narration",
    "com.noahdabney.tiktok-evening",
    "com.noahdabney.hivemind-selfeval",
)
HEAVY_PROCESS_PATTERNS = ("episode.sh", "build.sh", "night-narration.sh", "evening.sh")


def parse_memory_free_pct(text):
    match = re.search(r"free percentage:\s*(\d+)%", text)
    return int(match.group(1)) if match else None


def parse_swap_used_mb(text):
    match = re.search(r"used = ([\d.]+)([MG])", text)
    if not match:
        return None
    value = float(match.group(1))
    return value * 1024 if match.group(2) == "G" else value


def ollama_loaded_models(text):
    """Model names from `ollama ps` output (first line is the header)."""
    return [line.split()[0] for line in text.strip().splitlines()[1:] if line.strip()]


def heavy_processes(ps_text, patterns=HEAVY_PROCESS_PATTERNS):
    """Lines of `ps -axo pid=,command=` whose command mentions a heavy script."""
    return [line.strip() for line in ps_text.splitlines()
            if any(p in line for p in patterns)]


def schedule_entries(plist):
    """StartCalendarInterval as a list of dicts (launchd allows a dict or a list)."""
    entries = plist.get("StartCalendarInterval", [])
    return [entries] if isinstance(entries, dict) else list(entries)


def next_starts(entry, now, horizon):
    """Start times of one calendar entry in [now - 1 day, now + horizon]."""
    starts = []
    day = (now - dt.timedelta(days=1)).replace(second=0, microsecond=0)
    while day <= now + horizon:
        weekday = (day.isoweekday() % 7)  # launchd: 0 = Sunday
        if "Weekday" not in entry or entry["Weekday"] % 7 == weekday:
            start = day.replace(hour=entry.get("Hour", 0), minute=entry.get("Minute", 0))
            if now - dt.timedelta(days=1) <= start <= now + horizon:
                starts.append(start)
        day += dt.timedelta(days=1)
    return starts


def schedule_conflicts(schedules, now, run_minutes, job_minutes):
    """Jobs whose window [start, start + job_minutes] overlaps [now, now + run_minutes].

    schedules: {label: [calendar entries]}. Returns [(label, start)].
    """
    run_end = now + dt.timedelta(minutes=run_minutes)
    job_len = dt.timedelta(minutes=job_minutes)
    conflicts = []
    for label, entries in schedules.items():
        for entry in entries:
            for start in next_starts(entry, now, dt.timedelta(minutes=run_minutes) + dt.timedelta(days=1)):
                if start < run_end and start + job_len > now:
                    conflicts.append((label, start))
    return sorted(conflicts, key=lambda c: c[1])


def drop_finished(conflicts, now, running_labels):
    """Drop jobs that started before now and are no longer running.

    The 90-minute job window is a guess for jobs we can't see yet. Once a job's
    start has passed, launchctl tells us for sure: no PID means it finished.
    Without this, night-narration (23:00, often done in minutes) blocked the
    23:15 smoke train every night from 2026-11-06 to 11-09.
    """
    return [(label, start) for label, start in conflicts
            if start > now or label in running_labels]


def running_jobs(launchctl_text, labels=HEAVY_JOBS):
    """Heavy launchd labels that currently have a PID in `launchctl list`."""
    running = []
    for line in launchctl_text.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] in labels and parts[0] != "-":
            running.append(parts[2])
    return running


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None


def load_schedules(labels=HEAVY_JOBS, agents_dir=LAUNCH_AGENTS):
    schedules = {}
    for label in labels:
        path = Path(agents_dir, f"{label}.plist")
        if path.is_file():
            with open(path, "rb") as f:
                schedules[label] = schedule_entries(plistlib.load(f))
    return schedules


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

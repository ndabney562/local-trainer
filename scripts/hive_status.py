"""Local.Trainer in the Hive feed (Hive link step 5, 2026-11-10): local-trainer.json says how far the pipeline got
and how last night went, so HiveMind, HiveTempo and Noah see a stuck trainer without opening a log.

Run at the end of every overnight run (overnight.sh traps EXIT). Publishes through `hivemind feed publish` only:
no tokens here, and a failure never fails the night."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIVEMIND = Path.home() / "AI.Stuff" / "HiveMind" / "hivemind"
STALE_MINUTES = 30 * 60  # one night plus the day after: a missed night shows as stale
ROUND0 = "data/raw/self_improve/round_0.stats.json"


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _trained(root: Path) -> bool:
    """A smoke train counts only when a run finished: failed and stopped runs write run_log.json too (Codex PR #19)."""
    return any((_json(p) or {}).get("status") == "finished" for p in root.glob("artifacts/runs/*/run_log.json"))


SAY = re.compile(r"^== (.*?) (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)$")


def stage(root: Path) -> str:
    """The first stage not yet done. Round 0's data writer leaves no finished marker, so the list stops there and
    the summary shows its progress instead of guessing it is done."""
    if not (root / "artifacts/smoke/base_eval_20_8bit.json").exists():
        return "Smoke eval"
    if not (root / "artifacts/baseline/base_eval_8bit.json").exists():
        return "Full base eval"
    if not _trained(root):
        return "Smoke train"
    return "Round 0 data"


def last_night(root: Path) -> dict | None:
    """The newest overnight log: its date, last step line (not "done") and the first failed preflight check."""
    logs = sorted((root / "artifacts").glob("overnight-*.log"))
    if not logs:
        return None
    text = logs[-1].read_text(encoding="utf-8", errors="replace").splitlines()
    steps = [m.group(1) for m in map(SAY.match, text) if m and m.group(1) != "done"]
    out = {"night": logs[-1].stem.removeprefix("overnight-"), "last": steps[-1] if steps else "no steps logged"}
    # Only a preflight that is still failing: a later "preflight: OK" (a retry that passed, or a later run appended
    # to the same log) clears it (Codex PR #19).
    results = [n for n, l in enumerate(text) if l.startswith("preflight: ")]
    if results and text[results[-1]].startswith("preflight: FAILED"):
        start = results[-2] + 1 if len(results) > 1 else 0
        fails = [l[len("FAIL"):].strip() for l in text[start:results[-1]] if l.startswith("FAIL")]
        if fails:
            out["reason"] = "preflight: " + fails[-1]
    return out


def summary(root: Path, now: datetime) -> dict:
    s = {"stage": stage(root)}
    night = last_night(root)
    if night:
        s.update(night)
    stats = _json(root / ROUND0)
    if s["stage"] == "Round 0 data" and isinstance(stats, dict) and isinstance(stats.get("questions"), int):
        s["round0_questions"] = stats["questions"] + int(stats.get("skipped_questions") or 0)
    try:
        s["base_accuracy"] = json.loads((root / "artifacts/baseline/base_eval_8bit.json").read_text())["accuracy"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {"schema": 1, "app": "local-trainer", "written_at": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "stale_after_minutes": STALE_MINUTES, "summary": s}


def publish(doc: dict, hivemind=HIVEMIND, runner=subprocess.run) -> bool:
    fd, path = tempfile.mkstemp(prefix="local-trainer-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        r = runner([str(hivemind), "feed", "publish", "local-trainer", path], capture_output=True, text=True, timeout=120)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


if __name__ == "__main__":
    doc = summary(ROOT, datetime.now(timezone.utc))
    if "--print" in sys.argv:
        print(json.dumps(doc, indent=2))
    else:
        print("hive feed: %s" % ("published" if publish(doc) else "not published"))

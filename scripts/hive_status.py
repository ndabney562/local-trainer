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
# The pipeline in order: (stage, the file that exists once it is done).
STAGES = [("Smoke eval", "artifacts/smoke/base_eval_20.json"),
          ("Full base eval", "artifacts/baseline/base_eval.json"),
          ("Smoke train", "artifacts/runs/*/run_log.json"),
          ("Round 0 data", "data/raw/self_improve/round_0.jsonl")]
SAY = re.compile(r"^== (.*?) (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)$")


def stage(root: Path) -> str:
    """The first stage whose output is missing, or "Round 0 training" once all listed are done."""
    for name, pattern in STAGES:
        if not list(root.glob(pattern)):
            return name
    return "Round 0 training"


def last_night(root: Path) -> dict | None:
    """The newest overnight log: its date, last step line (not "done") and the first failed preflight check."""
    logs = sorted((root / "artifacts").glob("overnight-*.log"))
    if not logs:
        return None
    text = logs[-1].read_text(encoding="utf-8", errors="replace").splitlines()
    steps = [m.group(1) for m in map(SAY.match, text) if m and m.group(1) != "done"]
    fails = [l[len("FAIL"):].strip() for l in text if l.startswith("FAIL")]
    out = {"night": logs[-1].stem.removeprefix("overnight-"), "last": steps[-1] if steps else "no steps logged"}
    if fails:
        out["reason"] = "preflight: " + fails[-1]
    return out


def summary(root: Path, now: datetime) -> dict:
    s = {"stage": stage(root)}
    night = last_night(root)
    if night:
        s.update(night)
    try:
        s["base_accuracy"] = json.loads((root / "artifacts/baseline/base_eval.json").read_text())["accuracy"]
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

import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hive_status  # noqa: E402

NOW = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)
LOG = """== preflight (30 min) 2026-11-09 23:15:01
PASS  swap: 0 MB used (max 2048)
FAIL  schedule: night-narration at Mon 23:00
preflight: FAILED (schedule)
== smoke train refused or failed 2026-11-09 23:15:08
== done 2026-11-09 23:15:08
"""


class HiveStatusTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "artifacts" / "baseline").mkdir(parents=True)
        (self.root / "artifacts" / "smoke").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, text="{}"):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def test_stage_follows_outputs(self):
        self.assertEqual(hive_status.stage(self.root), "Smoke eval")
        self.write("artifacts/smoke/base_eval_20_8bit.json")
        self.write("artifacts/baseline/base_eval_8bit.json")
        self.assertEqual(hive_status.stage(self.root), "Smoke train")
        self.write("artifacts/runs/r1/run_log.json", json.dumps({"status": "failed: OOM"}))
        self.assertEqual(hive_status.stage(self.root), "Smoke train", "a failed run is not a done smoke train")
        self.write("artifacts/runs/r2/run_log.json", json.dumps({"status": "finished"}))
        self.assertEqual(hive_status.stage(self.root), "Round 0 data")
        self.write(hive_status.ROUND0, json.dumps({"questions": 40, "skipped_questions": 2}))
        self.assertEqual(hive_status.summary(self.root, NOW)["summary"]["round0_questions"], 42)

    def test_preflight_reason_only_while_still_failing(self):
        retried = LOG.replace("== smoke train refused", "PASS  schedule: clear\npreflight: OK\n== smoke train started")
        self.write("artifacts/overnight-2026-11-09.log", retried)
        self.assertNotIn("reason", hive_status.summary(self.root, NOW)["summary"])

    def test_summary_from_newest_log(self):
        self.write("artifacts/overnight-2026-11-08.log", "== done 2026-11-08 06:00:00\n")
        self.write("artifacts/overnight-2026-11-09.log", LOG)
        self.write("artifacts/baseline/base_eval_8bit.json", json.dumps({"accuracy": 78.09}))
        doc = hive_status.summary(self.root, NOW)
        self.assertEqual(doc["written_at"], "2026-11-10T12:00:00Z")
        self.assertEqual((doc["app"], doc["schema"], doc["stale_after_minutes"]), ("local-trainer", 1, 1800))
        self.assertEqual(doc["summary"], {"stage": "Smoke eval", "night": "2026-11-09",
                                          "last": "smoke train refused or failed",
                                          "reason": "preflight: schedule: night-narration at Mon 23:00",
                                          "base_accuracy": 78.09})

    def test_no_logs_or_bad_eval(self):
        self.write("artifacts/baseline/base_eval_8bit.json", "not json")
        self.assertEqual(hive_status.summary(self.root, NOW)["summary"], {"stage": "Smoke eval"})

    def test_publish_hands_the_file_to_hivemind(self):
        seen = []

        def run(cmd, **kw):
            seen.append((cmd[:-1], json.loads(Path(cmd[-1]).read_text())))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        doc = hive_status.summary(self.root, NOW)
        self.assertTrue(hive_status.publish(doc, hivemind="hm", runner=run))
        self.assertEqual(seen[0], (["hm", "feed", "publish", "local-trainer"], doc))
        self.assertFalse(hive_status.publish(doc, hivemind="hm", runner=lambda *a, **k: (_ for _ in ()).throw(OSError())))

    def test_overnight_posts_status_on_every_exit(self):
        body = (Path(__file__).resolve().parents[1] / "scripts" / "overnight.sh").read_text()
        self.assertIn("trap '$py scripts/hive_status.py' EXIT", body)
        self.assertLess(body.index("exec >>"), body.index("trap '$py scripts/hive_status.py'"))


if __name__ == "__main__":
    unittest.main()

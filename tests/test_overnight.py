import plistlib
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "overnight.sh"
PLIST = ROOT / "launchd" / "com.noahdabney.local-trainer-night.plist"


def before_deadline(now, deadline="0630", arg=""):
    """Run the script's before_deadline function with a fixed clock."""
    body = SCRIPT.read_text()
    start = body.index("before_deadline() {")
    func = body[start:body.index("\n}\n", start) + 3].replace("$(date +%H%M)", now)
    cmd = f"deadline={deadline}\n{func}\nbefore_deadline {arg}"
    return subprocess.run(["/bin/zsh", "-c", cmd]).returncode == 0


class OvernightTest(unittest.TestCase):
    def test_script_parses(self):
        subprocess.run(["/bin/zsh", "-n", str(SCRIPT)], check=True)

    def test_smoke_train_waits_for_preflight(self):
        body = SCRIPT.read_text()
        self.assertLess(body.index("wait_preflight 30 $deadline"), body.index("scripts/run_train.py --iters 50"))

    def test_heavy_steps_run_through_heavy_guard(self):
        body = SCRIPT.read_text()
        for step in ("local-trainer-smoke-eval -- zsh scripts/gate.zsh $deadline 15 --max-swap-mb 20000 --min-free-pct 25 -- $py scripts/evaluate.py",
                     "local-trainer-full-eval -- zsh scripts/gate.zsh 0400 180 --max-swap-mb 20000 --min-free-pct 25 -- $py scripts/evaluate.py",
                     "local-trainer-smoke-train -- zsh scripts/gate.zsh $deadline 30 --max-swap-mb 8192 -- $py scripts/run_train.py"):
            self.assertIn(step, body)

    def test_heavy_runs_guard_or_falls_back(self):
        body = SCRIPT.read_text()
        start = body.index("heavy() {")
        func = body[start:body.index("\n}\n", start) + 3]
        script = func + '\nheavy n -- printf "%s|" "a b" c'
        with_guard = subprocess.run(["/bin/zsh", "-c", script], capture_output=True, text=True,
                                    env={"HEAVY_GUARD_BIN": "/bin/echo", "PATH": "/usr/bin:/bin"}).stdout
        self.assertEqual(with_guard.strip(), "n -- printf %s| a b c")
        without = subprocess.run(["/bin/zsh", "-c", script], capture_output=True, text=True,
                                 env={"HEAVY_GUARD_BIN": "/nonexistent", "PATH": "/usr/bin:/bin"}).stdout
        self.assertEqual(without, "a b|c|")

    def gate(self, now, preflight="true"):
        env = {"PATH": "/usr/bin:/bin", "GATE_NOW": now, "GATE_PREFLIGHT": preflight}
        return subprocess.run(["/bin/zsh", str(ROOT / "scripts" / "gate.zsh"), "0400", "180", "--min-free-pct", "25",
                               "--", "echo", "ran"], capture_output=True, text=True, env=env)

    def test_gate_runs_step_inside_window(self):
        r = self.gate("0359")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "ran"))

    def test_gate_closed_after_cutoff(self):
        r = self.gate("0412")
        self.assertEqual(r.returncode, 75)
        self.assertNotIn("ran", r.stdout.replace("cutoff", ""))

    def test_gate_closed_when_preflight_fails(self):
        r = self.gate("0100", preflight="false")
        self.assertEqual(r.returncode, 75)
        self.assertIn("preflight failed", r.stdout)

    def test_night_window(self):
        for now, ok in [("2259", False), ("2300", True), ("0100", True), ("0629", True), ("0630", False), ("1200", False)]:
            self.assertEqual(before_deadline(now), ok, now)

    def test_full_eval_must_start_by_0400(self):
        self.assertTrue(before_deadline("0359", arg="0400"))
        self.assertFalse(before_deadline("0400", arg="0400"))
        self.assertTrue(before_deadline("2330", arg="0400"))

    def test_eval_preflights_use_lower_memory_gate(self):
        body = SCRIPT.read_text()
        waits = [l for l in body.splitlines() if l.strip().startswith("wait_preflight ")]
        evals = [l for l in waits if "eval)" in l]
        self.assertEqual(len(evals), 2)
        for line in evals:
            self.assertIn("--min-free-pct 25", line)
        # the smoke train keeps the full training gate (swap <= 2 GB): no eval flags on its wait
        train = [l for l in waits if "smoke train" in l]
        self.assertEqual(len(train), 1)
        self.assertNotIn("--min-free-pct", train[0])

    def test_plist_runs_script_at_2315_via_zsh(self):
        with PLIST.open("rb") as f:
            plist = plistlib.load(f)
        self.assertEqual(plist["ProgramArguments"][0], "/bin/zsh")
        self.assertIn("scripts/overnight.sh", plist["ProgramArguments"][2])
        self.assertEqual(plist["StartCalendarInterval"], {"Hour": 23, "Minute": 15})


if __name__ == "__main__":
    unittest.main()

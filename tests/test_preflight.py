import datetime as dt
import plistlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import preflight as pf  # noqa: E402

# 2026-11-03 is a Tuesday.
TUE_2000 = dt.datetime(2026, 11, 3, 20, 0)


class ParseTest(unittest.TestCase):
    def test_memory(self):
        self.assertEqual(pf.parse_memory_free_pct("...\nSystem-wide memory free percentage: 28%\n"), 28)
        self.assertIsNone(pf.parse_memory_free_pct("garbage"))

    def test_swap(self):
        text = "vm.swapusage: total = 17408.00M  used = 16640.12M  free = 767.88M  (encrypted)"
        self.assertAlmostEqual(pf.parse_swap_used_mb(text), 16640.12)
        self.assertEqual(pf.parse_swap_used_mb("total = 2.00G  used = 1.50G  free = 0.50G"), 1536)
        self.assertIsNone(pf.parse_swap_used_mb(""))

    def test_ollama(self):
        header = "NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL\n"
        self.assertEqual(pf.ollama_loaded_models(header), [])
        loaded = header + "qwen3.5:4b  7f32  5.1 GB  100% GPU  4096  ollama  4 minutes from now\n"
        self.assertEqual(pf.ollama_loaded_models(loaded), ["qwen3.5:4b"])

    def test_heavy_processes(self):
        ps = "  101 /bin/zsh /x/night-narration.sh\n  102 /usr/bin/vim notes.md\n  103 bash ep/build.sh\n"
        self.assertEqual(len(pf.heavy_processes(ps)), 2)

    def test_running_jobs(self):
        text = ("PID\tStatus\tLabel\n2481\t0\tcom.noahdabney.night-narration\n"
                "-\t0\tcom.noahdabney.tiktok-evening\n99\t0\tcom.other.thing\n")
        self.assertEqual(pf.running_jobs(text), ["com.noahdabney.night-narration"])


class ScheduleTest(unittest.TestCase):
    def test_conflict_when_job_starts_during_run(self):
        schedules = {"night-narration": [{"Hour": 21, "Minute": 30}]}
        conflicts = pf.schedule_conflicts(schedules, TUE_2000, run_minutes=120, job_minutes=60)
        self.assertEqual(conflicts, [("night-narration", dt.datetime(2026, 11, 3, 21, 30))])

    def test_conflict_when_job_still_running_from_before(self):
        schedules = {"j": [{"Hour": 19, "Minute": 30}]}
        self.assertTrue(pf.schedule_conflicts(schedules, TUE_2000, 30, job_minutes=60))
        self.assertFalse(pf.schedule_conflicts(schedules, TUE_2000, 30, job_minutes=20))

    def test_finished_job_no_longer_conflicts(self):
        # 23:15 smoke train, night-narration started 23:00 and already exited.
        now = dt.datetime(2026, 11, 9, 23, 15)
        label = "com.noahdabney.night-narration"
        conflicts = [(label, dt.datetime(2026, 11, 9, 23, 0))]
        self.assertEqual(pf.drop_finished(conflicts, now, running_labels=[]), [])
        # Still running: keep it.
        self.assertEqual(pf.drop_finished(conflicts, now, running_labels=[label]), conflicts)
        # Starts later tonight: keep it, we can't know yet.
        later = [(label, dt.datetime(2026, 11, 9, 23, 40))]
        self.assertEqual(pf.drop_finished(later, now, running_labels=[]), later)

    def test_past_conflict_kept_when_launchctl_fails(self):
        from unittest import mock
        now = dt.datetime(2026, 11, 9, 23, 15)
        args = pf.argparse.Namespace(minutes=30, job_minutes=90, min_free_pct=0, max_swap_mb=1e9)
        sched = {"com.noahdabney.night-narration": [{"Hour": 23, "Minute": 0}]}
        for launchctl, blocked in ((None, True), ("", True), ("PID\tStatus\tLabel\n", False)):
            def fake_run(cmd, lc=launchctl):
                return lc if cmd[0] == "launchctl" else ""
            with mock.patch.object(pf, "_run", fake_run), \
                    mock.patch.object(pf, "load_schedules", lambda: sched):
                ok = dict((n, o) for n, o, _ in pf.run_checks(args, now=now))["schedule"]
            self.assertEqual(ok, not blocked, f"launchctl={launchctl!r}")

    def test_no_conflict_in_clear_window(self):
        schedules = {"night": [{"Hour": 23, "Minute": 0}], "tiktok": [{"Hour": 21, "Minute": 30}]}
        start = dt.datetime(2026, 11, 4, 0, 30)
        self.assertEqual(pf.schedule_conflicts(schedules, start, run_minutes=390, job_minutes=90), [])
        # A 23:00 job assumed to run 2 hours would still be going at 00:30.
        self.assertTrue(pf.schedule_conflicts(schedules, start, run_minutes=390, job_minutes=120))

    def test_conflict_across_midnight(self):
        schedules = {"night": [{"Hour": 0, "Minute": 15}]}
        start = dt.datetime(2026, 11, 3, 23, 50)
        self.assertTrue(pf.schedule_conflicts(schedules, start, run_minutes=60, job_minutes=30))

    def test_weekday_respected(self):
        sunday_job = {"selfeval": [{"Weekday": 0, "Hour": 21, "Minute": 0}]}
        self.assertEqual(pf.schedule_conflicts(sunday_job, TUE_2000, 120, 60), [])
        sunday = dt.datetime(2026, 11, 8, 20, 0)
        self.assertTrue(pf.schedule_conflicts(sunday_job, sunday, 120, 60))

    def test_schedule_entries_dict_or_list(self):
        self.assertEqual(pf.schedule_entries({"StartCalendarInterval": {"Hour": 1}}), [{"Hour": 1}])
        self.assertEqual(len(pf.schedule_entries({"StartCalendarInterval": [{"Hour": 1}, {"Hour": 2}]})), 2)
        self.assertEqual(pf.schedule_entries({}), [])

    def test_load_schedules_from_plists(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(Path(tmp, "a.job.plist"), "wb") as f:
                plistlib.dump({"Label": "a.job", "StartCalendarInterval": {"Hour": 23, "Minute": 0}}, f)
            got = pf.load_schedules(labels=("a.job", "missing.job"), agents_dir=tmp)
            self.assertEqual(got, {"a.job": [{"Hour": 23, "Minute": 0}]})


if __name__ == "__main__":
    unittest.main()

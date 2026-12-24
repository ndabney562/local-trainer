import contextlib
import datetime as dt
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_train as rt  # noqa: E402


def write_rows(path, n):
    row = json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]})
    Path(path).write_text("\n".join([row] * n) + ("\n" if n else ""), encoding="utf-8")


class ConfigTest(unittest.TestCase):
    def test_lora_config_keys_are_known_to_mlx_lm(self):
        from mlx_lm.lora import CONFIG_DEFAULTS, yaml_loader
        with open(ROOT / "configs" / "lora_config.yaml") as f:
            config = yaml.load(f, yaml_loader)
        self.assertEqual(rt.unknown_keys(config, CONFIG_DEFAULTS), [])
        self.assertTrue(config["mask_prompt"])
        self.assertTrue(config["grad_checkpoint"])
        self.assertLessEqual(config["batch_size"], 2)
        self.assertLessEqual(config["max_seq_length"], 1024)
        self.assertIsInstance(config["learning_rate"], float)

    def test_unknown_keys(self):
        self.assertEqual(rt.unknown_keys({"iters": 1, "steps_per_save": 2}, {"iters": 0}), ["steps_per_save"])

    def test_build_run_config_applies_overrides(self):
        cfg, applied = rt.build_run_config({"iters": 400, "batch_size": 2},
                                           {"iters": 50, "batch_size": None}, Path("/x/run"))
        self.assertEqual(cfg["iters"], 50)
        self.assertEqual(cfg["batch_size"], 2)
        self.assertEqual(applied, {"iters": 50})
        self.assertEqual(cfg["adapter_path"], "/x/run/adapters")


class TrainingLengthTest(unittest.TestCase):
    def test_one_pass_covers_every_row(self):
        self.assertEqual(rt.iters_for_epochs(5979, 1.0, 2), 2990)
        self.assertEqual(rt.iters_for_epochs(100, 0.5, 2), 25)
        self.assertEqual(rt.iters_for_epochs(1, 0.01, 2), 1)

    def test_preflight_window_grows_with_the_run(self):
        self.assertEqual(rt.preflight_minutes(50), 30)
        self.assertEqual(rt.preflight_minutes(2990), 419)

    def test_data_override_reaches_the_run_config(self):
        cfg, applied = rt.build_run_config({"data": "data"}, {"data": "data/rounds/round_0"}, Path("/x"))
        self.assertEqual((cfg["data"], applied), ("data/rounds/round_0", {"data": "data/rounds/round_0"}))

    def test_bad_lengths_refused(self):
        for flags in (["--epochs", "1", "--iters", "5"], ["--epochs", "0"], ["--epochs", "nan"], ["--iters", "0"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    rt.main(flags)


class RunDirTest(unittest.TestCase):
    def test_never_reuses_a_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = dt.datetime(2026, 11, 4, 0, 30)
            a = rt.make_run_dir(tmp, now)
            b = rt.make_run_dir(tmp, now)
            c = rt.make_run_dir(tmp, now)
            self.assertEqual(a.name, "2026-11-04-0030")
            self.assertEqual(b.name, "2026-11-04-0030-2")
            self.assertEqual(c.name, "2026-11-04-0030-3")


class CheckDataTest(unittest.TestCase):
    def test_minimums(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rows(Path(tmp, "train.jsonl"), 100)
            write_rows(Path(tmp, "valid.jsonl"), 10)
            write_rows(Path(tmp, "test.jsonl"), 10)
            counts, problems = rt.check_data(tmp)
            self.assertEqual(problems, [])
            self.assertEqual(counts, {"train": 100, "valid": 10, "test": 10})
            write_rows(Path(tmp, "train.jsonl"), 99)
            Path(tmp, "valid.jsonl").unlink()
            _, problems = rt.check_data(tmp)
            self.assertEqual(len(problems), 2)


class MetricsLoggerTest(unittest.TestCase):
    def test_logs_and_tracks_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = rt.MetricsLogger(Path(tmp, "m.jsonl"), 2048, lambda: 100.0)
            log.on_val_loss_report({"iteration": 0, "val_loss": 2.5})
            log.on_train_loss_report({"iteration": 10, "train_loss": 2.0, "peak_memory": 6.1})
            log.on_train_loss_report({"iteration": 20, "train_loss": 1.8, "peak_memory": 5.9})
            lines = [json.loads(x) for x in Path(tmp, "m.jsonl").read_text().splitlines()]
            self.assertEqual([x["type"] for x in lines], ["val", "train", "train"])
            self.assertEqual(lines[1]["swap_mb"], 100.0)
            self.assertEqual(log.peak_memory_gb, 6.1)
            self.assertEqual((log.last_train_loss, log.last_val_loss), (1.8, 2.5))

    def test_stops_when_swap_too_high(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = rt.MetricsLogger(Path(tmp, "m.jsonl"), 2048, lambda: 3000.0)
            with self.assertRaises(rt.SwapExceeded):
                log.on_train_loss_report({"iteration": 10, "train_loss": 2.0, "peak_memory": 6.0})
            self.assertTrue(Path(tmp, "m.jsonl").read_text())

    def test_high_idle_swap_alone_does_not_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = rt.MetricsLogger(Path(tmp, "m.jsonl"), 8192, lambda: 4600.0, 2048)
            log.on_train_loss_report({"iteration": 10, "train_loss": 2.0, "peak_memory": 6.0})
            self.assertEqual(log.start_swap, 4600.0)

    def test_stops_when_swap_grows_too_much(self):
        readings = iter([4000.0, 5000.0, 6100.0])
        with tempfile.TemporaryDirectory() as tmp:
            log = rt.MetricsLogger(Path(tmp, "m.jsonl"), 8192, lambda: next(readings), 2048)
            log.on_train_loss_report({"iteration": 10, "train_loss": 2.0, "peak_memory": 6.0})
            with self.assertRaises(rt.SwapExceeded):
                log.on_train_loss_report({"iteration": 20, "train_loss": 1.9, "peak_memory": 6.0})

    def test_unreadable_swap_does_not_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = rt.MetricsLogger(Path(tmp, "m.jsonl"), 2048, lambda: None)
            log.on_train_loss_report({"iteration": 10, "train_loss": 2.0, "peak_memory": 6.0})


if __name__ == "__main__":
    unittest.main()

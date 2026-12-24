#!/usr/bin/env python3
"""Run one LoRA training run with mlx_lm, in its own folder under artifacts/runs/.

1. Checks the splits (at least 100 train and 10 valid rows) and runs scripts/preflight.sh.
2. Makes artifacts/runs/<YYYY-MM-DD-HHMM>/ (never reuses an existing folder) holding
   config.yaml (with any command-line overrides applied), run_log.json, metrics.jsonl
   and adapters/.
3. Trains in-process through mlx_lm's train_model, logging train/val loss and peak
   memory at every report and stopping the run if swap goes above --max-swap-mb or grows
   more than --max-swap-growth-mb past what it was at the start (the Mac idles at 4-5 GB of
   old swap overnight, so the growth is what shows training is pushing memory out).
"""

import argparse
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preflight import parse_swap_used_mb  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MIN_TRAIN = 100
MIN_VALID = 10
MINUTES_PER_ITER = 0.14  # 50 iters took 5.5 min on 2026-11-12 (0.11 each), plus a margin
OVERRIDE_KEYS = ("model", "data", "iters", "batch_size", "max_seq_length", "num_layers", "learning_rate")


class SwapExceeded(RuntimeError):
    pass


def count_rows(path):
    if not Path(path).is_file():
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def check_data(data_dir):
    """Return (counts, problems). problems is empty when training may start."""
    counts = {name: count_rows(Path(data_dir, f"{name}.jsonl")) for name in ("train", "valid", "test")}
    problems = []
    if counts["train"] < MIN_TRAIN:
        problems.append(f"train has {counts['train']} rows, need {MIN_TRAIN}")
    if counts["valid"] < MIN_VALID:
        problems.append(f"valid has {counts['valid']} rows, need {MIN_VALID}")
    return counts, problems


def iters_for_epochs(train_rows, epochs, batch_size):
    return max(1, math.ceil(train_rows * epochs / batch_size))


def preflight_minutes(iters):
    """Expected run length, so preflight sees every scheduled job the run could meet."""
    return max(30, math.ceil(iters * MINUTES_PER_ITER))


def unknown_keys(config, known):
    return sorted(k for k in config if k not in known)


def make_run_dir(runs_dir, now):
    """artifacts/runs/<YYYY-MM-DD-HHMM>, with -2, -3... if that minute is taken."""
    base = Path(runs_dir, now.strftime("%Y-%m-%d-%H%M"))
    path, n = base, 2
    while path.exists():
        path = Path(f"{base}-{n}")
        n += 1
    path.mkdir(parents=True)
    return path


def build_run_config(config, overrides, run_dir):
    """Copy of config with overrides applied and adapter_path pointed at the run folder."""
    run_config = dict(config)
    applied = {k: v for k, v in overrides.items() if v is not None}
    run_config.update(applied)
    run_config["adapter_path"] = str(Path(run_dir, "adapters"))
    return run_config, applied


class MetricsLogger:
    """mlx_lm TrainingCallback-compatible: writes metrics.jsonl and enforces the swap limit."""

    def __init__(self, path, max_swap_mb, read_swap_mb, max_growth_mb=None):
        self.path = Path(path)
        self.max_swap_mb = max_swap_mb
        self.max_growth_mb = max_growth_mb
        self.read_swap_mb = read_swap_mb
        self.start_swap = read_swap_mb() if max_growth_mb is not None else None
        self.peak_memory_gb = 0.0
        self.last_train_loss = None
        self.last_val_loss = None
        self.max_swap_seen = 0.0

    def _write(self, record):
        swap = self.read_swap_mb()
        if swap is not None:
            record["swap_mb"] = round(swap, 1)
            self.max_swap_seen = max(self.max_swap_seen, swap)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if swap is not None and swap > self.max_swap_mb:
            raise SwapExceeded(f"swap {swap:.0f} MB > {self.max_swap_mb:.0f} MB at iteration {record.get('iteration')}")
        if swap is not None and self.start_swap is not None and swap - self.start_swap > self.max_growth_mb:
            raise SwapExceeded(f"swap grew {swap - self.start_swap:.0f} MB (from {self.start_swap:.0f}) > "
                               f"{self.max_growth_mb:.0f} MB at iteration {record.get('iteration')}")

    def on_train_loss_report(self, info):
        self.peak_memory_gb = max(self.peak_memory_gb, info.get("peak_memory", 0.0))
        self.last_train_loss = info.get("train_loss")
        self._write({"type": "train", **info})

    def on_val_loss_report(self, info):
        self.last_val_loss = info.get("val_loss")
        self._write({"type": "val", **info})


def read_swap_mb():
    out = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout
    return parse_swap_used_mb(out)


def train(run_config, logger):
    """Train with mlx_lm. lora.run() drops custom callbacks, so call train_model directly."""
    import types

    import numpy as np
    from mlx_lm import load
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.tuner.datasets import load_dataset

    args = dict(CONFIG_DEFAULTS)
    args.update(run_config)
    args = types.SimpleNamespace(**args)
    np.random.seed(args.seed)
    model, tokenizer = load(args.model)
    train_set, valid_set, _ = load_dataset(args, tokenizer)
    train_model(args, model, train_set, valid_set, logger)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/lora_config.yaml")
    parser.add_argument("--runs-dir", default="artifacts/runs")
    parser.add_argument("--max-swap-mb", type=float, default=8192, help="ceiling on total swap, also passed to preflight")
    parser.add_argument("--max-swap-growth-mb", type=float, default=2048,
                        help="stop if swap grows this much past its value at the start")
    parser.add_argument("--preflight-minutes", type=int,
                        help="expected run length for preflight (default: worked out from the iterations)")
    parser.add_argument("--epochs", type=float, help="passes over the training rows (default 1; not with --iters)")
    parser.add_argument("--dry-run", action="store_true", help="check data and preflight, make no run folder")
    for key in OVERRIDE_KEYS:
        kind = float if key == "learning_rate" else str if key in ("model", "data") else int
        parser.add_argument(f"--{key.replace('_', '-')}", dest=key, type=kind)
    args = parser.parse_args(argv)
    if args.epochs is not None and args.iters is not None:
        parser.error("give --epochs or --iters, not both")
    if args.epochs is not None and not (math.isfinite(args.epochs) and args.epochs > 0):
        parser.error("--epochs must be positive")
    if args.iters is not None and args.iters < 1:
        parser.error("--iters must be positive")

    from mlx_lm.lora import CONFIG_DEFAULTS, yaml_loader

    with open(args.config, encoding="utf-8") as f:
        config = yaml.load(f, yaml_loader)
    bad = unknown_keys(config, CONFIG_DEFAULTS)
    if bad:
        print(f"error: unknown mlx_lm config keys in {args.config}: {', '.join(bad)}", file=sys.stderr)
        return 1

    overrides = {k: getattr(args, k) for k in OVERRIDE_KEYS}
    data_dir = args.data or config.get("data", "data")
    counts, problems = check_data(data_dir)
    if problems:
        print("error: not enough data: " + "; ".join(problems), file=sys.stderr)
        return 1

    epochs = None
    if args.iters is None:
        epochs = args.epochs or 1.0
        batch_size = args.batch_size or config.get("batch_size", CONFIG_DEFAULTS["batch_size"])
        overrides["iters"] = iters_for_epochs(counts["train"], epochs, batch_size)
    minutes = args.preflight_minutes or preflight_minutes(overrides["iters"])

    preflight = subprocess.run(["bash", str(ROOT / "scripts" / "preflight.sh"),
                                "--minutes", str(minutes),
                                "--max-swap-mb", str(int(args.max_swap_mb))])
    if preflight.returncode != 0:
        print("error: preflight failed; not training", file=sys.stderr)
        return 1
    if args.dry_run:
        print(f"dry run OK: splits {counts}, {overrides['iters']} iterations, about {minutes} min")
        return 0

    started = dt.datetime.now()
    run_dir = make_run_dir(args.runs_dir, started)
    run_config, applied = build_run_config(config, overrides, run_dir)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(run_config, f, sort_keys=False)
    stats = Path(data_dir, "split_stats.json")
    if stats.is_file():
        shutil.copy(stats, run_dir / "split_stats.json")

    log = {"started": started.isoformat(timespec="seconds"), "config_source": args.config,
           "overrides": applied, "epochs": epochs, "split_counts": counts, "swap_limit_mb": args.max_swap_mb,
           "swap_growth_limit_mb": args.max_swap_growth_mb}
    logger = MetricsLogger(run_dir / "metrics.jsonl", args.max_swap_mb, read_swap_mb, args.max_swap_growth_mb)
    log["swap_start_mb"] = logger.start_swap
    t0 = time.time()
    try:
        train(run_config, logger)
        log["status"] = "finished"
    except SwapExceeded as exc:
        log["status"] = f"stopped: {exc}"
    except Exception as exc:  # out-of-memory and other failures still get a run log
        log["status"] = f"failed: {type(exc).__name__}: {exc}"
    log.update({
        "wall_minutes": round((time.time() - t0) / 60, 1),
        "peak_memory_gb": round(logger.peak_memory_gb, 2),
        "max_swap_seen_mb": round(logger.max_swap_seen, 1),
        "final_train_loss": logger.last_train_loss,
        "final_val_loss": logger.last_val_loss,
    })
    (run_dir / "run_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), **log}, indent=2))
    return 0 if log["status"] == "finished" else 1


if __name__ == "__main__":
    sys.exit(main())

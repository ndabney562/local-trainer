#!/usr/bin/env python3
"""Turn one round of self-generated answers into train.jsonl and valid.jsonl.

Rows are deduplicated and split by prompt (seed 42), so a question never lands on
both sides. Stops without writing anything if a question is also in a held-out
file, or if a held-out file is missing: training on test questions would make the
score meaningless. GSM8K's human solutions never go in here.
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_data import (MIN_TRAIN, MIN_VALID, SEED, dedupe, load_files,  # noqa: E402
                          prompt_key, write_jsonl)

HELD_OUT = ("data/valid.jsonl", "data/test.jsonl", "data/benchmarks/gsm8k_test.jsonl")


def build_round(source, output_dir, held_out, valid_fraction=0.05, seed=SEED):
    """Write the splits and return their stats. Raises ValueError when it must refuse."""
    if not 0 < valid_fraction < 1:
        raise ValueError("valid-fraction must be between 0 and 1")
    for path in (source, *held_out):
        if not Path(path).is_file():
            raise ValueError(f"file not found: {path}")
    rows, rejected = load_files([source])
    rows, duplicates = dedupe(rows)
    groups = {}
    for row in rows:
        groups.setdefault(prompt_key(row), []).append(row)
    for path in held_out:
        held_rows, bad = load_files([path])
        if bad or not held_rows:
            raise ValueError(f"held-out file is empty or damaged: {path}")
        shared = groups.keys() & {prompt_key(row) for row in held_rows}
        if shared:
            raise ValueError(f"{len(shared)} questions are also in {path}")

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_valid = round(len(keys) * valid_fraction)
    splits = {"valid": [row for key in keys[:n_valid] for row in groups[key]],
              "train": [row for key in keys[n_valid:] for row in groups[key]]}
    counts = {name: len(split) for name, split in splits.items()}
    if counts["train"] < MIN_TRAIN or counts["valid"] < MIN_VALID:
        raise ValueError(f"not enough rows: {counts}, need {MIN_TRAIN} train and {MIN_VALID} valid")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        write_jsonl(output_dir / f"{name}.jsonl", split)
    stats = {"source": str(source), "seed": seed, "counts": counts, "questions": len(keys),
             "duplicates_dropped": duplicates, "rejected": len(rejected)}
    (output_dir / "split_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--input", help="default: data/raw/self_improve/round_<N>.jsonl")
    parser.add_argument("--output-dir", help="default: data/rounds/round_<N>")
    parser.add_argument("--held-out", nargs="+", default=list(HELD_OUT), help="files whose questions must not appear")
    parser.add_argument("--valid-fraction", type=float, default=0.05)
    args = parser.parse_args(argv)
    try:
        stats = build_round(args.input or f"data/raw/self_improve/round_{args.round}.jsonl",
                            args.output_dir or f"data/rounds/round_{args.round}",
                            args.held_out, args.valid_fraction)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

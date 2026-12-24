#!/usr/bin/env python3
"""Validate, deduplicate and split chat-format JSONL into train/valid/test.

Reads every *.jsonl file under --input-dir (recursively). Each line must be
{"messages": [...]} with an optional leading system message, then alternating
user/assistant turns ending on assistant. Rows are deduplicated after
normalizing whitespace and case, then grouped by prompt so rows that share a
prompt always land in the same split (no prompt from test can appear in train).
Splits are about 80/10/10 with a fixed seed.
"""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

SEED = 42
MIN_TRAIN = 100
MIN_VALID = 10
SPLITS = ("train", "valid", "test")


def validate_row(row):
    """Return None if the row is valid, else a short reason string."""
    if not isinstance(row, dict):
        return "not an object"
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        return "missing or empty messages"
    for msg in messages:
        if not isinstance(msg, dict):
            return "message is not an object"
        if not isinstance(msg.get("content"), str) or not msg["content"].strip():
            return "empty content"
    roles = [msg.get("role") for msg in messages]
    if roles[0] == "system":
        roles = roles[1:]
    if not roles:
        return "no user/assistant turns"
    for i, role in enumerate(roles):
        expected = "user" if i % 2 == 0 else "assistant"
        if role != expected:
            return f"bad role order: expected {expected}, got {role}"
    if roles[-1] != "assistant":
        return "last message is not assistant"
    return None


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def _hash(parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


def row_key(row):
    """Hash of the whole conversation after normalizing whitespace and case."""
    return _hash([[m["role"], normalize(m["content"])] for m in row["messages"]])


def prompt_key(row):
    """Hash of everything except the final assistant answer."""
    return _hash([[m["role"], normalize(m["content"])] for m in row["messages"][:-1]])


def load_rows(input_dir):
    """Return (valid rows, rejections) from every *.jsonl file under input_dir."""
    return load_files(sorted(Path(input_dir).rglob("*.jsonl")))


def load_files(paths):
    """Return (valid rows, rejections). Rejections are (file:line, reason)."""
    rows, rejected = [], []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                where = f"{path}:{lineno}"
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    rejected.append((where, "invalid JSON"))
                    continue
                reason = validate_row(row)
                if reason:
                    rejected.append((where, reason))
                else:
                    rows.append({"messages": [{"role": m["role"], "content": m["content"]}
                                              for m in row["messages"]]})
    return rows, rejected


def dedupe(rows):
    """Drop exact duplicates after normalization. Returns (kept, dropped_count)."""
    seen, kept = set(), []
    for row in rows:
        key = row_key(row)
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept, len(rows) - len(kept)


def split_rows(rows, seed=SEED):
    """Split rows about 80/10/10, keeping rows with the same prompt together."""
    groups = {}
    for row in rows:
        groups.setdefault(prompt_key(row), []).append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    n = len(keys)
    n_valid = max(1, round(n * 0.1)) if n >= 3 else 0
    n_test = max(1, round(n * 0.1)) if n >= 3 else 0
    test_keys = keys[:n_test]
    valid_keys = keys[n_test:n_test + n_valid]
    train_keys = keys[n_test + n_valid:]

    def collect(ks):
        return [row for k in ks for row in groups[k]]

    return {"train": collect(train_keys), "valid": collect(valid_keys), "test": collect(test_keys)}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(input_dir, output_dir, seed=SEED):
    rows, rejected = load_rows(input_dir)
    rows, duplicates = dedupe(rows)
    splits = split_rows(rows, seed)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        write_jsonl(output_dir / f"{name}.jsonl", splits[name])

    counts = {name: len(splits[name]) for name in SPLITS}
    stats = {
        "seed": seed,
        "counts": counts,
        "duplicates_dropped": duplicates,
        "rejected": len(rejected),
        "rejected_reasons": _count_reasons(rejected),
        "ready_for_training": counts["train"] >= MIN_TRAIN and counts["valid"] >= MIN_VALID,
    }
    with open(output_dir / "split_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats, rejected


def _count_reasons(rejected):
    reasons = {}
    for _, reason in rejected:
        reasons[reason] = reasons.get(reason, 0) + 1
    return reasons


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", default="data/raw/gsm8k",
                        help="never data/raw itself: that would mix in self-generated rows (use build_round.py)")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    if not Path(args.input_dir).is_dir():
        print(f"error: input dir not found: {args.input_dir}", file=sys.stderr)
        return 1

    stats, rejected = prepare(args.input_dir, args.output_dir, args.seed)
    for where, reason in rejected[:20]:
        print(f"rejected {where}: {reason}", file=sys.stderr)
    if len(rejected) > 20:
        print(f"... and {len(rejected) - 20} more rejected rows", file=sys.stderr)
    print(json.dumps(stats, indent=2))
    if not stats["ready_for_training"]:
        print(f"warning: need at least {MIN_TRAIN} train and {MIN_VALID} valid rows before training",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

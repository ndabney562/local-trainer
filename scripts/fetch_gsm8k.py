#!/usr/bin/env python3
"""Download GSM8K (MIT license) and convert it to chat-format JSONL.

- GSM8K train  -> data/raw/gsm8k/train.jsonl (prepare_data.py splits it 80/10/10)
- GSM8K test   -> data/benchmarks/gsm8k_test.jsonl (the official benchmark; never trained on)

Each assistant answer is GSM8K's worked solution with the calculator
annotations (<<48/2=24>>) removed, ending in a line "Answer: <number>".
Train questions that also appear in the test set are dropped.
"""

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data"
FILES = ("train.jsonl", "test.jsonl")
PROMPT_SUFFIX = "\n\nSolve step by step. End with a line in the form 'Answer: <number>'."

_CALC = re.compile(r"<<[^>]*>>")
_FINAL = re.compile(r"\n?####\s*(.+?)\s*$")
_ANSWER_LINE = re.compile(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", re.IGNORECASE)


def normalize_number(text):
    """'1,000' -> '1000', '3.50' -> '3.5', '7.0' -> '7'. Returns None if not a number."""
    text = text.strip().replace(",", "").replace("$", "")
    try:
        value = float(text)
    except ValueError:
        return None
    if value == int(value):
        return str(int(value))
    return repr(value)


def extract_answer(text):
    """Return the normalized number from the last 'Answer: N' line, or None."""
    matches = _ANSWER_LINE.findall(text)
    return normalize_number(matches[-1]) if matches else None


def convert_row(row):
    """Turn one GSM8K row {question, answer} into a chat row. Returns None if malformed."""
    question = (row.get("question") or "").strip()
    answer = row.get("answer") or ""
    final = _FINAL.search(answer)
    if not question or not final:
        return None
    number = normalize_number(final.group(1))
    if number is None:
        return None
    reasoning = _CALC.sub("", answer[:final.start()]).strip()
    return {"messages": [
        {"role": "user", "content": question + PROMPT_SUFFIX},
        {"role": "assistant", "content": f"{reasoning}\nAnswer: {number}"},
    ]}


def _question_key(row):
    return re.sub(r"\s+", " ", row["messages"][0]["content"]).strip().lower()


def convert_file(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            converted = convert_row(json.loads(line))
            if converted is None:
                bad += 1
            else:
                rows.append(converted)
    return rows, bad


def download(dest_dir):
    """Download the GSM8K files into dest_dir. Returns {filename: sha256}."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in FILES:
        with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=60) as resp:
            data = resp.read()
        (dest_dir / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(source_dir, raw_dir, benchmark_path):
    train, bad_train = convert_file(Path(source_dir, "train.jsonl"))
    test, bad_test = convert_file(Path(source_dir, "test.jsonl"))
    test_keys = {_question_key(r) for r in test}
    clean_train = [r for r in train if _question_key(r) not in test_keys]
    write_jsonl(Path(raw_dir, "train.jsonl"), clean_train)
    write_jsonl(Path(benchmark_path), test)
    return {
        "train_rows": len(clean_train),
        "test_rows": len(test),
        "malformed": bad_train + bad_test,
        "train_dropped_as_in_test": len(train) - len(clean_train),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", help="use already-downloaded GSM8K files instead of downloading")
    parser.add_argument("--cache-dir", default="data/cache/gsm8k")
    parser.add_argument("--raw-dir", default="data/raw/gsm8k")
    parser.add_argument("--benchmark", default="data/benchmarks/gsm8k_test.jsonl")
    args = parser.parse_args(argv)

    hashes = None
    source_dir = args.source_dir
    if source_dir is None:
        hashes = download(args.cache_dir)
        source_dir = args.cache_dir
    for name in FILES:
        if not Path(source_dir, name).is_file():
            print(f"error: missing {Path(source_dir, name)}", file=sys.stderr)
            return 1

    stats = build(source_dir, args.raw_dir, args.benchmark)
    if hashes:
        stats["sha256"] = hashes
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

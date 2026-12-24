#!/usr/bin/env python3
"""Score a model (optionally with a LoRA adapter) on a chat-format test file.

For each row, the model sees every message except the last assistant one,
decodes greedily (temperature 0), and is scored by exact match of its final
'Answer: <number>' line against the gold assistant answer. Format checks count
empty outputs, outputs with no 'Answer:' line, and outputs cut off at
--max-tokens. Scoring is fully local; no output is sent anywhere.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_gsm8k import extract_answer  # noqa: E402


def load_rows(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def score_output(gold_text, output, finish_reason):
    gold = extract_answer(gold_text)
    pred = extract_answer(output)
    return {
        "gold": gold,
        "pred": pred,
        "correct": gold is not None and pred == gold,
        "empty": not output.strip(),
        "no_answer_line": pred is None,
        "hit_max_tokens": finish_reason == "length",
    }


def evaluate(rows, generate_fn=None, generate_batch_fn=None, batch_size=1):
    """Score rows. Returns (summary, per-row results).

    generate_fn(messages) -> (text, finish_reason), or generate_batch_fn(list of
    messages) -> a list of those pairs for up to batch_size rows at a time.
    """
    if generate_batch_fn is None:
        def generate_batch_fn(prompts):
            return [generate_fn(messages) for messages in prompts]
    results = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        outputs = generate_batch_fn([row["messages"][:-1] for row in batch])
        if len(outputs) != len(batch):
            raise ValueError("generator returned the wrong number of outputs")
        for i, (row, (output, finish_reason)) in enumerate(zip(batch, outputs), start):
            gold = row["messages"][-1]["content"]
            results.append({"index": i, **score_output(gold, output, finish_reason),
                            "finish_reason": finish_reason, "output": output})
    n = len(results)
    correct = sum(r["correct"] for r in results)
    summary = {
        "n": n,
        "correct": correct,
        "accuracy": round(100 * correct / n, 2) if n else 0.0,
        "format_failures": {key: sum(r[key] for r in results)
                            for key in ("empty", "no_answer_line", "hit_max_tokens")},
    }
    return summary, results


def make_mlx_generate(model_name, adapter_path, max_tokens):
    """Load the model once and return (generate_fn, peak_memory_fn)."""
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(model_name, adapter_path=adapter_path)
    sampler = make_sampler(temp=0.0)

    def generate_fn(messages):
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        text, finish_reason = "", None
        for response in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens, sampler=sampler):
            text += response.text
            finish_reason = response.finish_reason
        return text, finish_reason

    return generate_fn, lambda: round(mx.get_peak_memory() / 1e9, 2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter-path")
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, help="score only the first N rows (quick runs)")
    args = parser.parse_args(argv)

    rows = load_rows(args.test_file, args.limit)
    if not rows:
        print(f"error: no rows in {args.test_file}", file=sys.stderr)
        return 1

    start = time.time()
    generate_fn, peak_memory = make_mlx_generate(args.model, args.adapter_path, args.max_tokens)
    summary, results = evaluate(rows, generate_fn)
    report = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "test_file": args.test_file,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        **summary,
        "peak_memory_gb": peak_memory(),
        "seconds": round(time.time() - start, 1),
        "rows": results,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

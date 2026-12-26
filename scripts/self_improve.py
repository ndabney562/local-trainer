#!/usr/bin/env python3
"""Collect locally sampled, checker-verified GSM8K solutions for one round.

The injectable generator takes prompt messages and returns (text, finish_reason).
A batched generator can be used instead (see run_round). Output is appended and
flushed after each question group. Resume skips exact user-prompt hashes found in
that output; questions with no kept solution may be retried.
Questions the model solves only some of the time teach the most, so they keep more
answers (--keep-hard) than questions it always solves (--keep-per-question). Answers
are kept in sample order: preferring short ones would teach it to skip steps.
The sibling .stats.json describes this invocation only (pass rates are 0..1 and
measure checker acceptance before deduplication). Dry-run uses a fixed test stub,
never loads MLX, and should write to a temporary output rather than training data.
"""

import argparse
import hashlib
import itertools
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_gsm8k import extract_answer  # noqa: E402


_ANSWER_MARKER = re.compile(r"^\s*Answer:", re.IGNORECASE | re.MULTILINE)
_ANSWER_LINE = re.compile(r"Answer:\s*\$?-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)", re.IGNORECASE)
REJECTION_REASONS = (
    "length", "max_chars", "missing_answer", "multiple_answers",
    "invalid_answer_line", "trailing_text", "wrong_answer", "duplicate", "keep_limit",
)


def check_completion(gold, text, finish_reason, max_chars=2000):
    """Return one rejection reason, or None. gold is an extracted answer string."""
    if finish_reason == "length":
        return "length"
    if len(text) > max_chars:
        return "max_chars"
    markers = list(_ANSWER_MARKER.finditer(text))
    if not markers:
        return "missing_answer"
    if len(markers) != 1:
        return "multiple_answers"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    answer_lines = [i for i, line in enumerate(lines) if _ANSWER_MARKER.match(line)]
    answer_index = answer_lines[0]
    if not _ANSWER_LINE.fullmatch(lines[answer_index]):
        return "invalid_answer_line"
    if answer_index != len(lines) - 1:
        return "trailing_text"
    if gold is None or extract_answer(text) != gold:
        return "wrong_answer"
    return None


def select_completions(completions, limit=1):
    """Return (first `limit` unique texts in sample order, duplicate count, over-limit count)."""
    unique = {}
    for text in completions:
        unique.setdefault(" ".join(text.split()), text)
    texts = list(unique.values())
    return texts[:limit], len(completions) - len(texts), max(0, len(texts) - limit)


def drop_torn_tail(path):
    """Cut a half-written last line left by a disconnect, so resume can read the file."""
    data = Path(path).read_bytes()
    head, _, tail = data.rpartition(b"\n")
    if not tail.strip():
        return
    try:
        json.loads(tail)
    except ValueError:
        with open(path, "r+b") as f:
            f.truncate(len(head) + 1 if head else 0)


def prompt_hash(messages):
    """Hash the exact user prompt, preserving its whitespace and case."""
    prompt = next(m["content"] for m in messages if m["role"] == "user")
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def load_rows(path, start=0, limit=None):
    with open(path, encoding="utf-8") as source:
        nonempty = (line for line in source if line.strip())
        stop = None if limit is None else start + limit
        for line in itertools.islice(nonempty, start, stop):
            yield json.loads(line)


def make_mlx_generate(model_name, adapter_path=None, max_tokens=512,
                      temperature=0.7, top_p=0.95, seed=42):
    """Load once; all MLX imports and RNG setup stay inside this real backend."""
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(seed)
    model, tokenizer = load(model_name, adapter_path=adapter_path)
    sampler = make_sampler(temp=temperature, top_p=top_p)

    def generate_fn(messages):
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False)
        text, finish_reason = "", None
        for response in stream_generate(model, tokenizer, prompt,
                                        max_tokens=max_tokens, sampler=sampler):
            text += response.text
            finish_reason = response.finish_reason
        return text, finish_reason

    return generate_fn, lambda: round(mx.get_peak_memory() / 1e9, 2)


def dry_generate(messages):
    """Fixed plumbing-test output; deliberately independent of gold solutions."""
    return "Answer: 0", "stop"


def run_round(rows, generate_fn, output, k=4, keep_per_question=1,
              max_chars=2000, peak_memory_fn=None, metadata=None, keep_hard=3,
              generate_batch_fn=None, batch_size=1):
    """Append accepted chat rows and return per-invocation stats.

    generate_batch_fn(list of prompts, k) returns, per prompt, k (text, finish_reason)
    pairs, for up to batch_size questions at a time; without it generate_fn(prompt) is
    called k times per question. Each sample gets at most one rejection reason, including
    duplicate/keep-limit discards, so samples == kept_rows + sum(rejected.values()).
    Checkpoint stats after each group, using atomic replacement; an interrupted group is
    retried where it did not write a kept row. No gold answer is passed to a generator.
    """
    if min(k, keep_per_question, keep_hard, max_chars, batch_size) < 1:
        raise ValueError("k, keep_per_question, keep_hard, max_chars and batch_size must be positive")
    if generate_batch_fn is None:
        def generate_batch_fn(prompts, k):
            return [[generate_fn(prompt) for _ in range(k)] for prompt in prompts]
    started = time.monotonic()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    existing_rows = 0
    if output.exists():
        drop_torn_tail(output)
        for row in load_rows(output):
            seen.add(prompt_hash(row["messages"]))
            existing_rows += 1
    stats = dict(metadata or {})
    stats.update(questions=0, samples=0, kept_rows=0, skipped_questions=0,
                 existing_rows=existing_rows, pass_at_1=0.0, pass_at_k=0.0,
                 solved_all=0, solved_some=0, solved_none=0,
                 rejected={reason: 0 for reason in REJECTION_REASONS})
    first_passes = any_passes = 0
    stats_path = output.with_suffix(".stats.json")

    def checkpoint():
        n = stats["questions"]
        stats["pass_at_1"] = first_passes / n if n else 0.0
        stats["pass_at_k"] = any_passes / n if n else 0.0
        stats["seconds"] = round(time.monotonic() - started, 3)
        stats["peak_memory_gb"] = peak_memory_fn() if peak_memory_fn else None
        temporary = stats_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        temporary.replace(stats_path)

    # Read a missing final newline safely before appending to an existing JSONL.
    needs_newline = False
    if output.exists() and output.stat().st_size:
        with output.open("rb") as previous:
            previous.seek(-1, 2)
            needs_newline = previous.read(1) != b"\n"
    with output.open("a", encoding="utf-8") as destination:
        if needs_newline:
            destination.write("\n")

        def process(group):
            nonlocal first_passes, any_passes
            prompts = [row["messages"][:-1] for _, row in group]
            batch = generate_batch_fn(prompts, k)
            if len(batch) != len(group) or any(len(samples) != k for samples in batch):
                raise ValueError("generator returned the wrong number of samples")
            for (key, row), prompt, samples in zip(group, prompts, batch):
                gold = extract_answer(row["messages"][-1]["content"])
                correct = []
                for sample_index, (text, finish_reason) in enumerate(samples):
                    reason = check_completion(gold, text, finish_reason, max_chars)
                    stats["samples"] += 1
                    if reason:
                        stats["rejected"][reason] += 1
                    else:
                        correct.append(text)
                        first_passes += sample_index == 0
                any_passes += bool(correct)
                solved = "all" if len(correct) == k else "some" if correct else "none"
                stats[f"solved_{solved}"] += 1
                kept, duplicates, over_limit = select_completions(
                    correct, keep_hard if solved == "some" else keep_per_question)
                stats["rejected"]["duplicate"] += duplicates
                stats["rejected"]["keep_limit"] += over_limit
                for text in kept:
                    result = {"messages": prompt + [{"role": "assistant", "content": text}]}
                    destination.write(json.dumps(result, ensure_ascii=False) + "\n")
                if kept:
                    seen.add(key)
                stats["questions"] += 1
                stats["kept_rows"] += len(kept)
            destination.flush()
            checkpoint()

        group, pending = [], set()
        for row in rows:
            key = prompt_hash(row["messages"])
            if key in seen or key in pending:
                stats["skipped_questions"] += 1
                continue
            group.append((key, row))
            pending.add(key)
            if len(group) == batch_size:
                process(group)
                group, pending = [], set()
        if group:
            process(group)
    checkpoint()
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="data/train.jsonl")
    parser.add_argument("--output", help="default: data/raw/self_improve/round_<N>.jsonl")
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-8bit")
    parser.add_argument("--adapter-path")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0, help="zero-based input offset before --limit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-chars", type=int, default=2000)
    parser.add_argument("--keep-per-question", type=int, default=1,
                        help="answers kept when every sample was right")
    parser.add_argument("--keep-hard", type=int, default=3,
                        help="answers kept when only some samples were right")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if min(args.k, args.max_tokens, args.max_chars, args.keep_per_question, args.keep_hard) < 1:
        parser.error("k, max-tokens, max-chars, keep-per-question and keep-hard must be positive")
    if args.start < 0 or (args.limit is not None and args.limit < 0):
        parser.error("start and limit must be nonnegative")
    if not 0 <= args.temperature or not 0 < args.top_p <= 1:
        parser.error("temperature must be nonnegative and top-p must be in (0, 1]")
    output = args.output or f"data/raw/self_improve/round_{args.round}.jsonl"
    try:
        if args.dry_run:
            generate_fn, peak_memory_fn = dry_generate, None
        else:
            generate_fn, peak_memory_fn = make_mlx_generate(
                args.model, args.adapter_path, args.max_tokens,
                args.temperature, args.top_p, args.seed)
        stats = run_round(
            load_rows(args.input, args.start, args.limit), generate_fn, output,
            args.k, args.keep_per_question, args.max_chars, peak_memory_fn,
            metadata={**vars(args), "output": str(output)}, keep_hard=args.keep_hard)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

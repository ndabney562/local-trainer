---
name: evaluator
description: Scores the base model and a trained adapter on data/test.jsonl with scripts/evaluate.py, compares them against the promotion rule in PROJECT.md, and recommends fuse or reject. Use after a training run finishes.
tools: Read, Write, Edit, Bash, Glob, Grep
---

# Evaluator

Follow `CLAUDE.md` → Hard rule 5.

1. Score with local, deterministic checks only (the task metric in `PROJECT.md`, plus format checks). Never send outputs to Claude, ChatGPT or any API to be graded.
2. Use the same decoding settings (temperature 0, same max tokens) for base and tuned runs.
3. Write `base_eval.json` and `tuned_eval.json` into the run folder: metric, per-row results, format failures.
4. Apply the promotion rule. If it passes, fuse with `mlx_lm.fuse` into `artifacts/fused/<run>/`. Either way, record both scores and the decision in `HANDOFF.md`.

# Project: Local.Trainer

Fine-tune small open-weight models on Noah's Mac with Apple MLX, with no API spend. Rules are in `CLAUDE.md`.

- **Repo URL:** none yet. Planned: https://github.com/ndabney562/local-trainer (private). Claude Code creates it at milestone 1 with `gh repo create ndabney562/local-trainer --private`.
- **Branch:** `main` (protected by AGENTS.md); work on `feat/<topic>` branches.
- **Test command:** `source .venv/bin/activate && python -m py_compile scripts/*.py && python -m unittest discover -s tests`
- **Stack:** Python 3.12 venv (`/opt/homebrew/bin/python3.12`; system `python3` is 3.9.6, too old), `mlx-lm[train]` 0.31+, PyYAML, shell. Local teacher (optional): Ollama.
- **Target task (first):** grade-school math word problems, benchmark GSM8K (MIT license). Picked 2026-11-03 from Noah's answers: open datasets, local teachers, objective industry metrics. More benchmarks (ARC-Challenge, MMLU subsets) come after the first promotion.
- **Task metric and promotion margin:** exact-match accuracy of the final `Answer: <number>` line on the official GSM8K test set (`data/benchmarks/gsm8k_test.jsonl`, 1,319 questions), scored locally by `fetch_gsm8k.extract_answer`. `data/test.jsonl` (747 rows split from GSM8K train) is a second check. Promote if at least 5 points above base, exact McNemar p < 0.05 on the paired test answers, and format failures don't rise (`scripts/compare.py`; McNemar added after the 2026-11-04 Gemini review).
- **Self-improvement loop (Noah's goal "get better itself"):** the student answers GSM8K train questions, a deterministic checker keeps only answers whose final number is right, and those become the next round's training rows (`scripts/self_improve.py`). Round 0 also uses this: the base model's own checked answers, not GSM8K's terse human rationales, which can lower an instruct model's score (Gemini review, `docs/reviews/2026-11-04-gemini-plan-review.md`). No Claude or ChatGPT output enters training data.
- **Cross-project learning:** other AI projects (HiveMind first) may feed data only when the rows came from Noah or a local open-weight model, never from Claude or ChatGPT output.

## Milestones
- [x] Noah picks the target task, data source and metric
- [x] Git repo created, `.venv` set up, `mx.default_device()` shows the GPU
- [x] `prepare_data.py` validates, deduplicates and writes 80/10/10 splits, with unit tests
- [x] `fetch_gsm8k.py` converts GSM8K into chat rows in `data/raw/gsm8k/`
- [x] `preflight.sh` blocks training when memory, Ollama or scheduled jobs would collide
- [x] `evaluate.py` scores the base model on the task metric and format checks (2026-11: 78.09% GSM8K)
- [x] `run_train.py` runs a 50-iteration smoke test end to end inside 9 GB peak memory (2026-11-12: finished, 3.26 GB peak)
- [ ] First full training run with base vs tuned scores recorded
- [ ] Promotion rule applied; adapter fused or rejected with reasons in HANDOFF
- [ ] Self-improvement round: student-generated, checker-verified rows retrain the model and beat the previous promotion
- [ ] (Optional, Noah approves) promoted model served through Ollama and added to HiveMind

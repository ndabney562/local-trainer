# Handoff: Local.Trainer

- **Goal:** A local pipeline on Noah's Mac that curates a dataset, LoRA fine-tunes a 1B-4B MLX model, and promotes it only if it beats the base model on held-out tests, with no API spend. Long term: a self-improvement loop where the student's checker-verified answers become its next training data.
- **Done:** 2026-11-03: Noah answered the setup questions (open datasets + local Ollama teachers; objective benchmark metrics; cross-project learning where allowed). First target set to GSM8K, exact-match, promote at +5 points (see `PROJECT.md`). `.venv` built with Python 3.12.15 (system 3.9.6 too old), mlx-lm 0.32.2, `mx.default_device()` = `Device(gpu, 0)`. Private repo https://github.com/ndabney562/local-trainer created; `scripts/prepare_data.py` (validate, dedupe by normalized hash, prompt-grouped 80/10/10 split, seed 42, writes `split_stats.json`) with 15 unit tests, merged to `main` via PR #1 (75061af). `data/SOURCES.md` added. Same day: `scripts/fetch_gsm8k.py` (6 new tests) downloaded GSM8K: 7,473 train rows to `data/raw/gsm8k/`, 1,319 official test rows to `data/benchmarks/gsm8k_test.jsonl`. `prepare_data.py` split them 5,979 / 747 / 747, 0 rejected, 0 duplicates.
- **In progress:** nothing.
- **Next step (exact):** [Assigned: Claude Code] On a new branch `feat/preflight`, build `scripts/preflight.sh` per `CLAUDE.md` hard rule 2 (memory and swap, `ollama ps` empty, no content job due or running), with tests. Then `scripts/evaluate.py` on `feat/evaluate`: score base `mlx-community/Qwen2.5-3B-Instruct-4bit` on the GSM8K benchmark with `fetch_gsm8k.extract_answer`, temperature 0.
- **Blockers:** none.
- **Last test result:** 2026-11-03, `python -m py_compile scripts/*.py && python -m unittest discover -s tests`: 21 tests OK.
- **Last commit hash:** 72f83f4 (`main`, merge of PR #2 GSM8K fetcher).
- **Model + timestamp:** Claude Opus 5.5 (Claude Code), 2026-11-03.

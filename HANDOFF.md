# Handoff: Local.Trainer

- **Goal:** A local pipeline on Noah's Mac that curates a dataset, LoRA fine-tunes a 1B-4B MLX model, and promotes it only if it beats the base model on held-out tests, with no API spend.
- **Done:** 2026-11-04: project folder scaffolded from Noah's draft (`docs/original-draft.md`). Wrote `CLAUDE.md` (fixed: terms-safe data sources, memory preflight against Ollama and launchd content jobs, valid mlx-lm config keys, no sudo), `PROJECT.md`, this file, `configs/lora_config.yaml`, three subagent stubs, `.gitignore`. No scripts yet; no git repo yet.
- **In progress:** nothing.
- **Next step (exact):** [Assigned: Claude Code] Once Noah answers the target-task question below, run the Setup block in `CLAUDE.md`, create the repo per `PROJECT.md`, then build `scripts/prepare_data.py` with unit tests in `tests/` on branch `feat/data-prep`.
- **Blockers:** Noah to decide: (1) what the model should learn to do, (2) where the training rows come from (his own data, an open dataset, or a local Ollama teacher), (3) the metric that decides promotion.
- **Last test result:** none (no code yet).
- **Last commit hash:** none (not a repo yet).
- **Model + timestamp:** Claude Opus 5.5 (claude.ai cloud session), 2026-11-04.

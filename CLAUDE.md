# Local.Trainer: fine-tune small open-weight models on this Mac

Curate a dataset, LoRA fine-tune a 1B-4B open-weight model with Apple MLX, and promote the adapter only if it beats the base model on held-out tests. Runs entirely on Noah's MacBook Pro (M1 Pro, 16 GB unified memory).

## Read first
1. `~/agent-rules/AGENTS.md`: universal rules (branches, tests before push, HANDOFF, numbered replies). They win over this file.
2. `PROJECT.md` (repo, test command, milestones) and `HANDOFF.md` (the `Next step (exact)` line is the live task).
3. `~/Desktop/AI.Stuff/STYLE.md` before writing any doc here.
4. `~/AI.Stuff/System/Claude.Setup/SHORTLIST.md` for skills and connectors.

## Hard rules

### 1. Where training data comes from
- Never use Claude (app, `claude -p`, Claude Code subagents) or ChatGPT/Codex to **write training rows** or to grade outputs that become training data. Anthropic's consumer terms forbid using the services "to develop or train any artificial intelligence or machine learning algorithms or models", and OpenAI's terms have a similar clause.
- Claude Code may write and fix the **code**: scripts, validators, configs, docs. That is ordinary coding help.
- Allowed data sources, in order of preference:
  1. Data Noah writes or already owns (his notes, his own docs, his past outputs).
  2. Open datasets whose license allows fine-tuning (record the license in `data/SOURCES.md`).
  3. Local open-weight teachers through Ollama (`ollama run <model>`), whose licenses allow it.
  4. Deterministic generators (templates, parsers, programmatic transforms).
- No billable API calls anywhere (`api.anthropic.com`, `api.openai.com`, paid Hermes/Nous). No API keys in this repo.

### 2. Memory safety (16 GB unified, about 10-11 GB usable)
- Student models: 1B-4B parameters, 8-bit MLX builds from `mlx-community` (default `mlx-community/Qwen2.5-3B-Instruct-8bit`).
- `batch_size: 2`, `max_seq_length: 1024`, `grad_checkpoint: true`. Raise them only after a run shows peak memory under 9 GB.
- Before every training run, `scripts/preflight.sh` must pass. It checks:
  - free memory and swap (`memory_pressure`, `sysctl vm.swapusage`);
  - Ollama has no model loaded (`ollama ps` empty; free it with `ollama stop <model>`);
  - no other heavy job is running or due within the run's expected time: `night-narration` (23:00), `tiktok-evening` (21:30), `hivemind-selfeval` (Sun 10:00), any `episode.sh`/`build.sh` process. `preflight.py` reads the times from the launchd plists.
- Default training window: 00:30-07:00 or whenever Noah says so. Never during a scheduled content job.
- Watch memory during the run with `vm_stat` and MLX's peak-memory report in the training log. Do not use `sudo` (it needs a password and will hang).

### 3. Dataset invariants
- `scripts/prepare_data.py` always writes all three splits, about 80/10/10: `data/train.jsonl`, `data/valid.jsonl`, `data/test.jsonl`. `mlx_lm.lora` fails without `valid.jsonl`.
- One JSON object per line, chat format only:
  `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`
  A leading `system` message is allowed.
- Deduplicate before splitting, and never let a near-duplicate of a test row sit in train (normalize whitespace and case, then hash).
- Fixed seed (42) so splits are reproducible. Record row counts per split in the run log.
- Train on `data/rounds/round_<N>/` (built by `build_round.py`), never on `data/train.jsonl`: that file holds GSM8K's human solutions and is only the source of questions.
- Minimum before training: 100 train rows and 10 valid rows. Fewer means collect more data, not train anyway.

### 4. Training
- Always mask the prompt (`mask_prompt: true`) so loss counts only assistant tokens.
- Config lives in `configs/lora_config.yaml`. Command-line flags override it; record any override in the run log.
- One run = one folder `artifacts/runs/<YYYY-MM-DD-HHMM>/` holding the config copy, the training log, the adapter and the eval JSONs. Never overwrite an older run.

### 5. Promotion
- Promote an adapter only if, on `data/test.jsonl`:
  - the task metric in `PROJECT.md` beats the base model by the margin set there, and
  - no regression on the format checks (valid JSON or code where expected, no empty answers, no runaway length).
- Promotion = fuse with `mlx_lm.fuse`, save to `artifacts/fused/<run>/`, and write the decision and both scores in `HANDOFF.md`.
- Hooking a promoted model into HiveMind's Ollama tier is a separate task that Noah approves first.

## Commands

### Setup (once)
```bash
cd ~/AI.Stuff/System/Local.Trainer
python3 --version                      # want 3.10+; if older, install one with: brew install python@3.12
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install "mlx-lm[train]" pyyaml
python -c "import mlx.core as mx; print(mx.default_device())"   # expect Device(gpu, 0)
```

### Run
```bash
source .venv/bin/activate
python scripts/prepare_data.py --input-dir data/raw/gsm8k --output-dir data
bash scripts/preflight.sh
python scripts/evaluate.py --model mlx-community/Qwen2.5-3B-Instruct-8bit --test-file data/test.jsonl --output artifacts/runs/<run>/base_eval.json
python scripts/self_improve.py --round 0                             # the model's own checked answers (about a day on the Mac)
python scripts/build_round.py --round 0                              # splits them; refuses held-out questions
python scripts/run_train.py --data data/rounds/round_0               # one full pass; wraps mlx_lm.lora, makes the run folder
python scripts/evaluate.py --model mlx-community/Qwen2.5-3B-Instruct-8bit --adapter-path artifacts/runs/<run>/adapters --test-file data/test.jsonl --output artifacts/runs/<run>/tuned_eval.json
mlx_lm.fuse --model mlx-community/Qwen2.5-3B-Instruct-8bit --adapter-path artifacts/runs/<run>/adapters --save-path artifacts/fused/<run>
```

### Run round 0 on a free cloud GPU
Open `notebooks/gsm8k_lora_cloud.ipynb` in Colab or Kaggle. It runs `scripts/cloud_run.py`, which resumes after a disconnect. A cloud "promote" is provisional until the 8-bit MLX model is scored on the Mac.

### Test
```bash
python -m py_compile scripts/*.py && python -m unittest discover -s tests
```

## How to act
- After writing or changing any script, run the test command above. Add a unit test for each validator rule.
- If training runs out of memory or swap climbs more than 2 GB above its value at the start (or above 8 GB in total): stop the run, then in this order lower `max_seq_length` to 512, then `batch_size` to 1, then `num_layers` to 8, then switch to a 1.5B model. Change one thing per retry, log it, and stop after 3 failed retries and write it up in `HANDOFF.md`.
- Don't download a model over 3 GB without saying so first (disk and time).
- Subagents in `.claude/agents/` split the work: `data-curator`, `trainer`, `evaluator`. Each one writes code and runs local tools only; none of them writes training rows itself.

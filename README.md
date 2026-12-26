<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/banners/local-trainer-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/banners/local-trainer-light.svg">
  <img alt="Local Trainer" src="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/banners/local-trainer-dark.svg" width="100%">
</picture>

<br/>

<p><a href="#what-this-is">What This Is</a> · <a href="#how-it-works">How It Works</a> · <a href="#for-developers">For Developers</a> · <a href="https://github.com/ndabney562">← Noah Dabney</a></p>

</div>

## What This Is

**Local Trainer** lets you train smaller, smarter AI models right on your own Mac—completely free, with zero cloud bills.

- **100% private & free:** Runs on your Mac's Apple Silicon chip with no paid API keys.
- **Protects your Mac:** Automatically checks memory and swap before starting so your computer stays responsive.
- **Only keeps real improvements:** Tests the trained AI against the original and keeps it only if it genuinely scores better.

## How It Works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/diagrams/local-trainer-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/diagrams/local-trainer-light.svg">
  <img alt="How Local Trainer works" src="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/diagrams/local-trainer-dark.svg" width="100%">
</picture>


<a id="for-developers"></a>
<details>
<summary><b>For Developers — Technical Architecture, Setup &amp; Tests</b></summary>

<br/>

## Overview

`Local.Trainer` curates chat-format datasets, enforces memory and schedule preflight gates, runs LoRA fine-tuning via `mlx_lm`, and promotes an adapter only when it beats the base model by at least 5 percentage points on GSM8K (`exact McNemar p < 0.05`) without increasing format failures.

## Pipeline

## Quick start

The preflight check also needs the author's private `agent-rules` repository, so it stops on any other machine.

```bash
git clone https://github.com/ndabney562/local-trainer.git && cd local-trainer
source .venv/bin/activate
python scripts/prepare_data.py --input-dir data/raw/gsm8k --output-dir data
bash scripts/preflight.sh
python scripts/self_improve.py --round 0
python scripts/build_round.py --round 0
python scripts/run_train.py --data data/rounds/round_0
python scripts/evaluate.py --model mlx-community/Qwen2.5-3B-Instruct-8bit --adapter-path artifacts/runs/<run>/adapters --test-file data/test.jsonl --output artifacts/runs/<run>/tuned_eval.json
```

## Testing

```bash
source .venv/bin/activate && python -m py_compile scripts/*.py && python -m unittest discover -s tests
```

## Structure

- `scripts/fetch_gsm8k.py`, `scripts/prepare_data.py` — Download GSM8K (`7,473` train, `1,319` test) and build deduplicated, prompt-grouped `80/10/10` splits (seed `42`)
- `scripts/preflight.py`, `scripts/preflight.sh`, `scripts/gate.zsh` — Memory (`>= 50%` free), swap (`<= 2 GB` / `<= 8 GB` train), Ollama, and launchd collision checks via `heavy_checks.py`
- `scripts/run_train.py`, `configs/lora_config.yaml` — In-process `mlx_lm.lora.train_model` runner with `swap_start_mb` growth abort and per-run `artifacts/runs/<YYYY-MM-DD-HHMM>/` isolation
- `scripts/evaluate.py`, `scripts/compare.py` — Greedy decoding, `Answer: <number>` extraction, format checks, and McNemar promotion gate
- `scripts/self_improve.py`, `scripts/hive_status.py`, `scripts/overnight.sh` — Checker-verified self-improvement sampler, Hive feed publisher, and launchd overnight runner (`launchd/com.noahdabney.local-trainer-night.plist`)
- `scripts/build_round.py` — Splits a round's checked answers by question and refuses any held-out question
- `scripts/cloud_run.py`, `notebooks/gsm8k_lora_cloud.ipynb` — The whole first round on a free Colab or Kaggle GPU, resuming after a disconnect
- `tests/` — Unit test suites (`test_build_round.py`, `test_cloud_run.py`, `test_compare.py`, `test_evaluate.py`, `test_fetch_gsm8k.py`, `test_hive_status.py`, `test_overnight.py`, `test_preflight.py`, `test_prepare_data.py`, `test_run_train.py`, `test_self_improve.py`)

</details>

## Connected Projects

- **Auto AI Gen** — AI coding assistant that writes and checks code safely · [About](https://github.com/ndabney562/auto-ai-gen)
- **Weekly Cleanup** — weekly Mac backup and clutter check-up · [About](https://github.com/ndabney562/weekly-cleanup)
- **HiveMind (Phone App)** — Ask Apple, Claude & ChatGPT from one iPhone screen · [**Try it**](https://ndabney562.github.io/hivemind-app/) · [About](https://github.com/ndabney562/hivemind-app)

<br/>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/dividers/rule-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/dividers/rule-light.svg">
  <img alt="" src="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/dividers/rule-dark.svg" width="100%">
</picture>

<sub><a href="https://github.com/ndabney562">Noah Dabney (@ndabney562)</a> · Brooklyn, NY</sub>

</div>

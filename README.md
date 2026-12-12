<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/banners/local-trainer-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/banners/local-trainer-light.svg">
  <img alt="Local Trainer" src="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/banners/local-trainer-dark.svg" width="100%">
</picture>

<br/>

<p><code>Python · Apple MLX · Zero-Cost Fine-Tuning</code> · <a href="#connected-projects">Connected Projects</a> · <a href="https://github.com/ndabney562">← Noah Dabney</a></p>

</div>

> [!TIP]
> **TL;DR:** Zero-cost Apple MLX LoRA fine-tuning pipeline on Mac that only promotes an adapter when it beats the base model by +5 pts on GSM8K (`McNemar p < 0.05`).

<br/>

## Overview

`Local.Trainer` curates chat-format datasets, enforces memory and schedule preflight gates, runs LoRA fine-tuning via `mlx_lm`, and promotes an adapter only when it beats the base model by at least 5 percentage points on GSM8K (`exact McNemar p < 0.05`) without increasing format failures.

## Pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/diagrams/local-trainer-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/diagrams/local-trainer-light.svg">
  <img alt="local-trainer workflow diagram" src="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/diagrams/local-trainer-dark.svg" width="100%">
</picture>

## Quick start

```bash
git clone https://github.com/ndabney562/local-trainer.git && cd local-trainer
source .venv/bin/activate
python scripts/prepare_data.py --input-dir data/raw --output-dir data
bash scripts/preflight.sh
python scripts/run_train.py --config configs/lora_config.yaml
python scripts/evaluate.py --model mlx-community/Qwen2.5-3B-Instruct-4bit --adapter-path artifacts/runs/<run>/adapters --test-file data/test.jsonl --output artifacts/runs/<run>/tuned_eval.json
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
- `tests/` — Unit test suites (`test_compare.py`, `test_evaluate.py`, `test_fetch_gsm8k.py`, `test_hive_status.py`, `test_overnight.py`, `test_preflight.py`, `test_prepare_data.py`, `test_run_train.py`, `test_self_improve.py`)

<br/>

## Connected Projects

- **Auto AI Gen** — Multi-model autonomous AI engineering control plane · [Repository](https://github.com/ndabney562/auto-ai-gen)
- **Weekly Cleanup** — Weekly Mac backup & secret check-up utility · [Repository](https://github.com/ndabney562/weekly-cleanup)
- **Colorfigures** — Scientific figure styling & palette validator · [Repository](https://github.com/ndabney562/colorfigures)
- **HiveMind (Phone App)** — Phone-first PWA & Apple Shortcuts AI router · [**Live**](https://ndabney562.github.io/hivemind-app/) · [Repository](https://github.com/ndabney562/hivemind-app)

<br/>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/dividers/rule-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/dividers/rule-light.svg">
  <img alt="" src="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/dividers/rule-dark.svg" width="100%">
</picture>

<sub>Part of <a href="https://github.com/ndabney562">Noah Dabney (@ndabney562)</a> · Editorial Engineering Studio</sub>

</div>

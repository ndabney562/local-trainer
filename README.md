# Local.Trainer

Local Apple MLX pipeline for LoRA fine-tuning 1B–4B open-weight models on a 16 GB Mac with zero API spend.

![Python](https://img.shields.io/badge/Python-3.12-0284C7?style=flat-square&labelColor=0F172A)
![Framework](https://img.shields.io/badge/MLX-mlx--lm_0.32%2B-0284C7?style=flat-square&labelColor=0F172A)
![Benchmark](https://img.shields.io/badge/GSM8K_base-78.09%25-0284C7?style=flat-square&labelColor=0F172A)
![Hardware](https://img.shields.io/badge/Apple_Silicon-16_GB_Unified-0284C7?style=flat-square&labelColor=0F172A)

## Overview

`Local.Trainer` curates chat-format datasets, enforces memory and schedule preflight gates, runs LoRA fine-tuning via `mlx_lm`, and promotes an adapter only when it beats the base model by at least 5 percentage points on GSM8K (`exact McNemar p < 0.05`) without increasing format failures.

## Pipeline

```mermaid
flowchart LR
  Fetch["fetch_gsm8k.py (GSM8K rows)"] --> Prep["prepare_data.py (80/10/10 split)"]
  Prep --> Gate["preflight.sh + gate.zsh (RAM & swap guard)"]
  Gate --> Train["run_train.py (mlx_lm LoRA)"]
  Train --> Eval["evaluate.py (Exact-match & format)"]
  Eval --> Compare["compare.py (McNemar p < 0.05)"]
  Compare -->|"Promote (+5 pts)"| Self["self_improve.py (Round N data)"]
```

## Quick start

```bash
cd ~/AI.Stuff/System/Local.Trainer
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

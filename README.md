<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/families/ai-systems-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/families/ai-systems-light.svg">
  <img alt="Local Trainer" src="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/families/ai-systems-dark.svg" width="100%">
</picture>

<h2>Local Trainer</h2>
<p><b>Apple MLX fine-tuning pipelines for small open-weight models on Mac with zero API cost</b></p>
<p><code>Python · Apple MLX · Zero-Cost Fine-Tuning</code> · <a href="#connected-projects">Connected Projects</a> · <a href="https://github.com/ndabney562">← Noah Dabney</a></p>

</div>

<br/>

<br/>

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

<br/>

## Connected Projects

<table width="100%">
  <tr>
    <td width="50%" valign="top"><b>Local Video Lab</b><br/><sub>Local Mac open-weight video generation lab</sub><br/><a href="https://github.com/ndabney562/local-video-lab">Repository</a></td>
    <td width="50%" valign="top"><b>HiveMind</b><br/><sub>Local multi-AI router using Ollama & MLX</sub><br/><a href="https://github.com/ndabney562/hivemind">Repository</a></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><b>Budget</b><br/><sub>Cost ledgers tracking $0 local inference</sub><br/><a href="https://github.com/ndabney562/budget">Repository</a></td>
    <td width="50%"></td>
  </tr>
</table>

<br/>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/dividers/rule-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/dividers/rule-light.svg">
  <img alt="" src="https://raw.githubusercontent.com/ndabney562/ndabney562/main/assets/dividers/rule-dark.svg" width="100%">
</picture>

<sub>Part of <a href="https://github.com/ndabney562">Noah Dabney (@ndabney562)</a> · Editorial Engineering Studio</sub>

</div>

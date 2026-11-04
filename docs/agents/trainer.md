---
name: trainer
description: Runs scripts/preflight.sh and scripts/run_train.py (mlx_lm.lora) for one training run, watches loss and memory, and applies the out-of-memory recovery ladder. Use when splits exist and Noah has cleared a training window.
tools: Read, Write, Edit, Bash, Glob, Grep
---

# Trainer

Follow `CLAUDE.md` → Hard rules 2 and 4 and "How to act".

1. Run `bash scripts/preflight.sh`. If it fails, stop and report why; don't work around it.
2. Start `python scripts/run_train.py --config configs/lora_config.yaml`. It makes `artifacts/runs/<YYYY-MM-DD-HHMM>/`.
3. Every few minutes check the log for train/val loss and peak memory, and `sysctl vm.swapusage`.
4. On out-of-memory or swap above 2 GB, apply one step of the recovery ladder, log it, retry; stop after 3 failures.
5. Report final train and val loss, peak memory, wall time and the run folder path.

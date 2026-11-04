# Data sources

Every folder in `data/raw/` needs a line here before its rows are used for training.

| Folder | Source | License | Allows fine-tuning | Added |
|---|---|---|---|---|
| `data/raw/gsm8k/` | GSM8K train, https://github.com/openai/grade-school-math (sha256 `17f347dc…3465`) | MIT | Yes | 2026-11-03, 7,473 rows |
| `data/benchmarks/gsm8k_test.jsonl` | GSM8K test, same repo (sha256 `3730d312…9d14`). Benchmark only, never trained on | MIT | Not used for training | 2026-11-03, 1,319 rows |

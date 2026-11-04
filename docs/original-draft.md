Save the following content directly as CLAUDE.md in your project's root directory.

Claude Code automatically parses this file on startup to understand the repository structure, environment constraints, and project rules.

# CLAUDE.md — Autonomous Local Model Trainer

This project builds an autonomous agent system that runs locally on macOS (Apple Silicon M1 Pro, 16 GB unified RAM) to curate datasets, fine-tune open-weight models via Apple MLX, and evaluate checkpoints without cloud API token spend.

---

## 1. Architectural Guardrails & Rules

1. **Zero-API-Cost Execution:** 
   - Never write Python scripts that make billable API calls to `api.anthropic.com` or `api.openai.com`.
   - Claude Code handles the orchestration directly through active subscription sessions. Synthetic dataset creation and evaluation scripts must execute either via headless CLI tools (`claude -p`, `codex exec`) or via local deterministic validators (Python AST/schema parsers).
2. **Unified Memory Safety (16 GB Cap):**
   - Usable VRAM is ~10–11 GB. Never run heavy background processes while training.
   - Target student models are strictly **1B to 3B parameters** (e.g., `mlx-community/Llama-3.2-3B-Instruct-4bit` or `mlx-community/Qwen2.5-3B-Instruct-4bit`).
   - LoRA batch size must stay at `2` with `max_seq_length` clamped at `1024` to prevent macOS swap thrashing.
3. **Dataset Invariant:**
   - `mlx_lm.lora` will crash if `valid.jsonl` is missing. Every data generation run must emit an 80/10/10 split:
     * `data/train.jsonl`
     * `data/valid.jsonl`
     * `data/test.jsonl`
   - Every row must adhere to the standard chat message format:
     `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`
4. **Prompt Masking:**
   - Always run training with prompt masking enabled (`mask_prompt: true` in config or `--mask-prompt` CLI) so gradients are computed only on assistant completions.

---

## 2. Directory Layout

```text
.
├── CLAUDE.md                 # System instructions and operational rules
├── .claude/
│   └── agents/               # Claude Code subagents
│       ├── data-curator.md   # Generates & validates JSONL splits
│       ├── trainer.md        # Runs MLX-LM fine-tuning & checks loss
│       └── evaluator.md      # Runs benchmark tests & loss comparisons
├── configs/
│   └── lora_config.yaml      # MLX LoRA hyperparameters
├── scripts/
│   ├── prepare_data.py       # Validates syntax, deduplicates, and splits data
│   ├── run_train.py          # Wrapper executing mlx_lm.lora with checks
│   ├── evaluate.py           # Benchmark harness comparing base vs. adapter
│   └── fuse_model.py         # Merges adapter into standalone checkpoint
├── data/                     # train.jsonl, valid.jsonl, test.jsonl
└── artifacts/                # Exported LoRA weights & benchmark JSONs


3. Environment & Setup Commands

⚬ Python Virtual Environment:
  python3 -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install mlx-lm datasets pyyaml
  
⚬ Verify MLX Apple Silicon Access:
  python3 -c "import mlx.core as mx; print('MLX Metal device:', mx.default_device())"
  

4. Standard Operational Workflows

A. Data Preparation & Validation

Before launching any training run, run the data validator:

python scripts/prepare_data.py --input-dir ./data/raw --output-dir ./data


Verify that data/train.jsonl and data/valid.jsonl exist and contain non-zero valid JSON lines.

B. Baseline Evaluation

Record the performance of the un-adapted base model:

python scripts/evaluate.py --model mlx-community/Qwen2.5-3B-Instruct-4bit --test-file data/test.jsonl --output artifacts/base_eval.json


C. LoRA Fine-Tuning

Execute native Apple Silicon training:

mlx_lm.lora --config configs/lora_config.yaml


D. Checkpoint Evaluation & Promotion

1. Test the newly produced adapter:
   python scripts/evaluate.py \
     --model mlx-community/Qwen2.5-3B-Instruct-4bit \
     --adapter-path artifacts/adapters \
     --test-file data/test.jsonl \
     --output artifacts/tuned_eval.json
   
2. If post-training accuracy exceeds baseline without syntax regression, fuse the weights:
   python scripts/fuse_model.py \
     --model mlx-community/Qwen2.5-3B-Instruct-4bit \
     --adapter-path artifacts/adapters \
     --save-path artifacts/fused_model
   

5. Standard configs/lora_config.yaml

model: "mlx-community/Qwen2.5-3B-Instruct-4bit"
train: true
data: "./data"
seed: 42
lora_parameters:
  keys: ["self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj", "mlp.up_proj"]
  rank: 16
  alpha: 32.0
  dropout: 0.05
  scale: 2.0
batch_size: 2
iters: 400
val_batches: 10
learning_rate: 1e-4
steps_per_report: 10
steps_per_eval: 50
adapter_path: "./artifacts/adapters"
max_seq_length: 1024
mask_prompt: true


6. How Claude Code Should Act

⚬ Do Not Guess Missing Tools: Use standard Bash execution to check process status, file existence, and GPU utilization (sudo powermetrics --samplers gpu_power if needed).
⚬ Proactive Verification: After generating or modifying any Python script, execute a test run or syntax check (python3 -m py_compile <script>.py).
⚬ Autonomous Recovery: If mlx_lm.lora encounters memory issues, immediately reduce batch_size: 1 or lower max_seq_length: 512 in configs/lora_config.yaml and re-run.


---

### How to use this immediately:
1. Create your project directory: `mkdir ai-trainer && cd ai-trainer`
2. Save the block above as `CLAUDE.md` inside that directory.
3. Launch Claude Code inside the folder:
   ```bash
   claude


4. Claude Code will read CLAUDE.md on startup, recognize the environment constraints (16 GB M1 Pro, Apple MLX, zero API billing), and start scaffolding the scripts and subagent workflows.
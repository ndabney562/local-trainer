# Gemini plan review, 2026-11-04

Reviewer: Gemini API (`gemini-3.1-flash-lite`; the larger flash models were overloaded) via `~/AI.Stuff/TikTok/Gemini.Review/ask.sh`. Input: PROJECT.md, `configs/lora_config.yaml`, `run_train.py`, `evaluate.py`, `fetch_gsm8k.py`. Triage by Claude Code (Opus 5.5).

## Verdicts
| # | Gemini item | Verdict | Action |
| - | - | - | - |
| 1 | Training an instruct model on terse GSM8K human rationales can lower its score; use its own filtered CoT instead | Accept | Round 0 trains on student self-samples filtered by the checker (`self_improve.py`, Codex). Human-rationale run kept only as a comparison |
| 2 | LR 1e-5 too low for LoRA; rank 8 low; all layers | Partly accept | LR 5e-5, rank 16. `num_layers` stays 16 until the smoke run shows memory headroom under 9 GB |
| 3 | +5 points may be noise; use McNemar | Accept | `compare.py` (Codex): promote only if +5 points AND exact McNemar p < 0.05 AND format failures don't rise |
| 4 | Add a fixed system prompt to every row | Reject | Train and eval both use the same Qwen chat template, which inserts the same default system prompt |
| 5 | Drop correct answers with too-short reasoning | Accept, later | Add a minimum-steps filter to the checker after round 0 shows how often it happens |
| 6 | batch 1 + grad accumulation 2 if OOM | Accept as fallback | Only if the smoke run peaks over 9 GB |
| 7 | Accept "The answer is N" too | Reject | The output format is part of the metric; loosening it would inflate scores |
| 8 | Early stopping on val loss | Defer | `save_every` checkpoints exist; pick the best by val loss after the first full run |
| 9 | Sample training data at T > 0 | Already done | `self_improve.py` samples at T 0.7 |
| 10 | Contamination | Already done | `fetch_gsm8k` drops train questions that match test |
| 11 | Fuse adapter before serving | Already planned | Milestone 9 |
| 12 | `sysctl hw.thermalpu` thermal check | Reject | No such sysctl on macOS |

## Raw review
This review addresses your constraints on the Apple Silicon workflow and the specific challenges of GSM8K fine-tuning.

### 1. The "Instruct" Degradation Trap
**Problem:** Qwen2.5-Instruct is already RLHF-aligned. Forcing it to fit the terse "GSM8K-style" chain-of-thought (CoT) often triggers "style-over-substance" regression, where the model mimics the format but loses the reasoning robustness of the original instruction-tuned base.
**Action:** Do not train on the original GSM8K rationales. Instead, use a **synthetic CoT approach**: prompt the base model to generate a multi-step reasoning path *using its own internal logic*, then filter for correctness. This aligns the CoT style with the model's native capability.

### 2. LoRA & Training Hyperparameters
**Problem:** `1e-5` is likely too conservative for a 3B model; you will underfit in 400 steps. `num_layers: 16` is half the model, which is heavy for a 3B model.
**Action:**
*   **LR:** Increase to `5e-5` or `1e-4` (Qwen/Mistral-based 3B models handle higher rates well).
*   **Rank:** Use `rank: 16` or `32`. Rank 8 is often too low to capture complex math reasoning patterns.
*   **Layers:** Set `num_layers: -1` (all layers) for better performance per param.
*   **Sequence Length:** Keep `max_seq_length` at `1024` to ensure you fit in 9GB, but ensure your `prepare_data` truncates overly long reasoning chains that exceed this.

### 3. Statistical Significance
**Problem:** A 5-point gain on 1,319 questions (approx. 66 questions) is potentially noise or selection bias.
**Action:** Use **McNemar’s Test**. It is the standard for paired evaluations where you compare the base vs. tuned model on the *same* test set.
*   **Threshold:** Only accept the model if the $p$-value $< 0.05$ AND the absolute gain is $\ge 2\%$ (approx. 26 questions).

### 4. Chat Template & Masking
**Problem:** `mask_prompt: true` is crucial, but `mlx-lm`’s default `apply_chat_template` can introduce artifacts if the system prompt differs between training and inference.
**Action:** Force a consistent system prompt in `fetch_gsm8k.py` for both train and test. E.g.: `{"role": "system", "content": "You are a helpful math assistant."}`. Ensure this is explicitly added to *every* row in your JSONL during preprocessing so the model learns the boundary between instructions and the CoT.

### 5. STaR Loop Pitfalls
**Problem:** "Answer-correct-but-wrong-reasoning" (the "lucky guess" problem) is the silent killer of STaR.
**Action:** Add a **"Reasoning Length Constraint"** to your deterministic checker. If the reasoning chain is shorter than 50 tokens or does not contain at least 3 logical "steps" (e.g., lines ending in math ops), discard the row even if the answer is correct. This prevents the model from collapsing into "Answer: N" shortcuts.

### 6. Memory Optimization (9GB Peak)
**Problem:** `grad_checkpoint: true` is enabled, which is good, but `mlx-lm` caches activations.
**Action:** If you OOM during the training run:
*   Set `batch_size: 1` and `grad_accumulation_steps: 2`. This reduces the peak memory footprint significantly compared to `batch_size: 2`.

### 7. Data Quality: The "Answer" Format
**Problem:** `fetch_gsm8k.py` relies on a regex for `Answer: N`. Models often deviate (e.g., "The answer is 42").
**Action:** Update `extract_answer` to be more permissive:
```python
_ANSWER_LINE = re.compile(r"(?:Answer:|The answer is)\s*\$?(-?[\d,]*\.?\d+)", re.IGNORECASE)
```
This increases the number of usable samples in your STaR loop.

### 8. Early Stopping
**Problem:** Fixed `iters: 400` risks overfitting on small GSM8K splits.
**Action:** Implement **patience-based early stopping** in `MetricsLogger`. If `val_loss` does not improve for 3 consecutive eval cycles, terminate and save the best checkpoint.

### 9. Diversity Collapse
**Problem:** In STaR, models will trend toward identical, repetitive reasoning styles.
**Action:** In your `evaluate.py` or training generator, set a non-zero `temperature` (e.g., `0.3`) for the generation of training data samples. Only the *final* production inference should be `temperature: 0.0`.

### 10. Contamination Checks
**Problem:** GSM8K train/test sets are known to have overlapping questions.
**Action:** Your current logic uses `_question_key` to drop overlaps. This is excellent. Stick with it. Ensure `_question_key` normalizes whitespace aggressively.

### 11. Weight Merging
**Problem:** Fusing adapters incorrectly causes precision loss.
**Action:** If the model passes, use the `mlx_lm.fuse` functionality before serving. Do not load the adapter separately at inference time if you want to save memory on the Ollama side.

### 12. Preflight Safety
**Problem:** `preflight.sh` doesn't check for OS thermal throttling.
**Action:** Add a simple `sysctl hw.thermalpu` check (if available) or wait 5 seconds between runs to prevent the Mac from downclocking the GPU, which can cause erratic training times and potentially misleading loss reporting.

# Local Audit: `notebooks/gsm8k_lora_cloud.ipynb` vs. Colab T4 Failure Modes

- **Queue ID:** `GQ-2026-12-26-49` (follow-up to `GQ-2026-12-26-04`)
- **Audit date:** 2026-12-27
- **Mode:** Read-only static audit (no notebook edits, no execution)
- **Targets inspected:**
  - `notebooks/gsm8k_lora_cloud.ipynb` (`origin/main`, 5 cells: indices `0`–`4`)
  - `scripts/cloud_run.py` (`origin/main`, 321 lines — executed by Cell 3)
  - `scripts/compare.py` & `scripts/evaluate.py` (`origin/main`)
  - `artifacts/smoke/base_eval_20.json` (local Mac smoke baseline)
  - Baseline checklist: `docs/research/2026-12-26-local-trainer-gsm8k-colab-audit-1_egpwe1.md` (7 Colab T4 failure modes)

---

## Executive Summary

`notebooks/gsm8k_lora_cloud.ipynb` is a thin 5-cell launcher that delegates the entire fetch → base eval → self-improve sampling → dataset build → LoRA train → tuned eval → compare pipeline to `scripts/cloud_run.py`. That architecture **already avoids** several classic Colab T4 traps (no `trl.SFTTrainer` API drift, `report_to="none"` set, `eval_strategy="steps"` used, `bf16`/`fp16` dynamically selected, and Drive paths cleanly scoped under `/content/drive/MyDrive/local-trainer`).

However, the audit found **2 high-severity** and **4 medium/low-severity** issues across Cells 2–4 and `scripts/cloud_run.py` that can still cause a T4 OOM crash, silent SMOKE regression pass, or environment drift:

| Severity | Failure Mode | Cell / File | Issue Summary |
| :--- | :--- | :--- | :--- |
| **High** | #4 (15 GB T4 VRAM OOM) | Cell 3 → `scripts/cloud_run.py:303, 166, 253, 265` | Default `--gen-batch 96` runs 96 concurrent 512-token generations on unquantized fp16 `Qwen/Qwen2.5-3B-Instruct`, risking T4 15 GB OOM during eval and `k=4` sampling. |
| **High** | #7 (`compare.json` Gate & SMOKE Mismatch) | Cell 4 + `scripts/cloud_run.py:34, 273-277` | Cell 4 prints `compare.json` without asserting against regression/format collapse (`smoke-only` exits 0 even at 0% tuned accuracy), and `SMOKE["test_questions"] = 32` does not match Mac baseline `artifacts/smoke/base_eval_20.json` (`n = 20`). |
| **Medium** | #4 (Optimizer & Logits VRAM Margin) | Cell 2 + Cell 3 → `scripts/cloud_run.py:33, 202-212` | Unquantized fp16 training with default fp32 `adamw_torch` + `MICRO_BATCH = 2` at `MAX_TRAIN_TOKENS = 1024` leaves thin VRAM headroom on a 15 GB T4 (`lm_head` logits/grad spike ~2.5 GB). |
| **Medium** | #1 (`is_bf16_supported` kwarg) | Cell 3 → `scripts/cloud_run.py:142` | `torch.cuda.is_bf16_supported(including_emulation=False)` requires PyTorch >= 2.3; older runtimes raise `TypeError`. |
| **Low** | #2/#3 (Tokenizer `pad_token_id` & unpinned `pip`) | Cell 2 + Cell 3 → `scripts/cloud_run.py:144, 214` | Cell 2 installs unpinned `transformers`/`peft`/`accelerate`; `Engine.load()` does not guard `tokenizer.pad_token_id is None` before `pad_batch()`. |
| **Low** | #6 (`git pull --ff-only` fragility) | Cell 2 | Re-running Cell 2 after a force-push or dirty working tree in `/content/local-trainer` fails with `CalledProcessError`. |

---

## Cell-by-Cell Audit

### Cell 0 (`markdown`) — Runbook Header
- **What it does:** Explains GPU selection (Colab T4 / Kaggle GPU + Internet), `SMOKE = True` first then `SMOKE = False`, and session-disconnect resume behavior.
- **Status:** **PASS** (documentation accurate).
- **Optional improvement:** Mention the recommended `--gen-batch` override (or auto-sizing) for 15 GB T4 vs. L4/A100 so a T4 user knows why batch size is capped.

### Cell 1 (`code`) — Smoke Toggle
- **Source:** `SMOKE = True`
- **Status:** **PASS**.

### Cell 2 (`code`) — Drive Mount, Repo Sync & Pip Install
- **Failure Mode #6 (Google Drive Mount & Path Hygiene): PASS (with minor hardening)**
  - Uses `drive.mount("/content/drive")` and `Path("/content/drive/MyDrive/local-trainer")`, with no Mac `/Users/...` paths.
  - **Minor root cause:** `git -C /content/local-trainer pull --ff-only` fails if the clone ever becomes detached or if `origin/main` is rebased/force-pushed.
  - **Exact code fix (Cell 2 repo sync):**
    ```python
    if repo.exists():
        subprocess.run(["git", "-C", str(repo), "fetch", "origin", "main", "--depth", "1"], check=True)
        subprocess.run(["git", "-C", str(repo), "reset", "--hard", "origin/main"], check=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ndabney562/local-trainer.git", str(repo)], check=True)
    ```
- **Failure Mode #4 (Dependency & VRAM Hygiene): MEDIUM**
  - **Root cause:** `missing = [name for name in ("transformers", "peft", "accelerate") if not importlib.util.find_spec(name)]` installs unpinned versions only when absent, and does not install `bitsandbytes` (needed if switching to `paged_adamw_8bit` or 4-bit QLoRA for T4 VRAM safety).
  - **Exact code fix (Cell 2 pip check — only if enabling 8-bit optimizer):**
    ```python
    missing = [name for name in ("transformers", "peft", "accelerate", "bitsandbytes") if not importlib.util.find_spec(name)]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *missing], check=True)
    ```
    *(Note: avoid `--no-deps` for `peft`/`accelerate` if their deps are absent; instead pass `"transformers>=4.46,<6"`, `"peft>=0.13"`, `"accelerate>=1.0"` and avoid touching preinstalled `torch`.)*

### Cell 3 (`code`) — Subprocess Runner (`scripts/cloud_run.py`)
Cell 3 streams `python -u scripts/cloud_run.py --workdir <workdir> [--smoke]` and raises `RuntimeError` on non-zero exit. Auditing all 7 failure modes in the executed script (`scripts/cloud_run.py`):

1. **Failure Mode #1 — T4 Compute Capability 7.5 (`bf16` crash): MEDIUM (defensive fix)**
   - **Current code (`scripts/cloud_run.py:142`):**
     ```python
     self.bf16 = self.device != "cuda" or torch.cuda.is_bf16_supported(including_emulation=False)
     ```
   - **Root cause:** On PyTorch >= 2.3 this correctly returns `False` on Tesla T4 (CC 7.5), selecting `torch.float16` for base weights and casting trainable LoRA params to fp32 (lines 193–195). However, `including_emulation` raises `TypeError` on PyTorch < 2.3.
   - **Exact code fix (`scripts/cloud_run.py:142`):**
     ```python
     self.bf16 = self.device != "cuda" or torch.cuda.get_device_capability()[0] >= 8
     ```

2. **Failure Mode #2 — `TRL SFTTrainer` / `SFTConfig` Breaking API Changes: PASS (N/A)**
   - `scripts/cloud_run.py` uses `transformers.Trainer` + `TrainingArguments` directly with manual chat-template prompt masking (`encode_row`) and padding (`pad_batch`), avoiding TRL API breaks entirely.
   - **Low-severity tokenizer guard (`scripts/cloud_run.py:144`):** Ensure `pad_token_id` is never `None` before `pad_batch()` builds tensors:
     ```python
     self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_id)
     if self.tokenizer.pad_token_id is None:
         self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
     ```

3. **Failure Mode #3 — `transformers` `TrainingArguments` / `dtype` Deprecations: PASS**
   - `scripts/cloud_run.py:143` guards `dtype` (v5+) vs. `torch_dtype` (v4).
   - `scripts/cloud_run.py:210` already uses `eval_strategy="steps"` (not removed `evaluation_strategy`).

4. **Failure Mode #4 — 15 GB T4 VRAM & Optimizer OOM Traps: HIGH**
   - **Root cause A (Generation OOM — `scripts/cloud_run.py:303` & Cell 3):** `--gen-batch` defaults to `96`. On a 15 GB Colab T4, `Qwen/Qwen2.5-3B-Instruct` in unquantized fp16 occupies ~6.2 GB before KV cache. Generating 96 sequences simultaneously (`evaluate` with `batch_size=96`, or `sample` with `24` prompts × `k=4 = 96` sequences, up to `MAX_NEW_TOKENS=512`) allocates massive KV cache + `[96, 151936]` logit buffers and can OOM a 15 GB T4.
   - **Root cause B (Training headroom — `scripts/cloud_run.py:33, 202-212`):** `MICRO_BATCH = 2` with `MAX_TRAIN_TOKENS = 1024` and default `adamw_torch` (fp32 states) leaves narrow VRAM headroom during `lm_head` cross-entropy loss (`[2, 1024, 151936]` fp32 logits + grad ≈ 2.5 GB spike).
   - **Exact code fix (Cell 3 — VRAM-aware `--gen-batch`):**
     ```python
     import torch
     vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0
     gen_batch = "16" if vram_gb < 20 else "96"
     command = [sys.executable, "-u", str(repo / "scripts/cloud_run.py"), "--workdir", str(workdir), "--gen-batch", gen_batch]
     if SMOKE:
         command.append("--smoke")
     ```
   - **Exact code fix (`scripts/cloud_run.py:33, 208` — optional training margin on T4):**
     ```python
     MICRO_BATCH = 1  # keeps peak training VRAM well under 15 GB on Colab T4
     ```
     *(Because `split_batch(8)` returns `(1, 8)`, effective batch size stays 8 with identical gradients.)*

5. **Failure Mode #5 — Unattended `report_to` Prompt Hang: PASS**
   - `scripts/cloud_run.py:212` explicitly sets `report_to="none"`.

6. **Failure Mode #6 — Google Drive Mount & Path Hygiene: PASS**
   - `scripts/cloud_run.py:234` calls `workdir.mkdir(parents=True, exist_ok=True)`.
   - `write_json()` writes to `.tmp` and atomically replaces the target file so disconnects never corrupt checkpoints/JSONs.
   - `os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")` (line 307) prevents Kaggle dual-T4 split-batch crashes.

### Cell 4 (`code`) — SMOKE `compare.json` Gate Verification
- **Failure Mode #7 (`compare.json` Schema & Gate): HIGH**
  - **Schema check (PASS):** Verified against `scripts/compare.py:114-121` and `scripts/cloud_run.py:273-277`. `compare.json` writes `decision`, `base.accuracy`, `tuned.accuracy`, `n`, `delta_points`, `format_delta_points`, `reasons`, and `note`, so Cell 4's key lookups will not raise `KeyError`.
  - **Root cause A (Silent failure on regression/collapse):** When `SMOKE = True`, `cloud_run.py:275-276` forces `decision = "smoke-only"`. Cell 4 merely prints the report without raising an error if `tuned["accuracy"]` collapses (e.g., 0% due to fp16 NaN gradients or broken EOS/pad handling) or if `format_delta_points` spikes. On `SMOKE = False`, Cell 4 also does not distinguish `"promote"` from `"reject"` with a clear gate assertion.
  - **Root cause B (Baseline subset size mismatch):** `scripts/cloud_run.py:34` uses `SMOKE["test_questions"] = 32`, whereas the Mac reference baseline `artifacts/smoke/base_eval_20.json` uses `n = 20` (`correct = 15`, `accuracy = 75.0`). Comparing smoke base accuracy directly against the Mac baseline requires aligning `test_questions` to `20` (or comparing the first 20 rows).
  - **Exact code fix (Cell 4):**
    ```python
    import json

    compare_path = workdir / "compare.json"
    if not compare_path.exists():
        raise FileNotFoundError(f"Missing {compare_path}; Cell 3 did not finish.")
    report = json.loads(compare_path.read_text(encoding="utf-8"))
    print("Decision:", report["decision"])
    print(f"Base {report['base']['accuracy']:.2f}%  Trained {report['tuned']['accuracy']:.2f}%  ({report['n']} questions)")
    print(f"Delta: {report['delta_points']:+.2f} pts | Format failure delta: {report['format_delta_points']:+.2f} pts")
    print(report["note"])

    if SMOKE:
        assert report["tuned"]["accuracy"] > 0.0, "SMOKE gate failed: tuned accuracy collapsed to 0%."
        assert report["tuned"]["format_failure_rate"] <= 25.0, (
            f"SMOKE gate failed: tuned format failure rate too high ({report['tuned']['format_failure_rate']:.2f}%)."
        )
        assert report["delta_points"] >= -15.0, (
            f"SMOKE gate failed: severe accuracy regression ({report['delta_points']:+.2f} pts)."
        )
    elif report["decision"] != "promote":
        raise RuntimeError(f"Full-round promotion gate rejected adapter: {report['reasons']}")
    ```

---

## Summary Checklist Against the 7 Colab T4 Failure Modes

| # | Failure Mode | Current Status | Action Needed |
| :---: | :--- | :--- | :--- |
| 1 | T4 CC 7.5 `bf16` crash | Guarded (PyTorch >= 2.3) | Replace `is_bf16_supported(including_emulation=False)` with `get_device_capability()[0] >= 8` |
| 2 | `TRL SFTTrainer` / `SFTConfig` API breaks | **Pass** (vanilla `Trainer`) | Add `pad_token_id` fallback in `Engine.load()` |
| 3 | `transformers` `TrainingArguments` / `dtype` removals | **Pass** (`eval_strategy`, v5 `dtype` guard) | Pin floor versions in Cell 2 `pip install` |
| 4 | 15 GB T4 VRAM & optimizer OOM traps | **At Risk (High)** | Cap `--gen-batch 16` on <20 GB GPUs in Cell 3; consider `MICRO_BATCH = 1` |
| 5 | Unattended `report_to` prompt hang | **Pass** (`report_to="none"`) | None |
| 6 | Google Drive mount & path hygiene | **Pass** | Harden Cell 2 `git pull --ff-only` with `fetch` + `reset --hard origin/main` |
| 7 | SMOKE `compare.json` gate verification | **At Risk (High)** | Add hard regression/format assertions in Cell 4; align `SMOKE["test_questions"]` (32 vs Mac baseline 20) |

#!/usr/bin/env python3
"""Run the whole first training round on a free cloud GPU, resuming after a disconnect.

Stages: fetch GSM8K, score the base model, collect its own checked answers, build the
training rows, train a LoRA adapter, score it, compare. Each stage is skipped once its
output is in --workdir, so put that on storage that outlives the session.

Prompts, checking, scoring and the promotion rule are the same code the Mac uses. The
model is not quantized here, so a "promote" is provisional: the merged model still has
to be converted to 4-bit MLX and scored again on the Mac.
"""

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_round  # noqa: E402
import compare  # noqa: E402
import evaluate  # noqa: E402
import fetch_gsm8k  # noqa: E402
import prepare_data  # noqa: E402
import self_improve  # noqa: E402

SEED = 42
MAX_NEW_TOKENS = 512
MAX_TRAIN_TOKENS = 1024
MICRO_BATCH = 2  # rows on the GPU at once; 8 ran a 16 GB T4 out of memory at step 2
SMOKE = {"test_questions": 32, "train_questions": 300, "train_steps": 20}
SETTINGS = ("model", "smoke", "k", "epochs", "train_batch")
NOTE = ("Measured on the unquantized model. Convert the merged model to 4-bit MLX and "
        "score it again on the Mac before using it.")


def write_json(path, value):
    """Replace path in one step, so a disconnect never leaves half a file."""
    temp = Path(f"{path}.tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_settings(workdir, settings):
    """Record this run's settings, or refuse to continue a run made with other ones."""
    path = Path(workdir, "run_config.json")
    if not path.exists():
        write_json(path, settings)
        return
    saved = read_json(path)
    changed = [key for key in settings if saved.get(key) != settings[key]]
    if changed:
        raise ValueError(f"{workdir} was started with different settings "
                         f"({', '.join(changed)}); use another --workdir")


def generation_options(sample, k=1):
    """Every option that Qwen's own generation_config.json would otherwise set.

    It asks for repetition_penalty 1.05 and top_k 20, which the Mac scripts don't use.
    """
    options = {"max_new_tokens": MAX_NEW_TOKENS, "repetition_penalty": 1.0, "do_sample": sample}
    if sample:
        options.update(temperature=0.7, top_p=0.95, top_k=0, num_return_sequences=k)
    return options


def split_at_eos(tokens, eos_ids):
    """Return (tokens before the first end marker, finish reason)."""
    for i, token in enumerate(tokens):
        if token in eos_ids:
            return tokens[:i], "stop"
    return tokens, "length"


def encode_row(tokenizer, messages, max_tokens=MAX_TRAIN_TOKENS):
    """Token ids with the prompt masked out of the loss, or None if the row is too long."""
    prompt = list(tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False))
    full = list(tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False))
    if full[:len(prompt)] != prompt:
        raise ValueError("chat template does not start with the prompt; cannot mask it")
    if len(full) > max_tokens:
        return None
    return {"input_ids": full, "labels": [-100] * len(prompt) + full[len(prompt):]}


def pad_batch(rows, pad_id):
    """Right-pad encoded rows to one length."""
    width = max(len(row["input_ids"]) for row in rows)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in rows:
        size = len(row["input_ids"])
        gap = width - size
        batch["input_ids"].append(row["input_ids"] + [pad_id] * gap)
        batch["attention_mask"].append([1] * size + [0] * gap)
        batch["labels"].append(row["labels"] + [-100] * gap)
    return batch


def split_batch(batch_size):
    """Return (rows on the GPU at once, steps to accumulate) that multiply to batch_size."""
    micro = math.gcd(batch_size, MICRO_BATCH)
    return micro, batch_size // micro


def last_checkpoint(folder):
    """Newest complete checkpoint; trainer_state.json is the last file written to one."""
    done = [path.parent for path in Path(folder).glob("checkpoint-*/trainer_state.json")
            if path.stat().st_size and (path.parent / "adapter_model.safetensors").is_file()]
    return max(done, key=lambda path: int(path.name.rsplit("-", 1)[1]), default=None)


class Engine:
    """The GPU side. Tests replace it, so nothing else here needs torch."""

    device = "cuda"

    def __init__(self, model_id):
        self.model_id, self.model, self.adapter = model_id, None, None

    def load(self, adapter=None):
        if self.model is not None and self.adapter == adapter:
            return
        import gc

        import torch
        import transformers

        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("no GPU: choose a GPU runtime first")
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()
        self.bf16 = self.device != "cuda" or torch.cuda.is_bf16_supported(including_emulation=False)
        dtype_key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_id)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            self.model_id, **{dtype_key: torch.bfloat16 if self.bf16 else torch.float16}).to(self.device)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter))
        self.model, self.adapter = model.eval(), adapter

    def seed(self, seed):
        import transformers
        transformers.set_seed(seed)

    def generate(self, prompts, k=None):
        """k=None: one greedy (text, finish_reason) per prompt. Otherwise k samples per prompt."""
        import torch

        self.tokenizer.padding_side = "left"
        texts = [self.tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True,
                                add_special_tokens=False).to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, use_cache=True, pad_token_id=self.tokenizer.pad_token_id,
                                         **generation_options(k is not None, k))
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        results = []
        for tokens in output[:, inputs["input_ids"].shape[1]:].tolist():
            kept, reason = split_at_eos(tokens, eos_ids)
            results.append((self.tokenizer.decode(kept, skip_special_tokens=True), reason))
        if k is None:
            return results
        return [results[i:i + k] for i in range(0, len(results), k)]

    def train(self, train_rows, valid_rows, folder, epochs, batch_size, max_steps=-1):
        """Train and save the adapter to folder/adapter. Returns facts for the record."""
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Trainer, TrainingArguments

        folder = Path(folder)
        self.seed(SEED)
        encoded = {name: [encode_row(self.tokenizer, row["messages"]) for row in rows]
                   for name, rows in (("train", train_rows), ("valid", valid_rows))}
        kept = {name: [row for row in rows if row] for name, rows in encoded.items()}
        model = get_peft_model(self.model, LoraConfig(
            task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        self.model = None  # wrapped now: the next load() must start from a clean base model
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()  # fp16 training needs full-precision adapters
        model.config.use_cache = False
        model.enable_input_require_grads()
        steps = 10 if max_steps > 0 else 100
        micro, accumulate = split_batch(batch_size)
        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(folder / "checkpoints"), num_train_epochs=epochs, max_steps=max_steps,
                per_device_train_batch_size=micro, per_device_eval_batch_size=micro,
                gradient_accumulation_steps=accumulate,
                learning_rate=1e-4, warmup_steps=steps // 2, max_grad_norm=1.0,
                bf16=self.bf16, fp16=not self.bf16, gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                logging_steps=10, eval_strategy="steps", eval_steps=steps, prediction_loss_only=True,
                save_strategy="steps", save_steps=steps, save_total_limit=2, label_names=["labels"],
                remove_unused_columns=False, report_to="none", seed=SEED),
            train_dataset=kept["train"], eval_dataset=kept["valid"],
            data_collator=lambda rows: {key: torch.tensor(value) for key, value in
                                        pad_batch(rows, self.tokenizer.pad_token_id).items()})
        checkpoint = last_checkpoint(folder / "checkpoints")
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        temp = folder / "adapter.tmp"
        shutil.rmtree(temp, ignore_errors=True)
        model.save_pretrained(str(temp))
        shutil.rmtree(folder / "adapter", ignore_errors=True)
        temp.replace(folder / "adapter")
        return {"steps": trainer.state.global_step,
                "rows": {name: len(rows) for name, rows in kept.items()},
                "too_long_dropped": {name: len(encoded[name]) - len(kept[name]) for name in kept},
                "log": trainer.state.log_history}


def run(workdir, engine, model, smoke=False, k=4, epochs=1.0, gen_batch=96, train_batch=8):
    """Run every unfinished stage and return the comparison report."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    check_settings(workdir, dict(zip(SETTINGS, (model, smoke, k, epochs, train_batch))))
    data, benchmark = workdir / "data", workdir / "data/benchmarks/gsm8k_test.jsonl"
    limits = SMOKE if smoke else {"test_questions": None, "train_questions": None, "train_steps": -1}

    def stage(name, output, action):
        path = workdir / output
        if path.exists():
            print(f"{name}: already done", flush=True)
        else:
            print(f"{name}: running", flush=True)
            write_json(path, action())
        return read_json(path)

    def fetch():
        fetch_gsm8k.download(data / "cache")
        counts = fetch_gsm8k.build(data / "cache", data / "raw/gsm8k", benchmark)
        stats, _ = prepare_data.prepare(data / "raw/gsm8k", data)
        return {**counts, "splits": stats["counts"]}

    def score(adapter=None):
        engine.load(adapter)
        rows = list(self_improve.load_rows(benchmark, limit=limits["test_questions"]))
        summary, results = evaluate.evaluate(rows, generate_batch_fn=engine.generate, batch_size=gen_batch)
        print(f"accuracy {summary['accuracy']}% on {summary['n']} questions", flush=True)
        return {"model": model, "adapter": str(adapter) if adapter else None, **summary, "rows": results}

    def sample():
        engine.load()
        output = workdir / "round_0.jsonl"
        saved = 0
        if output.exists():
            self_improve.drop_torn_tail(output)
            saved = sum(1 for _ in self_improve.load_rows(output))
        engine.seed(SEED + saved)  # a resumed round must not replay the same random stream
        rows = self_improve.load_rows(data / "train.jsonl", limit=limits["train_questions"])
        return self_improve.run_round(rows, None, output, k=k, generate_batch_fn=engine.generate,
                                      batch_size=max(1, gen_batch // k), metadata={"model": model})

    def build():
        held_out = [data / "valid.jsonl", data / "test.jsonl", benchmark]
        return build_round.build_round(workdir / "round_0.jsonl", workdir / "round_0", held_out)

    def train():
        engine.load()
        rows = [list(self_improve.load_rows(workdir / "round_0" / f"{name}.jsonl"))
                for name in ("train", "valid")]
        return engine.train(*rows, workdir, epochs, train_batch, limits["train_steps"])

    def decide():
        report = compare.compare_reports(base, tuned)
        report.update(smoke=smoke, note=NOTE)
        if smoke:
            report.update(decision="smoke-only", reasons=["Too few questions and steps to judge anything."])
        return report

    stage("Get the questions", "data_done.json", fetch)
    base = stage("Score the base model", "base_eval.json", score)
    stage("Collect its own correct answers", "round_0_done.json", sample)
    stage("Build the training rows", "round_0_built.json", build)
    stage("Train", "train_done.json", train)
    tuned = stage("Score the trained model", "tuned_eval.json", lambda: score(workdir / "adapter"))
    report = stage("Compare", "compare.json", decide)
    compare.print_report(report)
    print(report["note"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workdir", required=True, help="folder that outlives the session, such as Google Drive")
    parser.add_argument("--smoke", action="store_true", help="small run that only proves every stage works")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--k", type=int, default=4, help="answers sampled per question")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--gen-batch", type=int, default=96, help="answers generated at once")
    parser.add_argument("--train-batch", type=int, default=8)
    args = parser.parse_args(argv)
    if min(args.k, args.gen_batch, args.train_batch) < 1 or not 0 < args.epochs < 100:
        parser.error("k, gen-batch, train-batch and epochs must be positive")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # Kaggle has two GPUs; Trainer would split batches
    try:
        run(engine=Engine(args.model), **vars(args))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

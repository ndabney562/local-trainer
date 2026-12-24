import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import cloud_run as cr  # noqa: E402


class FakeTokenizer:
    """One token per character, with a marker before the answer."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False, return_dict=False):
        text = "".join(f"<{m['role'][0]}>{m['content']}" for m in messages)
        return [ord(c) for c in text + ("<a>" if add_generation_prompt else "")]


class FakeEngine:
    def __init__(self, fail_in=None):
        self.calls, self.fail_in = [], fail_in

    def load(self, adapter=None):
        self.adapter = adapter

    def seed(self, seed):
        self.calls.append(("seed", seed))

    def generate(self, prompts, k=None):
        name = "sample" if k else "tuned" if self.adapter else "base"
        self.calls.append((name, len(prompts)))
        if self.fail_in == name and sum(call[0] == name for call in self.calls) == 2:
            raise ConnectionError("disconnected")
        right = [(f"n\nAnswer: {int(p[0]['content'].split()[1]) + 1}", "stop") for p in prompts]
        if k:
            return [[(f"way {i} {text}", why) for i in range(k)] for text, why in right]
        return right if self.adapter else [("Answer: 0", "stop")] * len(prompts)

    def train(self, train_rows, valid_rows, folder, epochs, batch_size, max_steps=-1):
        self.calls.append(("train", len(train_rows), max_steps))
        return {"steps": 1}


def fake_download(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, start, count in (("train.jsonl", 0, 500), ("test.jsonl", 9000, 40)):
        (folder / name).write_text("".join(
            json.dumps({"question": f"Add {i} and one", "answer": f"human words\n#### {i + 1}"}) + "\n"
            for i in range(start, start + count)))


class RunTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name, "run")
        patch = mock.patch.object(cr.fetch_gsm8k, "download", fake_download)
        patch.start()
        self.addCleanup(patch.stop)

    def run_it(self, engine, **options):
        with contextlib.redirect_stdout(io.StringIO()):
            return cr.run(self.dir, engine, "m", **{"gen_batch": 16, **options})

    def test_full_run_trains_only_on_its_own_answers(self):
        report = self.run_it(FakeEngine())
        self.assertEqual((report["decision"], report["n"]), ("promote", 40))
        self.assertIn("4-bit", report["note"])
        rows = (self.dir / "round_0/train.jsonl").read_text()
        self.assertIn("way 0", rows)
        self.assertNotIn("human words", rows)

    def test_finished_stages_are_skipped(self):
        self.run_it(FakeEngine())
        again = FakeEngine()
        self.run_it(again)
        self.assertEqual(again.calls, [])

    def test_resumes_sampling_with_a_new_seed(self):
        with self.assertRaises(ConnectionError):
            self.run_it(FakeEngine(fail_in="sample"))
        self.assertFalse((self.dir / "round_0_done.json").exists())
        saved = len((self.dir / "round_0.jsonl").read_text().splitlines())
        self.assertGreater(saved, 0)
        engine = FakeEngine()
        self.run_it(engine)
        self.assertIn(("seed", cr.SEED + saved), engine.calls)
        self.assertNotIn("base", [call[0] for call in engine.calls])
        questions = [json.loads(line)["messages"][0]["content"]
                     for line in (self.dir / "round_0.jsonl").read_text().splitlines()]
        self.assertEqual(len(questions), len(set(questions)))

    def test_smoke_is_small_and_never_promotes(self):
        engine = FakeEngine()
        report = self.run_it(engine, smoke=True)
        self.assertEqual((report["decision"], report["smoke"], report["n"]), ("smoke-only", True, 32))
        self.assertIn(cr.SMOKE["train_steps"], [call[2] for call in engine.calls if call[0] == "train"])

    def test_other_settings_refused(self):
        self.run_it(FakeEngine())
        for change in ({"smoke": True}, {"k": 2}, {"epochs": 2.0}, {"train_batch": 4}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_it(FakeEngine(), **change)
        self.run_it(FakeEngine(), gen_batch=8)  # only changes speed


class PiecesTest(unittest.TestCase):
    def test_generation_options_override_the_model_defaults(self):
        greedy, sampled = cr.generation_options(False), cr.generation_options(True, 4)
        self.assertEqual((greedy["do_sample"], greedy["repetition_penalty"]), (False, 1.0))
        self.assertEqual((sampled["do_sample"], sampled["repetition_penalty"], sampled["top_k"],
                          sampled["temperature"], sampled["top_p"], sampled["num_return_sequences"]),
                         (True, 1.0, 0, 0.7, 0.95, 4))

    def test_split_at_eos(self):
        self.assertEqual(cr.split_at_eos([1, 2, 9, 0], {9, 8}), ([1, 2], "stop"))
        self.assertEqual(cr.split_at_eos([1, 2], {9}), ([1, 2], "length"))

    def test_prompt_is_masked_and_long_rows_dropped(self):
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes"}]
        encoded = cr.encode_row(FakeTokenizer(), messages)
        learned = "".join(chr(t) for t in encoded["labels"] if t != -100)
        self.assertEqual(learned, "yes")
        self.assertEqual(len(encoded["labels"]), len(encoded["input_ids"]))
        self.assertIsNone(cr.encode_row(FakeTokenizer(), messages, max_tokens=5))

    def test_pad_batch(self):
        batch = cr.pad_batch([{"input_ids": [1, 2], "labels": [-100, 2]}, {"input_ids": [3], "labels": [3]}], 0)
        self.assertEqual(batch, {"input_ids": [[1, 2], [3, 0]], "attention_mask": [[1, 1], [1, 0]],
                                 "labels": [[-100, 2], [3, -100]]})

    def test_split_batch_keeps_the_batch_size(self):
        for batch_size in (1, 2, 3, 4, 7, 8, 16):
            micro, accumulate = cr.split_batch(batch_size)
            self.assertLessEqual(micro, cr.MICRO_BATCH)
            self.assertEqual(micro * accumulate, batch_size)

    def test_incomplete_checkpoint_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(cr.last_checkpoint(tmp))
            for step, state in ((100, "{}"), (200, "{}"), (1000, "")):
                folder = Path(tmp, f"checkpoint-{step}")
                folder.mkdir()
                (folder / "adapter_model.safetensors").write_text("x")
                (folder / "trainer_state.json").write_text(state)
            self.assertEqual(cr.last_checkpoint(tmp).name, "checkpoint-200")


class NotebookTest(unittest.TestCase):
    def test_notebook_is_a_thin_wrapper(self):
        notebook = json.loads((ROOT / "notebooks/gsm8k_lora_cloud.ipynb").read_text())
        code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        for source in code:
            compile(source, "notebook", "exec")
        self.assertTrue(all(not c.get("outputs") for c in notebook["cells"]))
        self.assertIn("SMOKE = True", code[0])
        self.assertIn("scripts/cloud_run.py", "".join(code))
        self.assertNotIn("SYSTEM_PROMPT", "".join(code))


if __name__ == "__main__":
    unittest.main()

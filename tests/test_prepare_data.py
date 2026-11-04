import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import prepare_data as pd  # noqa: E402


def chat(user, assistant, system=None):
    msgs = [{"role": "system", "content": system}] if system else []
    msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    return {"messages": msgs}


class ValidateRowTest(unittest.TestCase):
    def test_valid_rows(self):
        self.assertIsNone(pd.validate_row(chat("hi", "hello")))
        self.assertIsNone(pd.validate_row(chat("hi", "hello", system="be brief")))
        multi = chat("a", "b")
        multi["messages"] += [{"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]
        self.assertIsNone(pd.validate_row(multi))

    def test_not_an_object(self):
        self.assertEqual(pd.validate_row([1, 2]), "not an object")

    def test_missing_messages(self):
        self.assertEqual(pd.validate_row({}), "missing or empty messages")
        self.assertEqual(pd.validate_row({"messages": []}), "missing or empty messages")

    def test_empty_content(self):
        self.assertEqual(pd.validate_row(chat("hi", "   ")), "empty content")
        self.assertEqual(pd.validate_row(chat("", "x")), "empty content")

    def test_message_not_object(self):
        self.assertEqual(pd.validate_row({"messages": ["hi"]}), "message is not an object")

    def test_only_system(self):
        row = {"messages": [{"role": "system", "content": "s"}]}
        self.assertEqual(pd.validate_row(row), "no user/assistant turns")

    def test_bad_role_order(self):
        row = {"messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "u"}]}
        self.assertIn("bad role order", pd.validate_row(row))
        row = {"messages": [{"role": "user", "content": "u"}, {"role": "system", "content": "s"}]}
        self.assertIn("bad role order", pd.validate_row(row))

    def test_last_not_assistant(self):
        row = {"messages": [{"role": "user", "content": "u"}]}
        self.assertEqual(pd.validate_row(row), "last message is not assistant")


class DedupeAndSplitTest(unittest.TestCase):
    def test_dedupe_ignores_case_and_whitespace(self):
        rows = [chat("Hello  World", "Yes"), chat("hello world", "  yes "), chat("other", "yes")]
        kept, dropped = pd.dedupe(rows)
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, 1)

    def test_split_ratio_and_reproducible(self):
        rows = [chat(f"q{i}", f"a{i}") for i in range(200)]
        a = pd.split_rows(rows, seed=42)
        b = pd.split_rows(rows, seed=42)
        self.assertEqual(a, b)
        self.assertEqual({k: len(v) for k, v in a.items()}, {"train": 160, "valid": 20, "test": 20})

    def test_same_prompt_never_crosses_splits(self):
        rows = []
        for i in range(100):
            rows.append(chat(f"Q{i}", "first answer"))
            rows.append(chat(f"  q{i} ", "second answer"))
        splits = pd.split_rows(rows)
        keys = {name: {pd.prompt_key(r) for r in split} for name, split in splits.items()}
        self.assertFalse(keys["train"] & keys["test"])
        self.assertFalse(keys["train"] & keys["valid"])
        self.assertFalse(keys["valid"] & keys["test"])

    def test_tiny_dataset_goes_to_train(self):
        splits = pd.split_rows([chat("a", "b"), chat("c", "d")])
        self.assertEqual(len(splits["train"]), 2)


class PrepareEndToEndTest(unittest.TestCase):
    def test_writes_three_splits_and_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp, "raw", "source_a")
            raw.mkdir(parents=True)
            lines = [json.dumps(chat(f"q{i}", f"a{i}")) for i in range(150)]
            lines += [json.dumps(chat("q0", "a0")), "not json", json.dumps({"messages": []}), ""]
            Path(raw, "rows.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            out = Path(tmp, "out")

            self.assertEqual(pd.main(["--input-dir", str(Path(tmp, "raw")), "--output-dir", str(out)]), 0)

            for name in pd.SPLITS:
                self.assertTrue(Path(out, f"{name}.jsonl").exists())
            stats = json.loads(Path(out, "split_stats.json").read_text())
            self.assertEqual(sum(stats["counts"].values()), 150)
            self.assertEqual(stats["duplicates_dropped"], 1)
            self.assertEqual(stats["rejected"], 2)
            self.assertTrue(stats["ready_for_training"])
            first = json.loads(Path(out, "train.jsonl").read_text().splitlines()[0])
            self.assertIsNone(pd.validate_row(first))

    def test_not_ready_when_small(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp, "raw")
            raw.mkdir()
            Path(raw, "r.jsonl").write_text(json.dumps(chat("q", "a")) + "\n", encoding="utf-8")
            stats, _ = pd.prepare(raw, Path(tmp, "out"))
            self.assertFalse(stats["ready_for_training"])

    def test_missing_input_dir(self):
        self.assertEqual(pd.main(["--input-dir", "/nonexistent/dir"]), 1)


if __name__ == "__main__":
    unittest.main()

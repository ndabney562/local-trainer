import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import fetch_gsm8k as fg  # noqa: E402
import prepare_data as pd  # noqa: E402

SAMPLE = {
    "question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
                "How many clips did Natalia sell altogether in April and May?",
    "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
              "Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n#### 72",
}


class NormalizeTest(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(fg.normalize_number("1,000"), "1000")
        self.assertEqual(fg.normalize_number("7.0"), "7")
        self.assertEqual(fg.normalize_number("3.50"), "3.5")
        self.assertEqual(fg.normalize_number("-4"), "-4")
        self.assertEqual(fg.normalize_number("$18"), "18")
        self.assertIsNone(fg.normalize_number("twelve"))

    def test_extract_answer_takes_last_line(self):
        self.assertEqual(fg.extract_answer("Answer: 3\nwait\nAnswer: 1,250"), "1250")
        self.assertEqual(fg.extract_answer("answer: $5.00"), "5")
        self.assertIsNone(fg.extract_answer("The total is 5."))


class ConvertRowTest(unittest.TestCase):
    def test_converts_sample(self):
        row = fg.convert_row(SAMPLE)
        self.assertIsNone(pd.validate_row(row))
        user, assistant = row["messages"][0]["content"], row["messages"][1]["content"]
        self.assertTrue(user.startswith("Natalia sold clips"))
        self.assertIn("Answer: <number>", user)
        self.assertNotIn("<<", assistant)
        self.assertNotIn("####", assistant)
        self.assertTrue(assistant.endswith("Answer: 72"))
        self.assertEqual(fg.extract_answer(assistant), "72")

    def test_rejects_malformed(self):
        self.assertIsNone(fg.convert_row({"question": "q", "answer": "no final marker"}))
        self.assertIsNone(fg.convert_row({"question": "", "answer": "x\n#### 1"}))
        self.assertIsNone(fg.convert_row({"question": "q", "answer": "x\n#### lots"}))


class BuildTest(unittest.TestCase):
    def test_build_drops_train_rows_seen_in_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "src")
            src.mkdir()
            other = {"question": "What is 2 plus 2?", "answer": "2+2=<<2+2=4>>4\n#### 4"}
            leaked = dict(SAMPLE, question="  " + SAMPLE["question"].upper())
            Path(src, "train.jsonl").write_text(
                "\n".join(json.dumps(r) for r in [other, leaked, {"question": "q", "answer": "bad"}]) + "\n")
            Path(src, "test.jsonl").write_text(json.dumps(SAMPLE) + "\n")
            raw, bench = Path(tmp, "raw"), Path(tmp, "bench", "test.jsonl")

            rc = fg.main(["--source-dir", str(src), "--raw-dir", str(raw), "--benchmark", str(bench)])

            self.assertEqual(rc, 0)
            train_rows = Path(raw, "train.jsonl").read_text().splitlines()
            self.assertEqual(len(train_rows), 1)
            self.assertIn("2 plus 2", train_rows[0])
            self.assertEqual(len(bench.read_text().splitlines()), 1)

    def test_missing_source_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(fg.main(["--source-dir", tmp]), 1)


if __name__ == "__main__":
    unittest.main()

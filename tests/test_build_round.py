import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_round as br  # noqa: E402


def row(question, answer):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


class BuildRoundTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.out = self.dir / "out"
        self.rows = [row(f"q{i}", f"a{j}") for i in range(200) for j in range(2)]
        self.source = write(self.dir / "round.jsonl", self.rows)
        self.held = write(self.dir / "test.jsonl", [row("held out", "a")])

    def read(self, name):
        return [json.loads(line) for line in (self.out / name).read_text().splitlines()]

    def test_question_never_on_both_sides(self):
        stats = br.build_round(self.source, self.out, [self.held])
        train, valid = self.read("train.jsonl"), self.read("valid.jsonl")
        questions = [{r["messages"][0]["content"] for r in part} for part in (train, valid)]
        self.assertFalse(questions[0] & questions[1])
        self.assertEqual((len(train), len(valid)), (380, 20))
        self.assertEqual(stats["counts"], {"train": 380, "valid": 20})

    def test_same_split_every_time(self):
        br.build_round(self.source, self.out, [self.held])
        first = self.read("valid.jsonl")
        br.build_round(self.source, self.out, [self.held])
        self.assertEqual(first, self.read("valid.jsonl"))

    def refuses(self, held, source=None):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            code = br.main(["--round", "0", "--input", str(source or self.source),
                            "--output-dir", str(self.out), "--held-out", str(held)])
        self.assertEqual(code, 1)
        self.assertFalse(self.out.exists())
        return err.getvalue()

    def test_held_out_question_refused_despite_case_and_spacing(self):
        self.assertIn("1 questions", self.refuses(write(self.dir / "leak.jsonl", [row("  Q7 ", "other")])))

    def test_missing_empty_or_damaged_held_out_file_refused(self):
        self.refuses(self.dir / "nope.jsonl")
        self.refuses(write(self.dir / "empty.jsonl", []))
        damaged = self.dir / "damaged.jsonl"
        damaged.write_text(json.dumps(row("x", "y")) + "\n{oops\n")
        self.refuses(damaged)

    def test_too_few_rows_refused(self):
        self.assertIn("not enough", self.refuses(self.held, write(self.dir / "few.jsonl", self.rows[:50])))


if __name__ == "__main__":
    unittest.main()

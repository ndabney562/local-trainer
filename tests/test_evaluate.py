import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import evaluate as ev  # noqa: E402


def row(question, gold):
    return {"messages": [{"role": "user", "content": question},
                         {"role": "assistant", "content": f"work\nAnswer: {gold}"}]}


class ScoreOutputTest(unittest.TestCase):
    def test_correct(self):
        r = ev.score_output("x\nAnswer: 1,000", "so...\nAnswer: 1000", "stop")
        self.assertTrue(r["correct"])
        self.assertFalse(r["no_answer_line"] or r["empty"] or r["hit_max_tokens"])

    def test_wrong_number(self):
        r = ev.score_output("Answer: 5", "Answer: 6", "stop")
        self.assertFalse(r["correct"])
        self.assertEqual((r["gold"], r["pred"]), ("5", "6"))

    def test_empty_output(self):
        r = ev.score_output("Answer: 5", "  ", "stop")
        self.assertTrue(r["empty"])
        self.assertTrue(r["no_answer_line"])
        self.assertFalse(r["correct"])

    def test_missing_answer_line(self):
        r = ev.score_output("Answer: 5", "The answer is 5.", "stop")
        self.assertTrue(r["no_answer_line"])
        self.assertFalse(r["correct"])

    def test_hit_max_tokens(self):
        self.assertTrue(ev.score_output("Answer: 5", "step 1 step 2", "length")["hit_max_tokens"])

    def test_gold_without_answer_never_correct(self):
        self.assertFalse(ev.score_output("no gold here", "Answer: 3", "stop")["correct"])


class EvaluateTest(unittest.TestCase):
    def test_batches_match_one_at_a_time(self):
        rows = [row(f"q{i}", i) for i in range(5)]
        sizes = []

        def batch(prompts):
            sizes.append(len(prompts))
            return [(f"Answer: {p[0]['content'][1:]}", "stop") for p in prompts]

        many = ev.evaluate(rows, generate_batch_fn=batch, batch_size=2)
        self.assertEqual(sizes, [2, 2, 1])
        self.assertEqual(many, ev.evaluate(rows, lambda p: batch([p])[0]))
        self.assertEqual(many[0]["correct"], 5)

    def test_summary_and_prompt_excludes_gold(self):
        rows = [row("q1", 4), row("q2", 7), row("q3", 9)]
        outputs = iter([("Answer: 4", "stop"), ("Answer: 8", "stop"), ("rambling", "length")])
        seen = []

        def fake_generate(messages):
            seen.append(messages)
            return next(outputs)

        summary, results = ev.evaluate(rows, fake_generate)
        self.assertEqual(summary["n"], 3)
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["accuracy"], 33.33)
        self.assertEqual(summary["format_failures"], {"empty": 0, "no_answer_line": 1, "hit_max_tokens": 1})
        self.assertTrue(all(m[-1]["role"] == "user" for m in seen))
        self.assertEqual(len(results), 3)

    def test_empty_rows(self):
        summary, _ = ev.evaluate([], lambda m: ("", "stop"))
        self.assertEqual(summary["accuracy"], 0.0)

    def test_load_rows_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "t.jsonl")
            path.write_text("\n".join(json.dumps(row(f"q{i}", i)) for i in range(10)) + "\n")
            self.assertEqual(len(ev.load_rows(path, limit=3)), 3)
            self.assertEqual(len(ev.load_rows(path)), 10)


if __name__ == "__main__":
    unittest.main()

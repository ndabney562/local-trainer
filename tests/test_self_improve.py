import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import self_improve as si  # noqa: E402


def row(question, answer=0):
    return {"messages": [{"role": "user", "content": question},
                         {"role": "assistant", "content": f"Gold work\nAnswer: {answer}"}]}


def fake_outputs(*texts):
    outputs = iter(texts)
    return lambda messages: (next(outputs), "stop")


class CheckerTest(unittest.TestCase):
    def test_accept_matrix(self):
        for gold, text in [
            ("5", "Work\nAnswer: 5"),
            ("14000", "Work\nAnswer: 14,000\n\n"),
            ("-3", "Answer: -3"),
            ("-3.5", "Answer: -3.50"),
            ("0.5", "Answer: .5"),
            ("5", "  Work\n  answer: $5.0  \n  "),
        ]:
            with self.subTest(text=text):
                self.assertIsNone(si.check_completion(gold, text, "stop"))

    def test_reject_matrix(self):
        for text, finish, reason in [
            ("Answer: 6", "stop", "wrong_answer"),
            ("The answer is 5", "stop", "missing_answer"),
            ("", "stop", "missing_answer"),
            ("Answer: 5\nAnswer: 5", "stop", "multiple_answers"),
            ("Answer: nope\nAnswer: 5", "stop", "multiple_answers"),
            ("Answer: 5\nMore text", "stop", "trailing_text"),
            ("Answer: 5 trailing text", "stop", "invalid_answer_line"),
            ("My Answer: 5", "stop", "missing_answer"),
            ("Answer: 5", "length", "length"),
            ("Answer: 5e1", "stop", "invalid_answer_line"),
        ]:
            with self.subTest(text=text, finish=finish):
                self.assertEqual(si.check_completion("5", text, finish), reason)

    def test_max_chars_boundary(self):
        text = "Answer: 5"
        self.assertIsNone(si.check_completion("5", text, "stop", len(text)))
        self.assertEqual(si.check_completion("5", text, "stop", len(text) - 1), "max_chars")

    def test_invalid_gold_never_passes(self):
        self.assertEqual(si.check_completion(None, "Answer: 5", "stop"), "wrong_answer")


class SelectionTest(unittest.TestCase):
    def test_dedupe_keeps_first_in_sample_order(self):
        kept, duplicates, over_limit = si.select_completions([
            "Long reasoning\nAnswer: 5", "  Answer:   5\n", "Answer: 5",
            "Other reasoning\nAnswer: 5",
        ])
        self.assertEqual(kept, ["Long reasoning\nAnswer: 5"])
        self.assertEqual((duplicates, over_limit), (1, 2))

    def test_keep_multiple_in_sample_order(self):
        kept, duplicates, over_limit = si.select_completions([
            "Longest explanation\nAnswer: 5", "Short\nAnswer: 5", "Answer: 5",
        ], 2)
        self.assertEqual(kept, ["Longest explanation\nAnswer: 5", "Short\nAnswer: 5"])
        self.assertEqual((duplicates, over_limit), (0, 1))


class RoundTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name, "nested", "round_1.jsonl")

    def test_stats_math_and_no_gold_in_prompt(self):
        answers = fake_outputs("Answer: 4", "Answer: 5", "Answer: 5", "Answer: 5",
                               "Answer: 8", "Answer: 9")
        seen = []

        def generate(messages):
            seen.append(messages)
            return answers(messages)

        stats = si.run_round([row("q1", 5), row("q2", 5), row("q3", 5)],
                             generate, self.output, k=2)
        self.assertEqual((stats["questions"], stats["samples"], stats["kept_rows"]), (3, 6, 2))
        self.assertAlmostEqual(stats["pass_at_1"], 1 / 3)
        self.assertAlmostEqual(stats["pass_at_k"], 2 / 3)
        self.assertEqual(stats["rejected"]["wrong_answer"], 3)
        self.assertEqual(stats["rejected"]["duplicate"], 1)
        self.assertEqual(stats["samples"], stats["kept_rows"] + sum(stats["rejected"].values()))
        self.assertTrue(all(len(messages) == 1 and messages[0]["role"] == "user"
                            for messages in seen))
        saved = list(si.load_rows(self.output))
        self.assertEqual(saved[0], row("q1", 5) | {"messages": [
            {"role": "user", "content": "q1"}, {"role": "assistant", "content": "Answer: 5"}]})
        self.assertEqual(json.loads(self.output.with_suffix(".stats.json").read_text()), stats)
        self.assertGreaterEqual(stats["seconds"], 0)
        self.assertIsNone(stats["peak_memory_gb"])

    def test_resume_skips_existing_prompt(self):
        si.run_round([row("q1")], si.dry_generate, self.output, k=1)
        generate = Mock(return_value=("Answer: 0", "stop"))
        stats = si.run_round([row("q1", 100), row("q2")], generate, self.output, k=1)
        generate.assert_called_once_with([{"role": "user", "content": "q2"}])
        self.assertEqual((stats["questions"], stats["skipped_questions"], stats["existing_rows"]),
                         (1, 1, 1))
        self.assertEqual(len(list(si.load_rows(self.output))), 2)

    def test_all_skipped_has_zero_rates(self):
        si.run_round([row("q1")], si.dry_generate, self.output, k=1)
        generate = Mock(side_effect=AssertionError("must skip"))
        stats = si.run_round([row("q1")], generate, self.output)
        self.assertEqual((stats["questions"], stats["samples"], stats["kept_rows"]), (0, 0, 0))
        self.assertEqual((stats["pass_at_1"], stats["pass_at_k"]), (0, 0))

    def test_flush_survives_interruption(self):
        def generate(messages):
            if messages[0]["content"] == "q2":
                self.assertEqual(len(list(si.load_rows(self.output))), 1)
                self.assertEqual(json.loads(self.output.with_suffix(".stats.json").read_text())
                                 ["questions"], 1)
                raise RuntimeError("simulated interruption")
            return "Answer: 0", "stop"

        with self.assertRaisesRegex(RuntimeError, "interruption"):
            si.run_round([row("q1"), row("q2")], generate, self.output, k=1)
        stats = si.run_round([row("q1"), row("q2")], si.dry_generate, self.output, k=1)
        self.assertEqual(stats["skipped_questions"], 1)
        self.assertEqual(len(list(si.load_rows(self.output))), 2)

    def test_resume_output_without_final_newline(self):
        self.output.parent.mkdir(parents=True)
        self.output.write_text(json.dumps(row("q1")), encoding="utf-8")
        si.run_round([row("q1"), row("q2")], si.dry_generate, self.output, k=1)
        self.assertEqual(len(list(si.load_rows(self.output))), 2)

    def test_first_written_and_limit_counted(self):
        stats = si.run_round([row("q1", 5)], fake_outputs(
            "Detailed reasoning\nAnswer: 5", "Answer: 5", "Short\nAnswer: 5"), self.output, k=3)
        self.assertEqual(stats["rejected"]["keep_limit"], 2)
        self.assertEqual(list(si.load_rows(self.output))[0]["messages"][-1]["content"],
                         "Detailed reasoning\nAnswer: 5")

    def test_sometimes_right_questions_keep_more(self):
        outputs = fake_outputs(
            "a\nAnswer: 5", "b\nAnswer: 5", "c\nAnswer: 5",      # q1: always right
            "a\nAnswer: 5", "b\nAnswer: 9", "c\nAnswer: 5",      # q2: sometimes right
            "a\nAnswer: 8", "b\nAnswer: 9", "c\nAnswer: 7")      # q3: never right
        stats = si.run_round([row(q, 5) for q in ("q1", "q2", "q3")], outputs, self.output, k=3)
        kept = [r["messages"][0]["content"] for r in si.load_rows(self.output)]
        self.assertEqual(kept, [row("q1")["messages"][0]["content"]] + [row("q2")["messages"][0]["content"]] * 2)
        self.assertEqual((stats["solved_all"], stats["solved_some"], stats["solved_none"]), (1, 1, 1))
        self.assertEqual(stats["samples"], stats["kept_rows"] + sum(stats["rejected"].values()))

    def test_batches_match_one_at_a_time(self):
        texts = ["a\nAnswer: 5", "Answer: 9", "b\nAnswer: 5", "c\nAnswer: 5", "Answer: 1", "Answer: 2"]
        rows = [row(q, 5) for q in ("q1", "q2", "q1", "q3")]
        one = si.run_round(rows, fake_outputs(*texts), self.output, k=2)
        source, sizes = fake_outputs(*texts), []

        def batch(prompts, k):
            sizes.append(len(prompts))
            return [[source(p) for _ in range(k)] for p in prompts]

        other = self.output.with_name("batched.jsonl")
        many = si.run_round(rows, None, other, k=2, generate_batch_fn=batch, batch_size=2)
        self.assertEqual(sizes, [2, 1])
        self.assertEqual(other.read_text(), self.output.read_text())
        for key in ("kept_rows", "skipped_questions", "rejected", "solved_some", "pass_at_1"):
            self.assertEqual(one[key], many[key])

    def test_wrong_batch_size_from_generator_stops(self):
        with self.assertRaises(ValueError):
            si.run_round([row("q1")], None, self.output, k=2, generate_batch_fn=lambda p, k: [[("x", "stop")]])

    def test_half_written_last_line_is_dropped_on_resume(self):
        si.run_round([row("q1")], si.dry_generate, self.output, k=1)
        whole = self.output.read_text()
        self.output.write_text(whole + '{"messages": [{"ro')
        stats = si.run_round([row("q1"), row("q2")], si.dry_generate, self.output, k=1)
        self.assertEqual((stats["questions"], stats["skipped_questions"]), (1, 1))
        self.assertTrue(self.output.read_text().startswith(whole))
        self.assertEqual(len(list(si.load_rows(self.output))), 2)

    def test_empty_input_and_optional_peak_memory(self):
        stats = si.run_round([], si.dry_generate, self.output, peak_memory_fn=lambda: 1.23)
        self.assertTrue(self.output.is_file())
        self.assertEqual(stats["peak_memory_gb"], 1.23)
        self.assertEqual((stats["questions"], stats["pass_at_1"], stats["pass_at_k"]), (0, 0, 0))

    def test_start_limit_count_nonempty_rows(self):
        source = Path(self.temp.name, "input.jsonl")
        source.write_text("\n" + "\n\n".join(json.dumps(row(f"q{i}")) for i in range(5)))
        self.assertEqual(list(si.load_rows(source, start=2, limit=1)), [row("q2")])
        self.assertEqual(list(si.load_rows(source, limit=0)), [])

    def test_duplicate_input_questions_sampled_once_when_kept(self):
        stats = si.run_round([row("q1"), row("q1")], si.dry_generate, self.output, k=1)
        self.assertEqual((stats["questions"], stats["skipped_questions"]), (1, 1))

    def test_no_kept_solution_is_retried(self):
        si.run_round([row("q1")], fake_outputs("Answer: 1"), self.output, k=1)
        stats = si.run_round([row("q1")], si.dry_generate, self.output, k=1)
        self.assertEqual((stats["questions"], stats["kept_rows"]), (1, 1))


class GeneratorTest(unittest.TestCase):
    def test_sampling_adapter_seed_and_streamed_finish(self):
        # Fake modules verify the real-backend wiring without importing MLX.
        mx = ModuleType("mlx.core")
        mx.random = SimpleNamespace(seed=Mock())
        mx.get_peak_memory = Mock(return_value=2_000_000_000)
        mlx = ModuleType("mlx")
        mlx.core = mx
        lm = ModuleType("mlx_lm")
        tokenizer = SimpleNamespace(apply_chat_template=Mock(return_value="prompt"))
        model = object()
        lm.load = Mock(return_value=(model, tokenizer))
        lm.stream_generate = Mock(return_value=iter([
            SimpleNamespace(text="Answer: ", finish_reason=None),
            SimpleNamespace(text="5", finish_reason="length"),
        ]))
        sample = ModuleType("mlx_lm.sample_utils")
        sampler = object()
        sample.make_sampler = Mock(return_value=sampler)
        with patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mx, "mlx_lm": lm,
                                      "mlx_lm.sample_utils": sample}):
            generate, peak = si.make_mlx_generate("model", "adapter", 17, 0.6, 0.9, 123)
            self.assertEqual(generate([{"role": "user", "content": "q"}]), ("Answer: 5", "length"))
            self.assertEqual(peak(), 2.0)
        mx.random.seed.assert_called_once_with(123)
        lm.load.assert_called_once_with("model", adapter_path="adapter")
        sample.make_sampler.assert_called_once_with(temp=0.6, top_p=0.9)
        lm.stream_generate.assert_called_once_with(model, tokenizer, "prompt", max_tokens=17,
                                                   sampler=sampler)


class CliTest(unittest.TestCase):
    def test_dry_run_writes_files_without_mlx(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "input.jsonl")
            source.write_text("\n".join(json.dumps(row(f"q{i}")) for i in range(3)))
            # Block every MLX import in the subprocess, even if installed.
            Path(tmp, "sitecustomize.py").write_text(
                "import sys\n"
                "class BlockMLX:\n"
                "    def find_spec(self, fullname, path=None, target=None):\n"
                "        if fullname.split('.')[0] in ('mlx', 'mlx_lm'):\n"
                "            raise AssertionError('dry-run imported MLX')\n"
                "sys.meta_path.insert(0, BlockMLX())\n")
            result = subprocess.run([
                sys.executable, str(Path(si.__file__).resolve()), "--input", str(source),
                "--round", "3", "--dry-run", "--start", "1", "--limit", "1",
            ], cwd=tmp, env={**os.environ, "PYTHONPATH": tmp}, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            output = Path(tmp, "data/raw/self_improve/round_3.jsonl")
            stats = json.loads(output.with_suffix(".stats.json").read_text())
            self.assertEqual((stats["samples"], stats["kept_rows"]), (4, 1))
            self.assertEqual((stats["pass_at_1"], stats["pass_at_k"]), (1, 1))
            self.assertEqual(list(si.load_rows(output))[0]["messages"][0]["content"], "q1")
            self.assertEqual((stats["temperature"], stats["top_p"], stats["max_tokens"]),
                             (0.7, 0.95, 512))
            self.assertTrue(stats["dry_run"])

    def test_invalid_flags_rejected_before_model_load(self):
        for flags in [("--k", "0"), ("--start", "-1"), ("--limit", "-1"),
                      ("--temperature", "-0.1"), ("--top-p", "1.1"),
                      ("--max-tokens", "0"), ("--keep-per-question", "0")]:
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with patch.object(si, "make_mlx_generate") as factory:
                    with self.assertRaises(SystemExit) as error:
                        si.main(["--round", "1", *flags])
                    self.assertEqual(error.exception.code, 2)
                    factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()

import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import compare as cmp  # noqa: E402
import evaluate as ev  # noqa: E402


def reports(b=0, c=10, n=100):
    """Synthetic pairs: b losses, c gains, all remaining pairs both wrong."""
    def report(correct):
        return {"rows": [{"index": i, "correct": value, "empty": False,
                          "no_answer_line": False, "hit_max_tokens": False}
                         for i, value in enumerate(correct)]}
    return (report([True] * b + [False] * (n - b)),
            report([False] * b + [True] * c + [False] * (n - b - c)))


class McNemarTest(unittest.TestCase):
    def test_known_values(self):
        for b, c, expected in ((0, 10, 0.001953125), (5, 5, 1.0), (0, 0, 1.0)):
            with self.subTest(b=b, c=c):
                self.assertEqual(cmp.mcnemar_exact(b, c), expected)
                self.assertEqual(cmp.mcnemar_exact(c, b), expected)

    def test_large_counts_do_not_overflow(self):
        self.assertEqual(cmp.mcnemar_exact(1000, 1000), 1.0)


class CompareTest(unittest.TestCase):
    def test_promote_and_metrics(self):
        result = cmp.compare_reports(*reports(b=2, c=18))
        self.assertEqual(result["decision"], "promote")
        self.assertEqual(result["base"]["accuracy"], 2.0)
        self.assertEqual(result["tuned"]["accuracy"], 18.0)
        self.assertEqual((result["b"], result["c"], result["delta_points"]), (2, 18, 16.0))
        margin = 100 * 1.959963984540054 * math.sqrt((0.20 - 0.16 ** 2) / 100)
        lo, hi = result["paired_accuracy_difference_ci95_points"]
        self.assertAlmostEqual(lo, 16 - margin)
        self.assertAlmostEqual(hi, 16 + margin)
        self.assertIn("d=(c-b)/n", result["ci_formula"])

    def test_reject_delta_only(self):
        result = cmp.compare_reports(*reports(c=10, n=1000))
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(len(result["reasons"]), 1)
        self.assertIn("min-delta", result["reasons"][0])

    def test_reject_significance_only(self):
        result = cmp.compare_reports(*reports(b=5, c=10))
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(len(result["reasons"]), 1)
        self.assertIn("alpha", result["reasons"][0])

    def test_reject_format_only(self):
        base, tuned = reports()
        tuned["rows"][-1].update(empty=True, no_answer_line=True, hit_max_tokens=True)
        result = cmp.compare_reports(base, tuned)
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(len(result["reasons"]), 1)
        self.assertIn("format-slack", result["reasons"][0])
        self.assertEqual(result["tuned"]["format_failures"], 1)
        self.assertEqual(result["tuned"]["format_failure_rate"], 1.0)

    def test_all_rejection_reasons_reported(self):
        base, tuned = reports(b=5, c=5)
        tuned["rows"][-1]["empty"] = True
        result = cmp.compare_reports(base, tuned)
        self.assertEqual(len(result["reasons"]), 3)
        self.assertEqual(result["mcnemar_p_value"], 1.0)

    def test_threshold_boundaries(self):
        base, tuned = reports(c=10, n=200)
        tuned["rows"][-1]["hit_max_tokens"] = True
        self.assertEqual(cmp.compare_reports(base, tuned)["decision"], "promote")
        result = cmp.compare_reports(base, tuned, alpha=0.001953125)
        self.assertEqual(result["decision"], "reject")
        self.assertIn("alpha", result["reasons"][0])

    def test_identical_results_and_single_question(self):
        for n in (1, 100):
            result = cmp.compare_reports(*reports(c=0, n=n))
            self.assertEqual(result["mcnemar_p_value"], 1.0)
            self.assertEqual(result["paired_accuracy_difference_ci95_points"], [0.0, 0.0])
            self.assertEqual(result["decision"], "reject")

    def test_pair_by_index_with_reordered_rows(self):
        base, tuned = reports(b=2, c=18)
        expected = cmp.compare_reports(base, tuned)
        tuned["rows"].reverse()
        self.assertEqual(cmp.compare_reports(base, tuned), expected)

    def test_pair_by_id_preferred_over_index(self):
        base, tuned = reports()
        for report in (base, tuned):
            for row in report["rows"]:
                row["id"] = f"question-{row['index']}"
        for row in tuned["rows"]:
            row["index"] += 1000
        tuned["rows"].reverse()
        self.assertEqual(cmp.compare_reports(base, tuned)["c"], 10)

    def test_mismatched_question_sets(self):
        for field in ("index", "id"):
            base, tuned = reports()
            if field == "id":
                for report in (base, tuned):
                    for row in report["rows"]:
                        row["id"] = str(row["index"])
            tuned["rows"][-1][field] = 999
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "question sets differ"):
                cmp.compare_reports(base, tuned)

    def test_invalid_reports(self):
        base, tuned = reports()
        duplicate = copy.deepcopy(tuned)
        duplicate["rows"].append(duplicate["rows"][0])
        missing_flag = copy.deepcopy(tuned)
        del missing_flag["rows"][0]["correct"]
        numeric_flag = copy.deepcopy(tuned)
        numeric_flag["rows"][0]["empty"] = 0
        for invalid in ([], {}, {"rows": []}, {"rows": [None]}, duplicate,
                        missing_flag, numeric_flag, {"rows": [{"correct": True}]}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                cmp.compare_reports(base, invalid)

    def test_invalid_thresholds(self):
        for kwargs in ({"alpha": 0}, {"alpha": 2}, {"alpha": float("nan")},
                       {"min_delta": -1}, {"min_delta": float("inf")},
                       {"format_slack": -1}, {"format_slack": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                cmp.compare_reports(*reports(), **kwargs)

    def test_actual_evaluate_schema_ignores_summary_rounding(self):
        rows = [{"messages": [{"role": "user", "content": "synthetic prompt"},
                              {"role": "assistant", "content": "Answer: 1"}]}] * 10
        base_summary, base_rows = ev.evaluate(rows, lambda _: ("Answer: 0", "stop"))
        tuned_summary, tuned_rows = ev.evaluate(rows, lambda _: ("Answer: 1", "stop"))
        base = {**base_summary, "rows": base_rows, "accuracy": 999}
        tuned = {**tuned_summary, "rows": tuned_rows, "accuracy": -999}
        self.assertEqual(cmp.compare_reports(base, tuned)["delta_points"], 100.0)


class CLITest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name, "base.json")
        self.tuned = Path(self.tmp.name, "tuned.json")
        self.output = Path(self.tmp.name, "nested", "comparison.json")

    def run_cli(self, base, tuned, *extra):
        self.base.write_text(json.dumps(base), encoding="utf-8")
        self.tuned.write_text(json.dumps(tuned), encoding="utf-8")
        return self.invoke(*extra)

    def invoke(self, *extra):
        return subprocess.run([sys.executable, cmp.__file__, "--base", str(self.base),
                               "--tuned", str(self.tuned), "--output", str(self.output),
                               *extra], capture_output=True, text=True)

    def test_promote_exit_zero_and_json(self):
        proc = self.run_cli(*reports())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(self.output.read_text())
        self.assertEqual(result, cmp.compare_reports(*reports()))
        self.assertIn("PROMOTE", proc.stdout)
        self.assertIn("Accuracy (%)", proc.stdout)

    def test_reject_exit_one_and_custom_flags(self):
        proc = self.run_cli(*reports(), "--min-delta", "11", "--alpha", "0.01", "--format-slack", "0")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        result = json.loads(self.output.read_text())
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(result["thresholds"], {"min_delta": 11, "alpha": 0.01, "format_slack": 0})
        self.assertIn("min-delta", proc.stdout)

    def test_input_error_exit_two(self):
        base, tuned = reports()
        tuned["rows"].pop()
        proc = self.run_cli(base, tuned)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("question sets differ", proc.stderr)
        self.assertFalse(self.output.exists())

    def test_bad_json_missing_file_and_invalid_encoding(self):
        self.run_cli(*reports())
        for contents in (b"{", b"\xff", None):
            if contents is None:
                self.base.unlink()
            else:
                self.base.write_bytes(contents)
            with self.subTest(contents=contents):
                proc = self.invoke()
                self.assertEqual(proc.returncode, 2)
                self.assertIn("error:", proc.stderr)

    def test_bad_arguments_exit_two(self):
        for args in (("--alpha", "nan"), ("--format-slack", "-1"), ("--min-delta", "invalid")):
            with self.subTest(args=args):
                self.assertEqual(self.run_cli(*reports(), *args).returncode, 2)

    def test_output_cannot_overwrite_input(self):
        self.run_cli(*reports())
        before = self.base.read_bytes()
        proc = self.invoke("--output", str(self.base))
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(self.base.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()

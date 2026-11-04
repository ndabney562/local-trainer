#!/usr/bin/env python3
"""Compare paired evaluate.py reports and decide whether to promote an adapter.

Accuracy, deltas, format rates, and confidence bounds are in percentage points.
The 95% CI is the approximate paired Wald interval: let D_i = tuned_i - base_i
in {-1, 0, 1}, d = (c-b)/n and q = (b+c)/n. Then
SE(d) = sqrt((q - d**2)/n), and CI = 100 * (d +/- 1.959963984540054 * SE).
This uses the empirical variance of the paired differences, not independent
accuracy variances. Bounds are not clipped; the approximation can be poor for
small samples or few discordant pairs. The CI does not gate promotion.
"""

import argparse
import json
import math
import sys
from pathlib import Path


FORMAT_CHECKS = ("empty", "no_answer_line", "hit_max_tokens")
CI_FORMULA = "100 * (d +/- 1.959963984540054 * sqrt(((b+c)/n - d**2)/n)), d=(c-b)/n"


def mcnemar_exact(b, c):
    """Exact two-sided binomial test on discordant pairs (stdlib only)."""
    if any(type(value) is not int or value < 0 for value in (b, c)):
        raise ValueError("discordant counts must be nonnegative integers")
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, (2 * sum(math.comb(n, k) for k in range(min(b, c) + 1))) / (1 << n))


def paired_ci95(b, c, n):
    """Return the paired Wald interval in points; see the module formula."""
    d = (c - b) / n
    se = math.sqrt(max(0.0, (b + c) / n - d * d) / n)
    return [100 * (d - 1.959963984540054 * se),
            100 * (d + 1.959963984540054 * se)]


def index_rows(report, label):
    """Validate rows and key by explicit id when present, otherwise index."""
    if not isinstance(report, dict) or not isinstance(report.get("rows"), list):
        raise ValueError(f"{label}: expected an object with a rows list")
    if not report["rows"]:
        raise ValueError(f"{label}: rows must not be empty")
    indexed = {}
    for position, row in enumerate(report["rows"]):
        where = f"{label}: row {position}"
        if not isinstance(row, dict):
            raise ValueError(f"{where}: expected an object")
        field = "id" if "id" in row else "index"
        identity = row.get(field)
        if type(identity) not in (str, int) or (field == "index" and
                (type(identity) is not int or identity < 0)):
            raise ValueError(f"{where}: missing or invalid {field}")
        key = (field, identity)
        if key in indexed:
            raise ValueError(f"{where}: duplicate {field} {identity!r}")
        for flag in ("correct", *FORMAT_CHECKS):
            if type(row.get(flag)) is not bool:
                raise ValueError(f"{where}: {flag} must be a boolean")
        indexed[key] = row
    return indexed


def compare_reports(base, tuned, min_delta=5.0, alpha=0.05, format_slack=0.5):
    """Compute metrics from rows (never trust rounded report summaries)."""
    if not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("min-delta must be finite and nonnegative")
    if not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("alpha must be finite and in (0, 1]")
    if not math.isfinite(format_slack) or format_slack < 0:
        raise ValueError("format-slack must be finite and nonnegative")
    base_rows = index_rows(base, "base")
    tuned_rows = index_rows(tuned, "tuned")
    if base_rows.keys() != tuned_rows.keys():
        missing = base_rows.keys() - tuned_rows.keys()
        extra = tuned_rows.keys() - base_rows.keys()
        raise ValueError(f"question sets differ: missing from tuned={sorted(missing, key=repr)!r}; "
                         f"extra in tuned={sorted(extra, key=repr)!r}")
    n = len(base_rows)

    def metrics(rows):
        correct = sum(row["correct"] for row in rows.values())
        failures = sum(any(row[flag] for flag in FORMAT_CHECKS) for row in rows.values())
        return {"correct": correct, "accuracy": 100 * correct / n,
                "format_failures": failures, "format_failure_rate": 100 * failures / n}

    base_metrics, tuned_metrics = metrics(base_rows), metrics(tuned_rows)
    b = sum(base_rows[key]["correct"] and not tuned_rows[key]["correct"] for key in base_rows)
    c = sum(not base_rows[key]["correct"] and tuned_rows[key]["correct"] for key in base_rows)
    # Compute differences directly from integer counts to avoid cancellation at thresholds.
    delta = 100 * (c - b) / n
    format_delta = 100 * (tuned_metrics["format_failures"] - base_metrics["format_failures"]) / n
    p_value = mcnemar_exact(b, c)
    reasons = []
    if delta < min_delta:
        reasons.append(f"Accuracy gain {delta:.6g} points is below min-delta {min_delta:g}.")
    if p_value >= alpha:
        reasons.append(f"McNemar p-value {p_value:.6g} is not below alpha {alpha:g}.")
    if format_delta > format_slack:
        reasons.append(f"Format-failure increase {format_delta:.6g} points exceeds "
                       f"format-slack {format_slack:g}.")
    decision = "reject" if reasons else "promote"
    if not reasons:
        reasons.append("All promotion criteria passed: accuracy gain, significance, and format slack.")
    return {"n": n, "base": base_metrics, "tuned": tuned_metrics,
            "delta_points": delta, "format_delta_points": format_delta,
            "b": b, "c": c, "mcnemar_p_value": p_value,
            "paired_accuracy_difference_ci95_points": paired_ci95(b, c, n),
            "ci_method": "Approximate paired Wald interval (unclipped)",
            "ci_formula": CI_FORMULA,
            "thresholds": {"min_delta": min_delta, "alpha": alpha, "format_slack": format_slack},
            "decision": decision, "reasons": reasons}


def print_report(report):
    print(f"Paired questions: {report['n']}")
    print(f"{'Metric':<27} {'Base':>12} {'Tuned':>12}")
    for label, key in (("Accuracy (%)", "accuracy"), ("Format failures (%)", "format_failure_rate")):
        print(f"{label:<27} {report['base'][key]:>12.4f} {report['tuned'][key]:>12.4f}")
    print(f"Accuracy delta: {report['delta_points']:+.4f} points")
    lo, hi = report["paired_accuracy_difference_ci95_points"]
    print(f"95% paired Wald CI: [{lo:.4f}, {hi:.4f}] points (approximate)")
    print(f"Discordant pairs: b={report['b']} (base right), c={report['c']} (tuned right)")
    print(f"Exact two-sided McNemar p-value: {report['mcnemar_p_value']:.10g}")
    print(f"Decision: {report['decision'].upper()}")
    for reason in report["reasons"]:
        print(f"  - {reason}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--tuned", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-delta", type=float, default=5.0, help="minimum accuracy gain in points")
    parser.add_argument("--alpha", type=float, default=0.05, help="strict p-value upper bound")
    parser.add_argument("--format-slack", type=float, default=0.5, help="allowed format-failure increase in points")
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() in (args.base.resolve(), args.tuned.resolve()):
            raise ValueError("output must not overwrite an input report")
        base = json.loads(args.base.read_text(encoding="utf-8"))
        tuned = json.loads(args.tuned.read_text(encoding="utf-8"))
        report = compare_reports(base, tuned, args.min_delta, args.alpha, args.format_slack)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print_report(report)
    return 0 if report["decision"] == "promote" else 1


if __name__ == "__main__":
    sys.exit(main())

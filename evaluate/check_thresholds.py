"""
Phase A — CI/CD Threshold Checker
===================================
Reads ragas_results.csv and fails if any metric is below threshold.
Used by GitHub Actions / CI pipelines.

Usage:
    python evaluate/check_thresholds.py --faithfulness 0.8 --relevancy 0.75
    python evaluate/check_thresholds.py  # uses defaults from config.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from config import SLO_FAITHFULNESS, SLO_RELEVANCY, SLO_CTX_PRECISION, SLO_CTX_RECALL


def check_thresholds(csv_path: str, thresholds: dict) -> bool:
    """Return True if all metrics pass their thresholds."""
    if not os.path.exists(csv_path):
        print(f"[ERROR] Results file not found: {csv_path}")
        return False

    df = pd.read_csv(csv_path)
    all_pass = True

    print("=" * 55)
    print("CI/CD THRESHOLD CHECK")
    print("=" * 55)
    print(f"{'Metric':<25} {'Score':>8} {'Threshold':>10} {'Status':>8}")
    print("-" * 55)

    for metric, threshold in thresholds.items():
        if metric not in df.columns:
            print(f"  [WARN] Column '{metric}' not found in CSV, skipping.")
            continue
        score = float(df[metric].mean())
        passed = score >= threshold
        status = "PASS ✓" if passed else "FAIL ✗"
        if not passed:
            all_pass = False
        print(f"  {metric:<23} {score:>8.4f} {threshold:>10.2f} {status:>8}")

    print("=" * 55)
    if all_pass:
        print("All thresholds passed — pipeline is production-ready.")
    else:
        print("Some thresholds FAILED — pipeline needs improvement.")
    return all_pass


def main():
    parser = argparse.ArgumentParser(description="Check RAGAS thresholds for CI/CD")
    parser.add_argument("--csv", default="ragas_results.csv", help="Path to ragas_results.csv")
    parser.add_argument("--faithfulness",      type=float, default=SLO_FAITHFULNESS)
    parser.add_argument("--relevancy",         type=float, default=SLO_RELEVANCY)
    parser.add_argument("--context-precision", type=float, default=SLO_CTX_PRECISION)
    parser.add_argument("--context-recall",    type=float, default=SLO_CTX_RECALL)
    args = parser.parse_args()

    thresholds = {
        "faithfulness":      args.faithfulness,
        "answer_relevancy":  args.relevancy,
        "context_precision": args.context_precision,
        "context_recall":    args.context_recall,
    }

    passed = check_thresholds(args.csv, thresholds)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

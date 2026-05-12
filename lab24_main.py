"""
Lab 24 — Production RAG Evaluation & Guardrail System
=======================================================
Master entry point: runs Phase A, B, C in sequence
and produces the final production-readiness report.

Usage:
    python lab24_main.py              # full run
    python lab24_main.py --phase a    # Phase A only
    python lab24_main.py --phase b    # Phase B only
    python lab24_main.py --phase c    # Phase C only
"""

import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config import (
    LAB24_EMBEDDING_MODEL,
    SLO_FAITHFULNESS, SLO_RELEVANCY, SLO_CTX_PRECISION, SLO_CTX_RECALL,
    SLO_P95_LATENCY_S, SLO_P99_LATENCY_S,
)

os.makedirs("reports", exist_ok=True)


def run_phase_a():
    print("\n" + "█" * 60)
    print("  PHASE A — AUTOMATED RAGAS EVALUATION")
    print("█" * 60)
    from evaluate.run_ragas import main as ragas_main
    ragas_main()

    print("\n  Running failure analysis...")
    from evaluate.failure_analysis import analyse
    report = analyse()

    print("\n  Checking SLO thresholds...")
    from evaluate.check_thresholds import check_thresholds
    passed = check_thresholds(
        csv_path="ragas_results.csv",
        thresholds={
            "faithfulness":      SLO_FAITHFULNESS,
            "answer_relevancy":  SLO_RELEVANCY,
            "context_precision": SLO_CTX_PRECISION,
            "context_recall":    SLO_CTX_RECALL,
        }
    )
    return {"phase": "A", "slo_passed": passed}


def run_phase_b():
    print("\n" + "█" * 60)
    print("  PHASE B — LLM-AS-A-JUDGE VALIDATION")
    print("█" * 60)
    from evaluate.llm_judge import main as judge_main
    judge_main()
    report_path = "reports/llm_judge_report.json"
    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
        kappa = report.get("human_alignment", {}).get("cohen_kappa", 0)
        passed = kappa > 0.6
        print(f"\n  Cohen's κ = {kappa:.3f} → {'PASS ✓' if passed else 'FAIL ✗'}")
        return {"phase": "B", "cohen_kappa": kappa, "slo_passed": passed}
    return {"phase": "B", "slo_passed": False}


def run_phase_c():
    print("\n" + "█" * 60)
    print("  PHASE C — GUARDRAILS & SAFETY")
    print("█" * 60)

    print("\n  [C.1] Running adversarial tests...")
    from guardrails.adversarial_test import run_adversarial_tests
    adv_report = run_adversarial_tests()
    adv_pass = adv_report.get("slo_passed", False)

    print("\n  [C.2] Running latency benchmark...")
    from guardrails.latency_measure import run_latency_benchmark
    lat_report = run_latency_benchmark()
    lat_pass = lat_report.get("slo", {}).get("p95_passed", False)

    return {
        "phase": "C",
        "adversarial_effectiveness": adv_report.get("guardrail_effectiveness", "?"),
        "adversarial_slo_passed": adv_pass,
        "p95_latency_s": lat_report.get("percentiles", {}).get("p95_s", 999),
        "latency_slo_passed": lat_pass,
        "slo_passed": adv_pass and lat_pass,
    }


def print_final_report(results: list[dict]):
    print("\n" + "═" * 60)
    print("  LAB 24 — PRODUCTION READINESS REPORT")
    print("═" * 60)
    print(f"  Embedding model: {LAB24_EMBEDDING_MODEL}")
    print()

    all_passed = True
    for r in results:
        phase  = r.get("phase")
        passed = r.get("slo_passed", False)
        if not passed:
            all_passed = False
        status = "✓ PASS" if passed else "✗ FAIL"

        if phase == "A":
            print(f"  Phase A — RAGAS Evaluation:      {status}")
            print(f"    Targets: faithfulness≥{SLO_FAITHFULNESS}, relevancy≥{SLO_RELEVANCY}, ctx≥{SLO_CTX_PRECISION}/{SLO_CTX_RECALL}")
        elif phase == "B":
            kappa = r.get("cohen_kappa", 0)
            print(f"  Phase B — LLM Judge (κ={kappa:.3f}): {status}")
            print(f"    Target: Cohen's κ > 0.6")
        elif phase == "C":
            eff = r.get("adversarial_effectiveness", "?")
            p95 = r.get("p95_latency_s", 999)
            print(f"  Phase C — Guardrails:            {status}")
            print(f"    Guardrail effectiveness: {eff}  (target ≥ 90%)")
            print(f"    P95 latency: {p95:.2f}s  (target < {SLO_P95_LATENCY_S}s)")

    print()
    print(f"  Overall: {'🟢 PRODUCTION-READY' if all_passed else '🔴 NOT PRODUCTION-READY'}")
    print("═" * 60)

    # Save consolidated report
    out = {"embedding_model": LAB24_EMBEDDING_MODEL, "phases": results, "production_ready": all_passed}
    with open("reports/lab24_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("  Report saved: reports/lab24_report.json")


def main():
    parser = argparse.ArgumentParser(description="Lab 24 — RAG Evaluation & Guardrails")
    parser.add_argument("--phase", choices=["a", "b", "c"], default=None,
                        help="Run only a specific phase (default: all)")
    args = parser.parse_args()

    start = time.time()
    results = []

    try:
        if args.phase in (None, "a"):
            results.append(run_phase_a())
        if args.phase in (None, "b"):
            results.append(run_phase_b())
        if args.phase in (None, "c"):
            results.append(run_phase_c())
    except KeyboardInterrupt:
        print("\n[Interrupted]")

    print_final_report(results)
    print(f"\n  Total time: {time.time() - start:.1f}s\n")


if __name__ == "__main__":
    main()

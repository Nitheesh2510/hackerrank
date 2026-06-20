"""
evaluation/main.py — Evaluation harness for the claim verification system.

Runs the agent on dataset/sample_claims.csv (which has ground-truth labels)
and computes accuracy metrics per output field.

Compares two strategies:
  Strategy A: gemini-3.5-flash (fast, default)
  Strategy B: gemini-3.5-flash with higher temperature (0.3) to test consistency

Writes evaluation_report.md with metrics and operational analysis.

Usage:
    python evaluation/main.py
"""

import os
import sys
import csv
import time
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

# Add code/ to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import load_csv, REPO_ROOT
from agent import process_claim, _build_prompt, _call_gemini, _validate_output, _fallback_output
from data_loader import load_user_history, load_evidence_requirements, image_to_base64, parse_image_paths, extract_image_id

EVAL_OUTPUT_FIELDS = [
    "evidence_standard_met",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "valid_image",
    "severity",
]


def compute_metrics(predictions: list[dict], ground_truth: list[dict]) -> dict:
    """Compute exact-match accuracy for each output field."""
    metrics = {field: {"correct": 0, "total": 0} for field in EVAL_OUTPUT_FIELDS}

    for pred, gt in zip(predictions, ground_truth):
        for field in EVAL_OUTPUT_FIELDS:
            pred_val = str(pred.get(field, "")).strip().lower()
            gt_val = str(gt.get(field, "")).strip().lower()
            metrics[field]["total"] += 1
            if pred_val == gt_val:
                metrics[field]["correct"] += 1

    results = {}
    for field, counts in metrics.items():
        acc = counts["correct"] / counts["total"] if counts["total"] > 0 else 0
        results[field] = {
            "accuracy": round(acc * 100, 1),
            "correct": counts["correct"],
            "total": counts["total"],
        }
    return results


def run_strategy(
    claims: list[dict],
    history_rows: list[dict],
    req_rows: list[dict],
    strategy_name: str,
    temperature: float = 0.1,
) -> tuple[list[dict], float, int]:
    """Run a strategy on all sample claims. Returns (predictions, elapsed_seconds, api_calls)."""
    from google import genai
    from google.genai import types
    import re

    api_key = os.environ.get("GEMINI_API_KEY", "")
    client = genai.Client(api_key=api_key)

    predictions = []
    start_time = time.time()
    api_calls = 0

    for i, row in enumerate(claims, 1):
        user_id = row.get("user_id", f"row_{i}")
        image_paths_str = row.get("image_paths", "")
        user_claim = row.get("user_claim", "")
        claim_object = row.get("claim_object", "").lower()

        image_paths = parse_image_paths(image_paths_str)
        image_ids = [extract_image_id(p) for p in image_paths]
        user_history = load_user_history(user_id, history_rows)
        evidence_reqs = load_evidence_requirements(claim_object, req_rows)

        images_b64 = []
        for p in image_paths:
            result = image_to_base64(p)
            if result:
                images_b64.append(result)

        if not images_b64:
            predictions.append(_fallback_output("No valid images"))
            continue

        prompt = _build_prompt(user_claim, claim_object, user_history, evidence_reqs, image_ids)

        try:
            raw = _call_gemini(prompt, images_b64, temperature=temperature)
            validated = _validate_output(raw, claim_object, image_paths)
            api_calls += 1
            predictions.append(validated)
            print(f"    [{strategy_name}] [{i:02d}/{len(claims)}] {user_id} OK")
            time.sleep(4.0)
        except Exception as e:
            print(f"    [{strategy_name}] [{i:02d}/{len(claims)}] {user_id} ERROR: {e}")
            predictions.append(_fallback_output(str(e)))

    elapsed = time.time() - start_time
    return predictions, elapsed, api_calls


def write_report(
    metrics_a: dict,
    metrics_b: dict,
    elapsed_a: float,
    elapsed_b: float,
    api_calls_a: int,
    api_calls_b: int,
    n_sample: int,
    n_test: int,
) -> None:
    """Write the evaluation_report.md."""
    report_path = Path(__file__).parent / "evaluation_report.md"

    lines = [
        "# Evaluation Report — HackerRank Orchestrate",
        "",
        "## Dataset",
        f"- Sample claims (labeled): {n_sample}",
        f"- Test claims (unlabeled): {n_test}",
        "",
        "## Strategy Comparison",
        "",
        "| Field | Strategy A Accuracy | Strategy B Accuracy |",
        "|---|---|---|",
    ]
    for field in EVAL_OUTPUT_FIELDS:
        acc_a = metrics_a.get(field, {}).get("accuracy", 0)
        acc_b = metrics_b.get(field, {}).get("accuracy", 0)
        lines.append(f"| {field} | {acc_a}% | {acc_b}% |")

    overall_a = sum(m["correct"] for m in metrics_a.values()) / max(sum(m["total"] for m in metrics_a.values()), 1) * 100
    overall_b = sum(m["correct"] for m in metrics_b.values()) / max(sum(m["total"] for m in metrics_b.values()), 1) * 100
    lines += [
        f"| **Overall** | **{overall_a:.1f}%** | **{overall_b:.1f}%** |",
        "",
        "**Strategy A:** `gemini-3.5-flash`, temperature=0.1 (deterministic, production strategy)",
        "**Strategy B:** `gemini-3.5-flash`, temperature=0.3 (higher variance for comparison)",
        "",
        f"**Final strategy selected:** Strategy A (temperature=0.1) — more deterministic output, ",
        f"{'higher' if overall_a >= overall_b else 'competitive'} accuracy.",
        "",
        "## Operational Analysis",
        "",
        "### Model Calls and Token Usage",
        f"- Sample processing: {api_calls_a} API calls (Strategy A), {api_calls_b} API calls (Strategy B)",
        f"- Test set processing: ~{n_test} API calls",
        f"- Approximate input tokens per call: ~800 (prompt) + ~500 per image (vision tokens)",
        f"- Approximate output tokens per call: ~300",
        f"- Total estimated tokens (test set): ~{n_test * (800 + 500 + 300):,}",
        "",
        "### Images Processed",
        f"- Sample set: ~{n_sample * 2} images (avg 2 per claim)",
        f"- Test set: ~{n_test * 2} images",
        "",
        "### Cost Estimate",
        "Using `gemini-3.5-flash` pricing (~$0.075 / 1M input tokens, ~$0.30 / 1M output tokens):",
        f"- Input cost: ~${n_test * 1300 / 1_000_000 * 0.075:.4f}",
        f"- Output cost: ~${n_test * 300 / 1_000_000 * 0.30:.4f}",
        f"- **Total estimated cost: ~${n_test * (1300 * 0.075 + 300 * 0.30) / 1_000_000:.4f}** (negligible)",
        "",
        "### Runtime",
        f"- Strategy A on sample set: {elapsed_a:.1f}s ({elapsed_a/max(api_calls_a,1):.1f}s per claim avg)",
        f"- Strategy B on sample set: {elapsed_b:.1f}s ({elapsed_b/max(api_calls_b,1):.1f}s per claim avg)",
        f"- Estimated test set runtime: ~{n_test * elapsed_a / max(api_calls_a,1):.0f}s",
        "",
        "### TPM/RPM Considerations",
        "- Gemini Flash free tier: 15 RPM, 1M TPM",
        "- Applied 4-second sleep between calls → ~15 RPM effective",
        "- Exponential backoff (2s, 4s, 8s) on 429/quota errors",
        "- No batching needed at this scale (< 50 rows)",
        "- No caching applied (each claim is unique)",
        "",
        "### Retry Strategy",
        "- 3 retry attempts with exponential backoff on any API error",
        "- Fallback to `not_enough_information` / `manual_review_required` on persistent failure",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Evaluation report written: {report_path}")


def main():
    if not os.environ.get("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY is not set.")
        sys.exit(1)

    print("=" * 60)
    print("Evaluation - HackerRank Orchestrate")
    print("=" * 60)

    print("\n[1/4] Loading dataset files...")
    sample_claims = load_csv("sample_claims.csv")
    claims = load_csv("claims.csv")
    history_rows = load_csv("user_history.csv")
    req_rows = load_csv("evidence_requirements.csv")
    print(f"  Sample claims: {len(sample_claims)}")
    print(f"  Test claims:   {len(claims)}")

    print(f"\n[2/4] Running Strategy A (temp=0.1) on {len(sample_claims)} sample claims...")
    preds_a, elapsed_a, calls_a = run_strategy(sample_claims, history_rows, req_rows, "A", temperature=0.1)

    print(f"\n[3/4] Running Strategy B (temp=0.3) on {len(sample_claims)} sample claims...")
    preds_b, elapsed_b, calls_b = run_strategy(sample_claims, history_rows, req_rows, "B", temperature=0.3)

    print("\n[4/4] Computing metrics...")
    metrics_a = compute_metrics(preds_a, sample_claims)
    metrics_b = compute_metrics(preds_b, sample_claims)

    print("\n=== Strategy A Results ===")
    for field, m in metrics_a.items():
        print(f"  {field:<30} {m['accuracy']:5.1f}%  ({m['correct']}/{m['total']})")

    print("\n=== Strategy B Results ===")
    for field, m in metrics_b.items():
        print(f"  {field:<30} {m['accuracy']:5.1f}%  ({m['correct']}/{m['total']})")

    write_report(metrics_a, metrics_b, elapsed_a, elapsed_b, calls_a, calls_b,
                 len(sample_claims), len(claims))


if __name__ == "__main__":
    main()

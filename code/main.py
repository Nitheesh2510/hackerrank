"""
main.py — Entry point for the HackerRank Orchestrate damage claim verification system.

Reads dataset/claims.csv, processes each claim using the VLM agent, and writes output.csv.

Usage:
    python main.py

Environment:
    GEMINI_API_KEY — required. Set in .env or as an environment variable.

Output:
    output.csv in the repo root (one row per row in claims.csv)
"""

import os
import sys
import csv
import time
from pathlib import Path
from dotenv import load_dotenv

# Load .env from same directory as this script
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# Add code/ to path so agent and data_loader can be imported
sys.path.insert(0, str(Path(__file__).parent))

from data_loader import load_csv, REPO_ROOT
from agent import process_claim

# ── Output column order (must match problem_statement.md exactly) ──────────
OUTPUT_COLUMNS = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]


def main():
    # ── Verify API key ─────────────────────────────────────────────────────
    if not os.environ.get("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY is not set. Add it to code/.env or set as env var.")
        sys.exit(1)

    print("=" * 60)
    print("HackerRank Orchestrate - Damage Claim Verification System")
    print("=" * 60)

    # ── Load data ──────────────────────────────────────────────────────────
    print("\n[1/3] Loading dataset files...")
    claims = load_csv("claims.csv")
    history_rows = load_csv("user_history.csv")
    req_rows = load_csv("evidence_requirements.csv")
    print(f"  Claims to process   : {len(claims)}")
    print(f"  User history rows   : {len(history_rows)}")
    print(f"  Evidence req rows   : {len(req_rows)}")

    # ── Process claims ─────────────────────────────────────────────────────
    print(f"\n[2/3] Processing claims (this may take a few minutes)...")
    start_time = time.time()
    results = []

    for i, row in enumerate(claims, 1):
        user_id = row.get("user_id", f"row_{i}")
        claim_object = row.get("claim_object", "unknown")
        image_paths = row.get("image_paths", "")
        num_images = len([p for p in image_paths.split(";") if p.strip()])
        print(f"  [{i:02d}/{len(claims):02d}] {user_id} | {claim_object} | {num_images} image(s)")

        output = process_claim(row, history_rows, req_rows)

        result_row = {
            "user_id": row.get("user_id", ""),
            "image_paths": row.get("image_paths", ""),
            "user_claim": row.get("user_claim", ""),
            "claim_object": row.get("claim_object", ""),
            **output,
        }
        results.append(result_row)

    elapsed = time.time() - start_time
    print(f"\n  Done. {len(results)} claims processed in {elapsed:.1f}s.")

    # ── Write output.csv ───────────────────────────────────────────────────
    output_path = REPO_ROOT / "output.csv"
    print(f"\n[3/3] Writing {output_path} ...")
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for row in results:
            writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})

    print(f"  output.csv written: {len(results)} rows, {len(OUTPUT_COLUMNS)} columns.")
    print("\nDone! Submit output.csv along with code.zip and log.txt.")


if __name__ == "__main__":
    main()

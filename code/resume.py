"""
resume.py — Resume processing only failed/fallback rows in output.csv.

Use this after re-enabling API quota to fill in rows that failed during main.py.
Reads the existing output.csv, identifies rows with fallback output (claim_status_justification
starts with 'Agent error' or 'No valid images'), reprocesses them, and rewrites output.csv.

Usage:
    python code/resume.py
"""

import os
import sys
import csv
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

sys.path.insert(0, str(Path(__file__).parent))

from data_loader import load_csv, REPO_ROOT
from agent import process_claim

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part",
    "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity",
]

FALLBACK_MARKERS = ["Agent error after", "No valid images"]


def is_fallback(row: dict) -> bool:
    justification = row.get("claim_status_justification", "")
    reason = row.get("evidence_standard_met_reason", "")
    return any(m in justification or m in reason for m in FALLBACK_MARKERS)


def main():
    if not os.environ.get("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY is not set.")
        sys.exit(1)

    output_path = REPO_ROOT / "output.csv"
    if not output_path.exists():
        print("ERROR: output.csv not found. Run code/main.py first.")
        sys.exit(1)

    print("=" * 60)
    print("Resume - Reprocessing failed rows in output.csv")
    print("=" * 60)

    # Load existing output
    with open(output_path, newline="", encoding="utf-8") as f:
        existing_rows = list(csv.DictReader(f))

    fallback_indices = [i for i, r in enumerate(existing_rows) if is_fallback(r)]
    print(f"\nTotal rows: {len(existing_rows)}")
    print(f"Fallback rows to reprocess: {len(fallback_indices)}")

    if not fallback_indices:
        print("No fallback rows found. All rows already have valid output!")
        return

    # Load dataset
    claims = load_csv("claims.csv")
    history_rows = load_csv("user_history.csv")
    req_rows = load_csv("evidence_requirements.csv")

    # Build a lookup from user_id+image_paths -> claims row
    claim_lookup = {
        (r.get("user_id", ""), r.get("image_paths", "")): r
        for r in claims
    }

    # Reprocess fallback rows
    fixed = 0
    for idx in fallback_indices:
        row = existing_rows[idx]
        key = (row.get("user_id", ""), row.get("image_paths", ""))
        claim_row = claim_lookup.get(key)
        if claim_row is None:
            # Try matching by user_id only
            claim_row = next(
                (c for c in claims if c.get("user_id") == row.get("user_id")), None
            )

        if claim_row is None:
            print(f"  [{idx+1}] SKIP — claim row not found for {row.get('user_id')}")
            continue

        user_id = row.get("user_id")
        claim_object = row.get("claim_object", "unknown")
        num_images = len([p for p in row.get("image_paths","").split(";") if p.strip()])
        print(f"  [{fixed+1}/{len(fallback_indices)}] {user_id} | {claim_object} | {num_images} image(s)")

        output = process_claim(claim_row, history_rows, req_rows)
        existing_rows[idx] = {
            "user_id": row.get("user_id", ""),
            "image_paths": row.get("image_paths", ""),
            "user_claim": row.get("user_claim", ""),
            "claim_object": row.get("claim_object", ""),
            **output,
        }
        fixed += 1

    # Rewrite output.csv
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for row in existing_rows:
            writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})

    still_fallback = sum(1 for r in existing_rows if is_fallback(r))
    print(f"\nFixed {fixed} rows. Remaining fallbacks: {still_fallback}")
    print(f"output.csv updated: {len(existing_rows)} rows.")


if __name__ == "__main__":
    main()

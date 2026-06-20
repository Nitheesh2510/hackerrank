"""
data_loader.py — CSV and image loading utilities for the claim verification system.
"""

import os
import base64
import csv
from pathlib import Path
from typing import Optional


# ── Repo root (one level above code/) ──────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"


def load_csv(filename: str) -> list[dict]:
    """Load a CSV file from the dataset directory and return a list of dicts."""
    filepath = DATASET_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset file not found: {filepath}")
    rows = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def load_user_history(user_id: str, history_rows: list[dict]) -> Optional[dict]:
    """Return the history row for a given user_id, or None if not found."""
    for row in history_rows:
        if row.get("user_id", "").strip() == user_id.strip():
            return row
    return None


def load_evidence_requirements(claim_object: str, req_rows: list[dict]) -> list[dict]:
    """Return evidence requirement rows relevant to a specific claim_object."""
    relevant = []
    for row in req_rows:
        obj = row.get("claim_object", "").strip().lower()
        if obj == "all" or obj == claim_object.strip().lower():
            relevant.append(row)
    return relevant


def image_to_base64(image_path: str) -> Optional[tuple[str, str]]:
    """
    Load an image from disk and return (base64_data, mime_type).
    image_path is relative to the repo root (e.g. 'images/test/case_001/img_1.jpg').
    Returns None if the file doesn't exist or can't be read.
    """
    # Try relative to dataset dir first, then repo root, then absolute
    candidates = [
        DATASET_DIR / image_path,
        REPO_ROOT / image_path,
        Path(image_path),
    ]
    found = None
    for candidate in candidates:
        if candidate.exists():
            found = candidate
            break

    if found is None:
        return None

    ext = found.suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    mime_type = mime_map.get(ext, "image/jpeg")

    try:
        with open(found, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        return data, mime_type
    except Exception:
        return None


def parse_image_paths(image_paths_str: str) -> list[str]:
    """Split a semicolon-separated image_paths string into a list of paths."""
    if not image_paths_str:
        return []
    return [p.strip() for p in image_paths_str.split(";") if p.strip()]


def extract_image_id(image_path: str) -> str:
    """Extract the image ID (filename without extension) from a path."""
    return Path(image_path).stem

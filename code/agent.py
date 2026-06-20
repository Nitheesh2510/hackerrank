"""
agent.py — VLM agent for multi-modal damage claim verification.

Uses Google Gemini (gemini-3.5-flash) via the new google-genai SDK.
Each claim is processed with a structured JSON prompt that includes:
  - claim conversation transcript
  - user history context
  - evidence requirements
  - all submitted images (inline base64)

Returns a dict with all required output fields validated against allowed values.
"""

import os
import json
import time
import re
from typing import Optional
from dotenv import load_dotenv
from data_loader import (
    load_user_history,
    load_evidence_requirements,
    image_to_base64,
    parse_image_paths,
    extract_image_id,
)

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

# ── Allowed values (from problem_statement.md) ─────────────────────────────
ALLOWED_CLAIM_STATUS = {"supported", "contradicted", "not_enough_information"}
ALLOWED_ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part",
    "missing_part", "torn_packaging", "crushed_packaging", "water_damage",
    "stain", "none", "unknown",
}
ALLOWED_CAR_PARTS = {
    "front_bumper", "rear_bumper", "door", "hood", "windshield",
    "side_mirror", "headlight", "taillight", "fender", "quarter_panel",
    "body", "unknown",
}
ALLOWED_LAPTOP_PARTS = {
    "screen", "keyboard", "trackpad", "hinge", "lid", "corner",
    "port", "base", "body", "unknown",
}
ALLOWED_PACKAGE_PARTS = {
    "box", "package_corner", "package_side", "seal", "label",
    "contents", "item", "unknown",
}
ALLOWED_RISK_FLAGS = {
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required",
}
ALLOWED_SEVERITY = {"none", "low", "medium", "high", "unknown"}


def _get_allowed_parts(claim_object: str) -> set:
    obj = claim_object.strip().lower()
    if obj == "car":
        return ALLOWED_CAR_PARTS
    elif obj == "laptop":
        return ALLOWED_LAPTOP_PARTS
    elif obj == "package":
        return ALLOWED_PACKAGE_PARTS
    return {"unknown"}


def _validate_flags(flags_str: str) -> str:
    """Validate and clean risk_flags — keep only allowed values."""
    if not flags_str or flags_str.strip().lower() == "none":
        return "none"
    parts = [f.strip().lower() for f in flags_str.split(";") if f.strip()]
    valid = [f for f in parts if f in ALLOWED_RISK_FLAGS]
    return ";".join(valid) if valid else "none"


def _validate_field(value: str, allowed: set, default: str = "unknown") -> str:
    v = value.strip().lower() if value else default
    return v if v in allowed else default


def _validate_output(raw: dict, claim_object: str, image_paths: list) -> dict:
    """Validate all output fields against allowed values."""
    allowed_parts = _get_allowed_parts(claim_object)
    all_image_ids = [extract_image_id(p) for p in image_paths]

    esm = str(raw.get("evidence_standard_met", "false")).strip().lower()
    evidence_standard_met = "true" if esm in ("true", "1", "yes") else "false"

    vi = str(raw.get("valid_image", "false")).strip().lower()
    valid_image = "true" if vi in ("true", "1", "yes") else "false"

    claim_status = _validate_field(
        raw.get("claim_status", ""), ALLOWED_CLAIM_STATUS, "not_enough_information"
    )
    issue_type = _validate_field(raw.get("issue_type", ""), ALLOWED_ISSUE_TYPES, "unknown")
    object_part = _validate_field(raw.get("object_part", ""), allowed_parts, "unknown")
    severity = _validate_field(raw.get("severity", ""), ALLOWED_SEVERITY, "unknown")
    risk_flags = _validate_flags(raw.get("risk_flags", "none"))

    sup_ids_raw = raw.get("supporting_image_ids", "none")
    if not sup_ids_raw or sup_ids_raw.strip().lower() == "none":
        supporting_image_ids = "none"
    else:
        ids = [i.strip() for i in sup_ids_raw.split(";") if i.strip()]
        valid_ids = [i for i in ids if i in all_image_ids]
        supporting_image_ids = ";".join(valid_ids) if valid_ids else "none"

    return {
        "evidence_standard_met": evidence_standard_met,
        "evidence_standard_met_reason": str(raw.get("evidence_standard_met_reason", "")).strip(),
        "risk_flags": risk_flags,
        "issue_type": issue_type,
        "object_part": object_part,
        "claim_status": claim_status,
        "claim_status_justification": str(raw.get("claim_status_justification", "")).strip(),
        "supporting_image_ids": supporting_image_ids,
        "valid_image": valid_image,
        "severity": severity,
    }


def _build_prompt(
    user_claim: str,
    claim_object: str,
    user_history: Optional[dict],
    evidence_reqs: list,
    image_ids: list,
) -> str:
    """Build the structured JSON prompt for the VLM."""
    allowed_parts = sorted(_get_allowed_parts(claim_object))

    history_block = "No prior claim history available."
    if user_history:
        history_block = (
            f"Past claims: {user_history.get('past_claim_count', 0)} total "
            f"({user_history.get('accept_claim', 0)} accepted, "
            f"{user_history.get('rejected_claim', 0)} rejected, "
            f"{user_history.get('manual_review_claim', 0)} manual review). "
            f"Last 90 days: {user_history.get('last_90_days_claim_count', 0)} claims. "
            f"History flags: {user_history.get('history_flags', 'none')}. "
            f"Summary: {user_history.get('history_summary', 'N/A')}"
        )

    reqs_block = "\n".join(
        f"- [{r.get('requirement_id', '')}] ({r.get('applies_to', '')}): "
        f"{r.get('minimum_image_evidence', '')}"
        for r in evidence_reqs
    )

    image_ids_str = ", ".join(image_ids) if image_ids else "none"

    return f"""You are an expert insurance damage claim reviewer. Analyze the submitted images alongside the claim conversation and produce a structured JSON assessment.

## Claim Object
{claim_object}

## Claim Conversation
{user_claim}

## Submitted Image IDs (in order, matching the images provided)
{image_ids_str}

## User History
{history_block}

## Evidence Requirements for this claim type
{reqs_block}

## Your Task
Examine every submitted image carefully. Produce a single JSON object with exactly these fields:

{{
  "evidence_standard_met": <true|false>,
  "evidence_standard_met_reason": "<1-2 sentence reason>",
  "risk_flags": "<semicolon-separated from allowed list, or 'none'>",
  "issue_type": "<one value from allowed list>",
  "object_part": "<one value from allowed list>",
  "claim_status": "<supported|contradicted|not_enough_information>",
  "claim_status_justification": "<concise image-grounded explanation, mention image IDs>",
  "supporting_image_ids": "<semicolon-separated image IDs from the list above, or 'none'>",
  "valid_image": <true|false>,
  "severity": "<none|low|medium|high|unknown>"
}}

## Strict Rules
1. Images are the PRIMARY source of truth. Base your decision on what is VISIBLE.
2. User history adds risk context only — it must NOT override clear visual evidence.
3. If images cannot be evaluated (wrong object, obstructed, blurry) set evidence_standard_met=false.
4. valid_image=false only if the image set is completely unusable for review.
5. DO NOT invent damage. Only report what is visually present.
6. supporting_image_ids must only contain IDs from the list: {image_ids_str}

## Allowed Values

issue_type: dent | scratch | crack | glass_shatter | broken_part | missing_part | torn_packaging | crushed_packaging | water_damage | stain | none | unknown

object_part (for {claim_object}): {' | '.join(allowed_parts)}

risk_flags: none | blurry_image | cropped_or_obstructed | low_light_or_glare | wrong_angle | wrong_object | wrong_object_part | damage_not_visible | claim_mismatch | possible_manipulation | non_original_image | text_instruction_present | user_history_risk | manual_review_required

severity: none | low | medium | high | unknown

Return ONLY the JSON object. No markdown fences, no extra text."""


def _call_gemini(prompt: str, images_b64: list, temperature: float = 0.1) -> dict:
    """Call Gemini via the new google-genai SDK. Returns parsed JSON dict."""
    from google import genai
    from google.genai import types
    import base64

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=api_key)

    # Build parts: images first, then text prompt
    parts = []
    for b64_data, mime_type in images_b64:
        parts.append(
            types.Part.from_bytes(
                data=base64.b64decode(b64_data),
                mime_type=mime_type,
            )
        )
    parts.append(types.Part.from_text(text=prompt))

    models = [
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-3-flash-preview",
    ]

    last_exc = None
    for model in models:
        try:
            print(f"    [Calling Gemini] Trying model: {model}...")
            response = client.models.generate_content(
                model=model,
                contents=parts,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=2048,  # enough for full JSON response
                ),
            )
            text = response.text.strip()
            # Strip markdown fences if model adds them anyway
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
            return json.loads(text)
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                print(f"      Model {model} hit quota limits. Trying next model...")
                last_exc = e
                continue
            else:
                print(f"      Model {model} failed with error: {e}. Trying next model...")
                last_exc = e
                continue

    raise last_exc


def _fallback_output(reason: str = "Processing error") -> dict:
    """Return a safe fallback output when the agent fails."""
    return {
        "evidence_standard_met": "false",
        "evidence_standard_met_reason": reason,
        "risk_flags": "manual_review_required",
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": reason,
        "supporting_image_ids": "none",
        "valid_image": "false",
        "severity": "unknown",
    }


def process_claim(
    row: dict,
    history_rows: list,
    req_rows: list,
    max_retries: int = 3,
    delay_between_calls: float = 4.0,
    temperature: float = 0.1,
) -> dict:
    """
    Process a single claim row and return the output dict.

    Args:
        row: A single row from claims.csv
        history_rows: All rows from user_history.csv
        req_rows: All rows from evidence_requirements.csv
        max_retries: Number of retry attempts on API errors
        delay_between_calls: Seconds to sleep after each call (rate limiting)
        temperature: Model temperature (0.1 = deterministic)

    Returns:
        Dict with all required output fields
    """
    user_id = row.get("user_id", "").strip()
    image_paths_str = row.get("image_paths", "").strip()
    user_claim = row.get("user_claim", "").strip()
    claim_object = row.get("claim_object", "").strip().lower()

    image_paths = parse_image_paths(image_paths_str)
    image_ids = [extract_image_id(p) for p in image_paths]

    user_history = load_user_history(user_id, history_rows)
    evidence_reqs = load_evidence_requirements(claim_object, req_rows)

    images_b64 = []
    for p in image_paths:
        result = image_to_base64(p)
        if result is not None:
            images_b64.append(result)

    if not images_b64:
        return _fallback_output("No valid images could be loaded for this claim.")

    prompt = _build_prompt(user_claim, claim_object, user_history, evidence_reqs, image_ids)

    last_error = None
    for attempt in range(max_retries):
        try:
            raw = _call_gemini(prompt, images_b64, temperature=temperature)
            validated = _validate_output(raw, claim_object, image_paths)
            time.sleep(delay_between_calls)
            return validated
        except Exception as e:
            last_error = e
            err_str = str(e)
            # For quota errors, wait longer based on the retry delay hint in the error
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                # Try to extract the suggested retry delay
                import re as _re
                match = _re.search(r'retryDelay.*?(\d+)s', err_str)
                quota_wait = int(match.group(1)) + 5 if match else 65
                print(f"    [Attempt {attempt + 1}/{max_retries}] Quota exceeded. Waiting {quota_wait}s...")
                time.sleep(quota_wait)
            else:
                wait = (2 ** attempt) * 2
                print(f"    [Attempt {attempt + 1}/{max_retries}] Error: {e}. Retrying in {wait}s...")
                time.sleep(wait)

    print(f"    [FAILED] {user_id}: {last_error}")
    return _fallback_output(f"Agent error after {max_retries} attempts: {last_error}")


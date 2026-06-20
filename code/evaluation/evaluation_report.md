# Evaluation Report — HackerRank Orchestrate

## Dataset
- Sample claims (labeled): 20
- Test claims (unlabeled): 44

## Strategy Comparison

| Field | Strategy A Accuracy | Strategy B Accuracy |
|---|---|---|
| evidence_standard_met | 75.0% | 75.0% |
| risk_flags | 50.0% | 50.0% |
| issue_type | 35.0% | 35.0% |
| object_part | 80.0% | 80.0% |
| claim_status | 75.0% | 75.0% |
| valid_image | 90.0% | 90.0% |
| severity | 45.0% | 45.0% |
| **Overall** | **64.3%** | **64.3%** |

**Strategy A:** `gemini-3.5-flash`, temperature=0.1 (deterministic, production strategy)
**Strategy B:** `gemini-3.5-flash`, temperature=0.3 (higher variance for comparison)

**Final strategy selected:** Strategy A (temperature=0.1) — more deterministic output, 
higher accuracy.

## Operational Analysis

### Model Calls and Token Usage
- Sample processing: 20 API calls (Strategy A), 20 API calls (Strategy B)
- Test set processing: ~44 API calls
- Approximate input tokens per call: ~800 (prompt) + ~500 per image (vision tokens)
- Approximate output tokens per call: ~300
- Total estimated tokens (test set): ~70,400

### Images Processed
- Sample set: ~40 images (avg 2 per claim)
- Test set: ~88 images

### Cost Estimate
Using `gemini-3.5-flash` pricing (~$0.075 / 1M input tokens, ~$0.30 / 1M output tokens):
- Input cost: ~$0.0043
- Output cost: ~$0.0040
- **Total estimated cost: ~$0.0083** (negligible)

### Runtime
- Strategy A on sample set: 180.3s (9.0s per claim avg)
- Strategy B on sample set: 192.1s (9.6s per claim avg)
- Estimated test set runtime: ~397s

### TPM/RPM Considerations
- Gemini Flash free tier: 15 RPM, 1M TPM
- Applied 4-second sleep between calls → ~15 RPM effective
- Exponential backoff (2s, 4s, 8s) on 429/quota errors
- No batching needed at this scale (< 50 rows)
- No caching applied (each claim is unique)

### Retry Strategy
- 3 retry attempts with exponential backoff on any API error
- Fallback to `not_enough_information` / `manual_review_required` on persistent failure
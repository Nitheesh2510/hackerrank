# HackerRank Orchestrate - Damage Claim Verification System

A multi-modal evidence review system for the HackerRank Orchestrate 24-hour hackathon.

Verifies damage claims for **cars**, **laptops**, and **packages** using submitted images, claim conversations, user history, and evidence requirements.

---

## How It Works

For each claim in `dataset/claims.csv`:
1. Load the submitted images (one or more per claim)
2. Inject the claim conversation, user history, and evidence requirements into a structured VLM prompt
3. Call **Google Gemini 2.0 Flash** with the images and prompt
4. Parse and validate the structured JSON response against the allowed output schema
5. Write one row to `output.csv`

---

## Setup

### 1. Install dependencies

```bash
cd code/
pip install -r requirements.txt
```

### 2. Configure your API key

```bash
cp .env.example .env
# Edit .env and set your GEMINI_API_KEY
```

Or set the environment variable directly:

```bash
# Windows PowerShell
$env:GEMINI_API_KEY = "your_key_here"

# Unix/macOS
export GEMINI_API_KEY="your_key_here"
```

---

## Running the Solution

### Generate predictions (`output.csv`)

```bash
python code/main.py
```

Output is written to `output.csv` in the repo root.

### Run evaluation on sample_claims.csv

```bash
python code/evaluation/main.py
```

This runs two strategy variants on the labeled sample data, prints accuracy metrics per field, and writes `code/evaluation/evaluation_report.md`.

---

## File Structure

```
code/
├── main.py              # Main entry point → produces output.csv
├── agent.py             # VLM agent: prompt building, Gemini API call, validation
├── data_loader.py       # CSV loading and image base64 encoding utilities
├── requirements.txt     # Python dependencies
├── .env.example         # Template for API key configuration
├── README.md            # This file
└── evaluation/
    ├── main.py          # Evaluation harness (two strategies, accuracy metrics)
    └── evaluation_report.md  # Auto-generated after running evaluation
```

---

## Model & Strategy

| Parameter | Value |
|---|---|
| Model | `gemini-2.0-flash` |
| Temperature | `0.1` (deterministic) |
| Max output tokens | `512` |
| Rate limit | 4s sleep between calls (~15 RPM) |
| Retry policy | 3× exponential backoff (2s → 4s → 8s) |

### Prompt Design
- System role: expert insurance damage reviewer
- Images embedded inline (base64)
- Relevant evidence requirements injected per claim type
- User history injected as risk context (does not override visual evidence)
- Output constrained to exact JSON schema with allowed values

---

## Output Schema

| Column | Description |
|---|---|
| `user_id` | User submitting the claim |
| `image_paths` | Submitted image paths (semicolon-separated) |
| `user_claim` | Claim conversation transcript |
| `claim_object` | `car`, `laptop`, or `package` |
| `evidence_standard_met` | `true`/`false` — image set sufficient to evaluate? |
| `evidence_standard_met_reason` | Short reason |
| `risk_flags` | Semicolon-separated risk flags or `none` |
| `issue_type` | Visible damage type |
| `object_part` | Relevant part of the object |
| `claim_status` | `supported` / `contradicted` / `not_enough_information` |
| `claim_status_justification` | Image-grounded explanation |
| `supporting_image_ids` | Image IDs supporting the decision |
| `valid_image` | `true`/`false` — images usable for review? |
| `severity` | `none` / `low` / `medium` / `high` / `unknown` |

---

## Cost Estimate

Using Gemini 2.0 Flash (~$0.075/1M input tokens):
- ~40 test claims × ~1,800 tokens avg → **< $0.01 total**

---

## Submission Checklist

- [ ] `output.csv` — one row per row in `dataset/claims.csv`
- [ ] `code.zip` — this `code/` folder with `evaluation/` included
- [ ] `log.txt` — at `%USERPROFILE%\hackerrank_orchestrate\log.txt`

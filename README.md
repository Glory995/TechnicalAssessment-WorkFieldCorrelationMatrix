# Work Field Correlation Matrix — danube.ai Technical Assessment

## Overview

This project generates a pairwise correlation matrix over 180 occupational work fields.
Each cell quantifies how similar two fields are, expressed as an integer rank from 1 (least similar in the top-10) to 10 (most similar / identity).

---

## Methodology

### Approach Chosen: LLM Semantic Scoring

Pairs of work fields are scored by Claude (claude-sonnet-4) using a structured prompt that asks the model to rate **occupational similarity** on a 0–100 scale. The model draws on world knowledge about:
- shared skills and tools
- typical career transitions between fields
- domain/industry proximity
- overlapping responsibilities

Each field is described using **both its English and German label**, giving the model richer signal and reducing ambiguity from translation artefacts (e.g. "Labor" in English vs "Laborarbeit" in German refer to the same concept but look different to a bag-of-words system).

Pairs are submitted in batches of 40 to keep prompts focused and outputs parseable. The model is instructed to return a plain JSON array of numbers — no prose — making parsing robust.

---

### Alternatives Considered

| Approach | Pros | Cons |
|---|---|---|
| **Embedding cosine similarity** (e.g. sentence-transformers) | Fast, deterministic, no API calls | Short label strings are ambiguous; embeddings trained on general text may miss occupational nuance; requires a local GPU or external embedding API |
| **BM25 / TF-IDF** on labels | Trivially fast, no dependencies | Purely lexical; "Mechanical Engineering" and "Plant Engineering" share few tokens but are closely related; German/English mismatch worsens recall |
| **Hard-coded taxonomy** (ISCO-08, O*NET) | Ground-truth occupational hierarchy | Mapping 180 custom codes to a standard taxonomy is manual and error-prone; taxonomy may not cover all fields |
| **LLM scoring (chosen)** | Captures semantic and domain knowledge; bilingual; no taxonomy mapping needed | Non-deterministic; slower (API calls); costs tokens |

**Why LLM scoring wins here:** The fields are described only by short bilingual labels. An embedding model on short strings suffers from label ambiguity and lacks the occupational domain knowledge needed to recognise that, say, "Key Account Management" is closer to "Sales Management" than to "Project Management". A general-purpose LLM with world knowledge about career paths and job roles produces more meaningful scores.

---

## Matrix Properties

All four required constraints are satisfied:

1. **Symmetry** — Only the upper triangle (code1 ≤ code2 lexicographically) is stored; Correlation(A,B) = Correlation(B,A) by construction.
2. **Sparsity** — Pairs with raw score < 20 are dropped. For each field, only the top-10 most similar neighbours are retained.
3. **Diagonal** — Every `(code, code)` self-pair is present with `value: 10`.
4. **Value range** — Off-diagonal values are integer ranks 1–10, derived by ranking each field's top-10 neighbours and scaling linearly to [1, 10].

An additional `score` field stores the raw 0–100 float for downstream use (e.g. soft thresholding).

---

## Output Schema

```json
[
  { "code1": "w_tele", "code2": "w_tele", "value": 10, "score": 100.0 },
  { "code1": "w_tele", "code2": "w_nwa",  "value": 9,  "score": 84.5  },
  ...
]
```

- **code1 / code2** — `correlationMatrixId` values from `work_fields.json`
- **value** — integer rank 1–10 (10 = most similar)
- **score** — raw LLM similarity score 0–100

---

## Reproduction Instructions

### Requirements

- Python 3.10+
- `anthropic` Python SDK (`pip install anthropic`)
- An Anthropic API key set as `ANTHROPIC_API_KEY` environment variable

### Run

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python generate_matrix.py
```

The script will:
1. Load `work_fields.json`
2. Score all ~16,110 unique pairs via the Claude API (batches of 40, ~403 API calls)
3. Apply top-10 filtering and integer ranking
4. Write `correlation_matrix.json`

Estimated runtime: ~10–20 minutes depending on API throughput.

### Output

`correlation_matrix.json` — array of matrix cells as described above.

---

## File Manifest

| File | Description |
|---|---|
| `work_fields.json` | Original input (unmodified) |
| `generate_matrix.py` | Matrix generation script |
| `correlation_matrix.json` | Generated output |
| `README.md` | This file |

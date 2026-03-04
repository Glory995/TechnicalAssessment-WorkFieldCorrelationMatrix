"""
generate_matrix.py
==================
Generates a work-field correlation matrix using LLM-based semantic similarity
via the OpenRouter API.

Uses large batches (300 pairs per call) to minimise total API calls — only
~54 calls needed for all 16,110 pairs. Checkpoint/resume included.
"""

import json
import math
import time
import os
import urllib.request
import urllib.error
from itertools import combinations
from collections import defaultdict
from dotenv import load_dotenv

# ── Load Environment Variables ──────────────────────────────────────────────
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL   = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")
OPENROUTER_URL     = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions")

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env file")

# ── Config ──────────────────────────────────────────────────────────────────
INPUT_FILE       = "work_fields.json"
OUTPUT_FILE      = "correlation_matrix.json"
CHECKPOINT_FILE  = "checkpoint.json"
TOP_K            = 10
BATCH_SIZE       = 300
RANK_MAX         = 10
THRESHOLD        = 20.0
# ────────────────────────────────────────────────────────────────────────────


def load_fields(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def field_label(field):
    return f"{field['nameEn']} / {field['nameDe']}"


def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, encoding="utf-8") as f:
            data = json.load(f)
        print(f"  Resuming from checkpoint — {len(data)} pairs already scored.")
        return {tuple(k.split("|||")): v for k, v in data.items()}
    return {}


def save_checkpoint(raw):
    serialisable = {f"{a}|||{b}": v for (a, b), v in raw.items()}
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(serialisable, f)


def parse_scores(text, expected):
    text = text.strip()
    text = text.replace("```json", "").replace("```", "").strip()

    try:
        scores = json.loads(text)
        if isinstance(scores, list):
            return [float(s) for s in scores]
    except Exception:
        pass

    import re
    match = re.search(r'\[[\d\s,\.]+\]', text, re.DOTALL)
    if match:
        try:
            scores = json.loads(match.group())
            if isinstance(scores, list):
                return [float(s) for s in scores]
        except Exception:
            pass

    return None


def score_batch(pairs):
    lines = "\n".join(
        f"{i+1}. [{field_label(a)}] ↔ [{field_label(b)}]"
        for i, (a, b) in enumerate(pairs)
    )

    prompt = (
        "You are an expert in HR and occupational taxonomies.\n"
        "Rate the OCCUPATIONAL similarity of each pair of work fields below on a scale "
        "from 0 (completely unrelated) to 100 (essentially the same job domain).\n"
        "Consider: shared skills, career transitions, overlapping responsibilities, "
        "and domain proximity.\n\n"
        f"Pairs:\n{lines}\n\n"
        f"Reply ONLY with a JSON array of exactly {len(pairs)} numbers, one per pair, "
        "in the same order. No explanation, no markdown, just the raw JSON array.\n"
        "Example for 3 pairs: [72, 15, 88]"
    )

    payload = json.dumps({
        "model": OPENROUTER_MODEL,
        "max_tokens": 2000,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "https://github.com/danube-ai-assessment",
        "X-Title": "Work Field Correlation Matrix",
    }

    for attempt in range(3):
        try:
            req = urllib.request.Request(OPENROUTER_URL, data=payload, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            text = data["choices"][0]["message"]["content"]
            scores = parse_scores(text, len(pairs))

            if scores and len(scores) == len(pairs):
                return scores

        except urllib.error.HTTPError as e:
            if e.code == 402:
                print("\n  !! Out of credits. Saving progress and stopping.")
                return None
            if e.code == 429:
                wait = 30 * (attempt + 1)
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            print(f"  Attempt {attempt+1} failed: {e}")
            time.sleep(3)

        except Exception as e:
            print(f"  Attempt {attempt+1} failed: {e}")
            time.sleep(3)

    print("  All attempts failed, using neutral fallback")
    return [50.0] * len(pairs)


def build_raw_scores(fields):
    ids = [f["correlationMatrixId"] for f in fields]
    all_pairs = list(combinations(range(len(fields)), 2))
    total = len(all_pairs)
    total_batches = math.ceil(total / BATCH_SIZE)

    raw = load_checkpoint()
    already_done = set(raw.keys())
    remaining = [(i, j) for (i, j) in all_pairs if (ids[i], ids[j]) not in already_done]
    remaining_batches = math.ceil(len(remaining) / BATCH_SIZE)

    print(f"Total pairs: {total}  |  Already scored: {len(already_done)}  |  Remaining: {len(remaining)}")
    print(f"Total API calls needed: {remaining_batches}  (batch size: {BATCH_SIZE})\n")

    done_count = len(already_done)

    for b in range(remaining_batches):
        batch_idx   = remaining[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]
        batch_pairs = [(fields[i], fields[j]) for i, j in batch_idx]
        overall     = done_count // BATCH_SIZE + b + 1

        print(f"  Batch {overall}/{total_batches} ({len(batch_pairs)} pairs)...", end=" ", flush=True)
        scores = score_batch(batch_pairs)

        if scores is None:
            save_checkpoint(raw)
            print("\nProgress saved. Top up credits and re-run to resume.")
            exit(1)

        for (i, j), score in zip(batch_idx, scores):
            raw[(ids[i], ids[j])] = score

        print("done")
        save_checkpoint(raw)
        time.sleep(1)

    return raw


def build_matrix(fields, raw):
    ids = [f["correlationMatrixId"] for f in fields]
    neighbours = defaultdict(list)

    for (a, b), score in raw.items():
        if score < THRESHOLD:
            continue
        neighbours[a].append((b, score))
        neighbours[b].append((a, score))

    cells = []
    for fid in ids:
        cells.append({"code1": fid, "code2": fid, "value": RANK_MAX, "score": 100.0})

    seen = set()
    for fid in ids:
        top_k = sorted(neighbours[fid], key=lambda x: x[1], reverse=True)[:TOP_K]
        if not top_k:
            continue

        scores_only = [s for _, s in top_k]
        min_s, max_s = min(scores_only), max(scores_only)

        for other, score in top_k:
            a, b = (fid, other) if fid < other else (other, fid)
            key = (a, b)
            if key in seen:
                continue

            seen.add(key)
            value = 9 if max_s == min_s else max(1, min(9, round(1 + (score - min_s) / (max_s - min_s) * 8)))
            cells.append({
                "code1": a,
                "code2": b,
                "value": value,
                "score": round(score, 2)
            })

    return cells


def main():
    fields = load_fields(INPUT_FILE)
    print(f"Loaded {len(fields)} work fields.\n")

    print("=== Phase 1: Scoring pairs via OpenRouter ===")
    raw = build_raw_scores(fields)
    print(f"\nTotal pairs scored: {len(raw)}\n")

    print("=== Phase 2: Building ranked matrix ===")
    matrix = build_matrix(fields, raw)
    print(f"Matrix cells (incl. diagonal): {len(matrix)}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(matrix, f, indent=2, ensure_ascii=False)

    print(f"\nSaved -> {OUTPUT_FILE}")
    print("Done! You can delete checkpoint.json now.")


if __name__ == "__main__":
    main()
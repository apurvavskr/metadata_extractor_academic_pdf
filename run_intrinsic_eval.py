# run_intrinsic_eval.py
"""
Intrinsic evaluation on the manually created gold set — IE-style metrics only.

Metrics:
  - Per-field (macro across examples):
      * token-level F1
      * token-level ROUGE-L F1
  - Per-example:
      * exact-match (strict) across ALL fields (normalized-schema 'value' equality)

Outputs per mode (qa, t5, gemma, ner):
  - evaluation/metrics_<mode>.csv
  - evaluation/detailed_<mode>.jsonl   (pred, gold, and per-field metrics per example)
  - evaluation/errors_<mode>.jsonl     (only examples with any field mismatch on strict EM)

Assumptions:
  - The gold JSONL contains rows like: {"input": "<text>", "output": {<schema>}, ...}
  - If a "pdf_name" key is present per row, pdf-level stats will be produced as well.
  - Your extractors return normalized schema dicts (like normalizer.py produces)
  - For QA, we normalize the raw answers through normalize_single_prediction
"""

from __future__ import annotations

# ---- CPU-only & determinism -------------------------------------------------
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# keep threading tame on laptops
for _var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import torch, random, numpy as np
torch.manual_seed(0); random.seed(0); np.random.seed(0)

# ---- stdlib / typing ---------------------------------------------------------
import json, time, re
from pathlib import Path
from typing import Dict, Any, List, Tuple
from statistics import mean

from dotenv import load_dotenv; load_dotenv()

# ---- Project extractors ------------------------------------------------------
from extractor_qa import QAExtractor
from extractor_t5 import T5Extractor
from extractor_gemma import GemmaExtractor
from extractor_ner import NERExtractor

# Normalizer + schema
from normalizer import normalize_single_prediction
from synonyms import CANON_FIELDS

# ---------------------------
# Paths (default to "evaluation", override via EVAL_OUTDIR env)
# ---------------------------
BASE = Path("/Users/Apurva/SRH/Master_Thesis/thesis_project")
DEFAULT_GOLD = BASE / "testing_data/golden_testing_data.clean.jsonl"

OUTDIR = Path(os.getenv("EVAL_OUTDIR", BASE / "evaluation"))
OUTDIR.mkdir(parents=True, exist_ok=True)

# ---------------------------
# IO helpers
# ---------------------------
def coerce_to_schema(d: Any) -> Dict[str, Dict[str, str]]:
    """
    Accepts:
      - schema dict: {"field": {"value": "..."}}
      - flat dict:   {"field": "..."}
    Returns a schema dict: {"field": {"value": str}}
    Missing fields become {"value": ""}.
    """
    out: Dict[str, Dict[str, str]] = {}
    if not isinstance(d, dict):
        return {f: {"value": ""} for f in CANON_FIELDS}

    # detect if already schema-like
    looks_schema = any(isinstance(v, dict) and ("value" in v) for v in d.values())
    if looks_schema:
        for f in CANON_FIELDS:
            v = d.get(f, {})
            if isinstance(v, dict):
                out[f] = {"value": "" if v.get("value") is None else str(v.get("value"))}
            else:
                out[f] = {"value": "" if v is None else str(v)}
        return out

    # treat as flat key→string
    for f in CANON_FIELDS:
        out[f] = {"value": "" if d.get(f) is None else str(d.get(f))}
    return out


def schema_value(d: Dict[str, Any], field: str) -> str:
    """Safely get normalized value string for a field from a schema dict or flat dict."""
    sc = coerce_to_schema(d)
    v = (sc.get(field, {}) or {}).get("value")
    return "" if v is None else str(v)

def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def write_jsonl(path: Path, rows: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

# ---------------------------
# Token utilities for metrics (token-level F1 & ROUGE-L)
# ---------------------------
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)

def _normalize_basic(s: str) -> str:
    if s is None:
        return ""
    s = s.strip().lower()
    s = re.sub(r"[·•]", " ", s)
    s = re.sub(r"[\(\)\[\],;:]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _tokenize(s: str) -> List[str]:
    s = _normalize_basic(s)
    s = _PUNCT.sub(" ", s)
    return [t for t in s.split() if t]

def _lcs_length(a: List[str], b: List[str]) -> int:
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(1, n+1):
        ai = a[i-1]
        row_i_1 = dp[i-1]
        row_i = dp[i]
        for j in range(1, m+1):
            if ai == b[j-1]:
                row_i[j] = row_i_1[j-1] + 1
            else:
                row_i[j] = row_i_1[j] if row_i_1[j] >= row_i[j-1] else row_i[j-1]
    return dp[n][m]

def token_precision_recall_f1(pred: str, gold: str) -> Tuple[float, float, float]:
    pt, gt = set(_tokenize(pred)), set(_tokenize(gold))
    if not pt and not gt:
        return 1.0, 1.0, 1.0
    if not pt or not gt:
        return 0.0, 0.0, 0.0
    inter = len(pt & gt)
    prec = inter / len(pt)
    rec = inter / len(gt)
    f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    return prec, rec, f1

def rouge_l_f1(pred: str, gold: str) -> float:
    pt, gt = _tokenize(pred), _tokenize(gold)
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    lcs = _lcs_length(pt, gt)
    prec = lcs / len(pt)
    rec  = lcs / len(gt)
    return 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)

# ---------------------------
# Strict exact match at schema level
# ---------------------------

def strict_all_fields_match(pred: Dict[str, Any], gold: Dict[str, Any]) -> bool:
    return all(schema_value(pred, f) == schema_value(gold, f) for f in CANON_FIELDS)

# ---------------------------
# Runner per mode
# ---------------------------
def build_predict_fn(mode: str, token: str):
    mode = mode.lower()
    if mode == "qa":
        repo = os.getenv("QA_REPO", "apurva-vasaikar/bert-qa-ie")
        model = QAExtractor(repo_id=repo, hf_token=token)
        def predict(text: str) -> Dict[str, Dict[str, Any]]:
            res = model.predict(text, top_k=3)
            raw = {k: v.answer for k, v in res.per_field.items()}
            return normalize_single_prediction(raw, use_fuzzy_keys=True)
        return predict

    if mode == "t5":
        repo = os.getenv("T5_REPO", "apurva-vasaikar/t5-base-ie")
        model = T5Extractor(repo_id=repo, hf_token=token)
        def predict(text: str) -> Dict[str, Dict[str, Any]]:
            res = model.predict(
                text,
                use_hints_footer=True,
                top_k_try=3,
                max_new_tokens=192,
                require_accept=False,
            )
            return res.normalized
        return predict

    if mode == "gemma":
        repo = os.getenv("GEMMA_REPO", "apurva-vasaikar/gemma3-1b-ie-merged")
        model = GemmaExtractor(repo_id=repo, hf_token=token)
        def predict(text: str) -> Dict[str, Dict[str, Any]]:
            res = model.predict(text, top_k_try=2, max_new_tokens=192)
            return res.normalized
        return predict

    if mode == "ner":
        repo = os.getenv("NER_REPO", "apurva-vasaikar/bert-ner-ie")
        model = NERExtractor(repo_id=repo, hf_token=token)
        def predict(text: str) -> Dict[str, Dict[str, Any]]:
            res = model.predict(text, top_k_chunks=2)
            return res.normalized
        return predict

    raise ValueError("mode must be one of: qa, t5, gemma, ner")

# ---------------------------
# Evaluation core
# ---------------------------
def evaluate_mode(mode: str, token: str, items: List[Dict[str, Any]]):
    predict = build_predict_fn(mode, token)

    # Collect per-example details
    detailed_rows: List[Dict[str, Any]] = []
    t0 = time.time()

    for row in items:
        text = row.get("input", "")
        gold_schema = coerce_to_schema(row.get("output", {}) or {})
        try:
            pred_schema = coerce_to_schema(predict(text) or {})
        except Exception:
            pred_schema = coerce_to_schema({})

        per_field_metrics: Dict[str, Dict[str, float]] = {}
        for f in CANON_FIELDS:
            p = schema_value(pred_schema, f)
            g = schema_value(gold_schema, f)
            _, _, f1 = token_precision_recall_f1(p, g)
            rl = rouge_l_f1(p, g)
            per_field_metrics[f] = {"token_f1": f1, "rougeL_f1": rl}

        example_match = strict_all_fields_match(pred_schema, gold_schema)

        detailed_rows.append({
            "pdf_name": row.get("pdf_name"),                # <- keep if present
            "input_sample": text[:500],
            "pred": pred_schema,
            "gold": gold_schema,
            "per_field": per_field_metrics,
            "strict_all_fields_match": example_match
        })

    dur = time.time() - t0

    # Aggregate per-field macro metrics
    field_to_token_f1: Dict[str, float] = {}
    field_to_rougeL: Dict[str, float] = {}
    for f in CANON_FIELDS:
        vals_f1 = [d["per_field"][f]["token_f1"] for d in detailed_rows]
        vals_rl = [d["per_field"][f]["rougeL_f1"] for d in detailed_rows]
        field_to_token_f1[f] = mean(vals_f1) if vals_f1 else 0.0
        field_to_rougeL[f] = mean(vals_rl) if vals_rl else 0.0

    macro_token_f1 = mean(field_to_token_f1.values()) if field_to_token_f1 else 0.0
    macro_rougeL  = mean(field_to_rougeL.values()) if field_to_rougeL else 0.0
    exact_all_rate = mean([1.0 if d["strict_all_fields_match"] else 0.0 for d in detailed_rows]) if detailed_rows else 0.0

    # Save detailed + errors
    det_path = OUTDIR / f"detailed_{mode}.jsonl"
    err_path = OUTDIR / f"errors_{mode}.jsonl"
    write_jsonl(det_path, detailed_rows)
    write_jsonl(err_path, [d for d in detailed_rows if not d["strict_all_fields_match"]])

    # ---- PDF-level intrinsic stats (if pdf_name present) ----
    by_pdf_stats: List[Dict[str, Any]] = []
    if any(d.get("pdf_name") for d in detailed_rows):
        from collections import defaultdict
        grp = defaultdict(list)
        for d in detailed_rows:
            grp[d.get("pdf_name")].append(d)
        for pdfn, exs in grp.items():
            if not pdfn:
                continue
            ex_macro_f1 = [mean([v["token_f1"] for v in e["per_field"].values()]) for e in exs]
            ex_macro_rl = [mean([v["rougeL_f1"] for v in e["per_field"].values()]) for e in exs]
            em_rate = mean([1.0 if e["strict_all_fields_match"] else 0.0 for e in exs])
            by_pdf_stats.append({
                "pdf_name": pdfn,
                "intrinsic_macro_token_f1": round(mean(ex_macro_f1), 4) if ex_macro_f1 else 0.0,
                "intrinsic_macro_rougeL_f1": round(mean(ex_macro_rl), 4) if ex_macro_rl else 0.0,
                "intrinsic_exact_match_rate": round(em_rate, 4),
                "num_items": len(exs)
            })

    # Save metrics CSV (per-field + overall, and append a small PDF-level section)
    csv_path = OUTDIR / f"metrics_{mode}.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("field,token_f1,rougeL_f1\n")
        for f_name in CANON_FIELDS:
            f.write(f"{f_name},{field_to_token_f1[f_name]:.4f},{field_to_rougeL[f_name]:.4f}\n")
        f.write(f"OVERALL_MACRO_TOKEN_F1,{macro_token_f1:.4f}\n")
        f.write(f"OVERALL_MACRO_ROUGEL_F1,{macro_rougeL:.4f}\n")
        f.write(f"EXACT_MATCH_ALL_FIELDS,{exact_all_rate:.4f}\n")
        f.write(f"NUM_ITEMS,{len(detailed_rows)}\n")
        f.write(f"SECONDS,{dur:.2f}\n")
        # Append PDF-level block (keeps file count low)
        if by_pdf_stats:
            f.write("\nPDF_LEVEL_STATS\n")
            f.write("pdf_name,intrinsic_macro_token_f1,intrinsic_macro_rougeL_f1,intrinsic_exact_match_rate,num_items\n")
            for b in by_pdf_stats:
                f.write(f"{b['pdf_name']},{b['intrinsic_macro_token_f1']:.4f},{b['intrinsic_macro_rougeL_f1']:.4f},{b['intrinsic_exact_match_rate']:.4f},{b['num_items']}\n")

    # Console summary
    print(f"[{mode}] items={len(detailed_rows)} time={dur:.1f}s")
    print(" per-field token-F1:", {k: f"{v:.2f}" for k, v in field_to_token_f1.items()})
    print(" per-field ROUGE-L :", {k: f"{v:.2f}" for k, v in field_to_rougeL.items()})
    print(f" overall macro token-F1: {macro_token_f1:.2f}")
    print(f" overall macro ROUGE-L : {macro_rougeL:.2f}")
    print(f" exact-match (all fields): {exact_all_rate:.2f}")
    if by_pdf_stats:
        print(f" pdf-level stats written in: {csv_path.name} (PDF_LEVEL_STATS block)")
    print(f" wrote: {csv_path.name}, {det_path.name}, {err_path.name}")

    # Return for programmatic use (pipeline)
    return {
        "overall": {
            "OVERALL_MACRO_TOKEN_F1": round(macro_token_f1, 4),
            "OVERALL_MACRO_ROUGEL_F1": round(macro_rougeL, 4),
            "EXACT_MATCH_ALL_FIELDS": round(exact_all_rate, 4),
            "NUM_ITEMS": len(detailed_rows),
            "SECONDS": round(dur, 2),
        },
        "per_field": [
            {"field": f, "token_f1": round(field_to_token_f1[f], 4), "rougeL_f1": round(field_to_rougeL[f], 4)}
            for f in CANON_FIELDS
        ],
        "by_pdf": by_pdf_stats,
        "detailed_path": str(det_path),
        "errors_path": str(err_path),
        "metrics_csv_path": str(csv_path),
    }

# ---------------------------
# Library entry point for the pipeline
# ---------------------------
def run_intrinsic(mode: str, gold_path: str | None = None):
    """
    Programmatic entry point. Returns the same dict as evaluate_mode().
    """
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set in your environment/.env")

    gold = Path(gold_path) if gold_path else DEFAULT_GOLD
    if not gold.exists():
        raise FileNotFoundError(f"Gold file not found: {gold}")

    items = read_jsonl(gold)
    return evaluate_mode(mode, token, items)

# ---------------------------
# CLI
# ---------------------------
def main():
    token = os.getenv("HF_TOKEN")
    if not token:
        print("HF_TOKEN not set in your environment/.env")
        return
    gold = DEFAULT_GOLD
    if not gold.exists():
        print(f"GOLD file not found at: {gold}")
        return
    items = read_jsonl(gold)
    print(f"Loaded {len(items)} gold items.")

    for mode in ("qa", "t5", "gemma", "ner"):
        print("\n=== Evaluating", mode, "===")
        evaluate_mode(mode, token, items)

if __name__ == "__main__":
    main()
# run_operational_eval.py
"""
Operational evaluation over PDFs with model selection (qa | t5 | gemma | ner).

Design goals (CPU-only, minimal risk):
- Reuse your existing utilities (chunker, normalizer, extractors, pdf_text_extractor).
- Text is read from rendered_text/<stem>.txt; if missing, call pdf_text_extractor.clean_pdf_for_llm().
- Keep your acceptance & dedupe logic intact.
- Always compute overlap metrics vs. a gold per-PDF JSONL WHEN the file exists.
- Write artifacts under a single 'evaluation/' folder (configurable via EVAL_OUTDIR).

CLI examples (unchanged in spirit):
  python run_operational_eval.py qa --limit 5
  python run_operational_eval.py gemma --limit 5 --max-chunks 100 --max-new-tokens 180 --relaxed-accept 1
  python run_operational_eval.py t5 --limit 5 --max-chunks 80
  python run_operational_eval.py ner --limit 10
"""

from __future__ import annotations

# ---- CPU-only execution + tame threading ------------------------------------
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
for _var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from statistics import mean

from dotenv import load_dotenv; load_dotenv()

# --- Project modules (REUSED) ---
from chunker import Chunker
from synonyms import CANON_FIELDS
from normalizer import normalize_single_prediction
from extractor_qa import QAExtractor
from extractor_t5 import T5Extractor
from extractor_gemma import GemmaExtractor
from extractor_ner import NERExtractor
import pdf_text_extractor as pte

# --------- Paths ---------
BASE = Path("/Users/Apurva/SRH/Master_Thesis/thesis_project")
PDF_DIR = BASE / "input_pdfs"
RENDERED_DIR = BASE / "rendered_text"

# unify outputs under evaluation/
OUTDIR = Path(os.getenv("EVAL_OUTDIR", BASE / "evaluation"))
OUTDIR.mkdir(parents=True, exist_ok=True)

# default gold per-PDF jsonl (can be overridden via CLI)
DEFAULT_GOLD_PDF_JSONL = BASE / "testing_data/10_sample_truth_filled.jsonl"

# --------- Helpers: IO ---------
def list_pdfs(limit: int) -> List[Path]:
    files = sorted(PDF_DIR.glob("*.pdf"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
    return files[:limit] if limit > 0 else files

def ensure_rendered_text(pdf_path: Path) -> Path:
    """
    Ensure rendered text exists for this PDF under rendered_text/<stem>.txt.
    If missing, call pdf_text_extractor.clean_pdf_for_llm() to produce it.
    Return the .txt path.
    """
    txt_path = RENDERED_DIR / f"{pdf_path.stem}.txt"
    if not txt_path.exists():
        # Use your existing, battle-tested pipeline
        pte.clean_pdf_for_llm(str(pdf_path), out_dir=str(RENDERED_DIR))
    return txt_path

def read_text_for_pdf(pdf_path: Path) -> str:
    txt_path = ensure_rendered_text(pdf_path)
    try:
        return txt_path.read_text(encoding="utf-8")
    except Exception:
        return ""

def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# --------- Acceptance & Dedupe ---------
def accept_relaxed(rec: Dict[str, Dict[str, Any]]) -> bool:
    """
    Relaxed: require module_name + (credit_points OR responsible_lecturer OR semester).
    credit_points can be None; we only check presence of another field if CP is missing.
    """
    def nonempty(v: Any) -> bool:
        if v is None: return False
        return bool(str(v).strip())

    name = (rec.get("module_name", {}) or {}).get("value")
    if not nonempty(name):
        return False

    cpv = (rec.get("credit_points", {}) or {}).get("value")
    if cpv is not None:
        try:
            iv = int(cpv)
            if 1 <= iv <= 40:
                return True
        except Exception:
            pass

    lect = (rec.get("responsible_lecturer", {}) or {}).get("value")
    sem  = (rec.get("semester", {}) or {}).get("value")
    return nonempty(lect) or nonempty(sem)

def dedupe_key(rec: Dict[str, Dict[str, Any]]) -> Tuple[str, Optional[int], str]:
    """
    Key = (module_name_lower, cp_int_or_None, lecturer_lower).
    """
    name = ((rec.get("module_name", {}) or {}).get("value") or "").strip().lower()
    cpv = (rec.get("credit_points", {}) or {}).get("value")
    try:
        cp_int = int(cpv) if cpv is not None else None
    except Exception:
        cp_int = None
    lect = ((rec.get("responsible_lecturer", {}) or {}).get("value") or "").strip().lower()
    return (name, cp_int, lect)

def fields_filled(rec: Dict[str, Dict[str, Any]]) -> int:
    count = 0
    for f in CANON_FIELDS:
        v = (rec.get(f, {}) or {}).get("value")
        if v is None:
            continue
        if isinstance(v, (int, float)) and str(v) != "":
            count += 1
        elif isinstance(v, str) and v.strip():
            count += 1
    return count

# --------- Token-level metrics (used in overlap computation) ---------
import re as _re
_PUNCT = _re.compile(r"[^\w\s]", _re.UNICODE)
def _normalize_basic(s: str) -> str:
    if s is None: return ""
    s = s.strip().lower()
    s = _re.sub(r"[·•]", " ", s)
    s = _re.sub(r"[\(\)\[\],;:]", " ", s)
    s = _re.sub(r"\s+", " ", s).strip()
    return s
def _tokenize(s: str) -> List[str]:
    s = _normalize_basic(s)
    s = _PUNCT.sub(" ", s)
    return [t for t in s.split() if t]
def _lcs_len(a: List[str], b: List[str]) -> int:
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(1, n+1):
        ai = a[i-1]
        ri1 = dp[i-1]
        ri = dp[i]
        for j in range(1, m+1):
            if ai == b[j-1]:
                ri[j] = ri1[j-1] + 1
            else:
                ri[j] = ri1[j] if ri1[j] >= ri[j-1] else ri[j-1]
    return dp[n][m]
def token_f1(pred: str, gold: str) -> float:
    pt, gt = set(_tokenize(pred)), set(_tokenize(gold))
    if not pt and not gt: return 1.0
    if not pt or not gt:  return 0.0
    inter = len(pt & gt)
    p = inter / len(pt)
    r = inter / len(gt)
    return 0.0 if (p + r) == 0 else 2*p*r/(p + r)
def rougeL_f1(pred: str, gold: str) -> float:
    pt, gt = _tokenize(pred), _tokenize(gold)
    if not pt and not gt: return 1.0
    if not pt or not gt:  return 0.0
    lcs = _lcs_len(pt, gt)
    p = lcs / len(pt); r = lcs / len(gt)
    return 0.0 if (p + r) == 0 else 2*p*r/(p + r)

def strict_equal(pred_rec: Dict[str, Dict[str, Any]], gold_rec: Dict[str, Dict[str, Any]]) -> bool:
    def val(d, k):
        v = (d.get(k, {}) or {}).get("value")
        return "" if v is None else str(v).strip()
    return all(val(pred_rec, f) == val(gold_rec, f) for f in CANON_FIELDS)

# --------- Build model predictor (reuses your extractors) ---------
def build_predict_fn(mode: str, token: str, max_new_tokens: int):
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
            res = model.predict(text, top_k_try=3, max_new_tokens=max_new_tokens, require_accept=False)
            return res.normalized
        return predict
    if mode == "gemma":
        repo = os.getenv("GEMMA_REPO", "apurva-vasaikar/gemma3-1b-ie-merged")
        model = GemmaExtractor(repo_id=repo, hf_token=token)
        def predict(text: str) -> Dict[str, Dict[str, Any]]:
            res = model.predict(text, top_k_try=2, max_new_tokens=max_new_tokens)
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

# --------- Main per-PDF processing ---------
def process_pdf(pdf_path: Path,
                predict_fn,
                max_chunks: int,
                relaxed_accept: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
    """
    Returns:
      - accepted_records: List[record dicts] (schema-shaped)
      - per_pdf_summary:  {pdf, modules_found, mean_fields_filled}
      - duration_sec
    """
    t0 = time.time()
    text = read_text_for_pdf(pdf_path)
    chunker = Chunker()
    chunks = chunker.chunk(text)

    # rank by simple heuristic: longer first (often correlates with module sections)
    ranked = sorted(range(len(chunks)), key=lambda i: -len(chunks[i].text))
    if max_chunks > 0:
        ranked = ranked[:max_chunks]

    seen = set()
    accepted: List[Dict[str, Any]] = []

    for cid in ranked:
        ch_text = chunks[cid].text
        try:
            rec = predict_fn(ch_text)
        except Exception:
            rec = {f: {"value": "", "raw": ""} for f in CANON_FIELDS}

        # acceptance
        if relaxed_accept:
            ok = accept_relaxed(rec)
        else:
            name = (rec.get("module_name", {}) or {}).get("value")
            cpv  = (rec.get("credit_points", {}) or {}).get("value")
            ok = bool(name and str(name).strip())
            try:
                ok = ok and (cpv is not None) and (1 <= int(cpv) <= 40)
            except Exception:
                ok = False

        if not ok:
            continue

        key = dedupe_key(rec)
        if key in seen:
            continue
        seen.add(key)

        accepted.append({
            "pdf_name": pdf_path.name,
            "module_key": key,
            "record": rec
        })

    dur = time.time() - t0
    fill_rates = [fields_filled(a["record"]) / len(CANON_FIELDS) for a in accepted] or [0.0]
    summary = {
        "pdf_name": pdf_path.name,
        "modules_found": len(accepted),
        "mean_fields_filled": round(mean(fill_rates), 3),
    }
    return accepted, summary, dur

# --------- Overlap vs. gold per-PDF (run whenever file exists) ---------
def compute_overlap_metrics(pred_rows: List[Dict[str, Any]], gold_path: Path) -> Optional[Dict[str, Any]]:
    if not gold_path.exists():
        return None

    # Build gold index by pdf_name (expects rows: {"pdf_name": "...", "output": {...}})
    gold_items: List[Dict[str, Any]] = []
    with open(gold_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    gold_items.append(json.loads(line))
                except Exception:
                    pass
    gold_by_pdf: Dict[str, List[Dict[str, Any]]] = {}
    for r in gold_items:
        pdfn = r.get("pdf_name") or r.get("pdf") or r.get("source_pdf")
        out = r.get("output")
        if not pdfn or not isinstance(out, dict):
            continue
        gold_by_pdf.setdefault(pdfn, []).append(out)

    # Very simple matching: compare in order
    token_scores: List[float] = []
    rouge_scores: List[float] = []
    em_flags: List[float] = []
    for p in pred_rows:
        pdfn = p.get("pdf_name")
        rec  = p.get("record", {})
        if not pdfn or pdfn not in gold_by_pdf:
            continue
        if gold_by_pdf[pdfn]:
            gold_rec = gold_by_pdf[pdfn].pop(0)
            f1s, rls = [], []
            for field in CANON_FIELDS:
                pv = (rec.get(field, {}) or {}).get("value")
                gv = (gold_rec.get(field, {}) or {}).get("value")
                pv = "" if pv is None else str(pv)
                gv = "" if gv is None else str(gv)
                # token-F1
                pt_set, gt_set = set(_tokenize(pv)), set(_tokenize(gv))
                if not pt_set and not gt_set: f1s.append(1.0)
                elif not pt_set or not gt_set: f1s.append(0.0)
                else:
                    inter = len(pt_set & gt_set)
                    p_ = inter / len(pt_set); r_ = inter / len(gt_set)
                    f1s.append(0.0 if (p_ + r_) == 0 else 2*p_*r_/(p_ + r_))
                # ROUGE-L F1
                pt_tok, gt_tok = _tokenize(pv), _tokenize(gv)
                if not pt_tok and not gt_tok: rls.append(1.0)
                elif not pt_tok or not gt_tok: rls.append(0.0)
                else:
                    lcs = _lcs_len(pt_tok, gt_tok)
                    p__ = lcs / len(pt_tok); r__ = lcs / len(gt_tok)
                    rls.append(0.0 if (p__ + r__) == 0 else 2*p__*r__/(p__ + r__))
            token_scores.append(mean(f1s))
            rouge_scores.append(mean(rls))
            # strict EM
            def s_val(d, k):
                v = (d.get(k, {}) or {}).get("value")
                return "" if v is None else str(v).strip()
            em_flags.append(1.0 if all(s_val(rec, f) == s_val(gold_rec, f) for f in CANON_FIELDS) else 0.0)

    if not token_scores:
        return {"INFO": "No overlapping pdf_name between predictions and gold — intrinsic-style overlap skipped."}

    return {
        "MACRO_TOKEN_F1_OVER_MATCHES": round(mean(token_scores), 4),
        "MACRO_ROUGEL_F1_OVER_MATCHES": round(mean(rouge_scores), 4),
        "EXACT_MATCH_RATE_OVER_MATCHES": round(mean(em_flags), 4),
        "NUM_MATCHED": len(token_scores)
    }

# --------- Library entry point (for pipeline) ---------
def run_operational(mode: str,
                    limit: int = 5,
                    max_chunks: int = 80,
                    max_new_tokens: int = 160,
                    relaxed_accept: bool = True,
                    gold_pdf_jsonl: Optional[str] = None) -> Dict[str, Any]:
    """
    Programmatic entry for the pipeline. Returns paths + overlap metrics (if gold present).
    """
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set in your environment/.env")

    pdfs = list_pdfs(limit)
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {PDF_DIR}")

    predict_fn = build_predict_fn(mode, token, max_new_tokens)

    all_pred_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    lat_rows: List[Dict[str, Any]] = []

    for i, pdf in enumerate(pdfs, 1):
        print(f"[{i}/{len(pdfs)}] {pdf.name} …")
        pred_rows, summ, dur = process_pdf(
            pdf, predict_fn, max_chunks=max_chunks, relaxed_accept=bool(relaxed_accept)
        )
        all_pred_rows.extend(pred_rows)
        summary_rows.append(summ)
        lat_rows.append({"pdf_name": pdf.name, "seconds": round(dur, 2), "mode": mode})

    # Save artifacts (under evaluation/)
    pred_path    = OUTDIR / f"{mode}_predictions.jsonl"
    summary_path = OUTDIR / f"{mode}_summary_by_pdf.csv"
    latency_path = OUTDIR / f"{mode}_latency_log.csv"

    write_jsonl(pred_path, all_pred_rows)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("pdf_name,modules_found,mean_fields_filled\n")
        for s in summary_rows:
            f.write(f"{s['pdf_name']},{s['modules_found']},{s['mean_fields_filled']}\n")
    with open(latency_path, "w", encoding="utf-8") as f:
        f.write("pdf_name,seconds,mode\n")
        for r in lat_rows:
            f.write(f"{r['pdf_name']},{r['seconds']},{r['mode']}\n")

    print(f"\nWrote:\n  {pred_path}\n  {summary_path}\n  {latency_path}")

    # Overlap metrics (permanent when gold exists)
    gold_path = Path(gold_pdf_jsonl) if gold_pdf_jsonl else DEFAULT_GOLD_PDF_JSONL
    overlap_metrics = compute_overlap_metrics(all_pred_rows, gold_path) if gold_path.exists() else None
    if overlap_metrics is not None:
        opt_path = OUTDIR / f"overlap_metrics_{mode}.json"
        with open(opt_path, "w", encoding="utf-8") as f:
            json.dump(overlap_metrics, f, ensure_ascii=False, indent=2)
        print("\n[Overlap metrics]")
        print(overlap_metrics)
        print(f"Wrote: {opt_path}")
    else:
        print(f"\n[Overlap metrics] Skipped — gold file not found at: {gold_path}")

    return {
        "predictions_path": str(pred_path),
        "summary_csv_path": str(summary_path),
        "latency_csv_path": str(latency_path),
        "overlap_metrics": overlap_metrics,
    }

# --------- CLI ---------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["qa", "t5", "gemma", "ner"], help="which extractor to run")
    ap.add_argument("--limit", type=int, default=5, help="how many PDFs to process (first N)")
    ap.add_argument("--max-chunks", type=int, default=80, help="try top-K chunks per PDF")
    ap.add_argument("--max-new-tokens", type=int, default=160, help="generation budget for T5/Gemma")
    ap.add_argument("--relaxed-accept", type=int, default=1, help="1=use relaxed accept, 0=strict")
    ap.add_argument("--gold", type=str, default=str(DEFAULT_GOLD_PDF_JSONL),
                    help="gold per-PDF jsonl for overlap metrics (if it exists, metrics will be computed)")
    args = ap.parse_args()

    # Run via the library entry to keep behavior identical for pipeline and CLI
    run_operational(
        mode=args.mode,
        limit=args.limit,
        max_chunks=args.max_chunks,
        max_new_tokens=args.max_new_tokens,
        relaxed_accept=bool(args.relaxed_accept),
        gold_pdf_jsonl=args.gold,
    )

if __name__ == "__main__":
    main()
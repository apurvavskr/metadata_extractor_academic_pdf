#!/usr/bin/env python3
"""
Aggregate metrics from evaluation/ for multiple models (t5, qa, ner, gemma).

Outputs:
  - evaluation/summary_all.csv
  - evaluation/summary_all.md

Metrics pulled:
  • Gold items (NUM_ITEMS)
  • Accepted modules (sum of modules_found per PDF)
  • Avg modules / PDF
  • Mean fields filled (avg of mean_fields_filled across PDFs)
  • % Modules identified (heuristic coverage) = NUM_MATCHED / NUM_ITEMS
  • Over-extraction rate = max(accepted - NUM_MATCHED, 0) / accepted
  • Macro Token-F1, ROUGE-L F1, Strict exact match, Intrinsic seconds
  • Avg latency (s), p95 latency (s), Throughput (pipeline), Throughput (op-only), Peak RAM (MB)

Assumptions & caveats:
  - NUM_ITEMS is taken from intrinsic_overall in metrics_summary_<mode>.csv (they should be identical across modes).
  - NUM_MATCHED is taken from overlap_metrics_<mode>.json; it's a PDF-order alignment heuristic.
    Treat % identified and over-extraction as *proxies*, not strict precision/recall.
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def read_metrics_summary(eval_dir: Path, mode: str) -> pd.DataFrame:
    fp = eval_dir / f"metrics_summary_{mode}.csv"
    if not fp.exists():
        raise FileNotFoundError(f"Missing {fp}")
    df = pd.read_csv(fp)
    # normalize string columns (some CSVs come with stray spaces)
    for col in ("scope", "name", "metric", "mode"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


def read_summary_by_pdf(eval_dir: Path, mode: str) -> pd.DataFrame:
    fp = eval_dir / f"{mode}_summary_by_pdf.csv"
    if not fp.exists():
        raise FileNotFoundError(f"Missing {fp}")
    df = pd.read_csv(fp)
    df.columns = [c.strip() for c in df.columns]
    return df


def read_overlap(eval_dir: Path, mode: str) -> Optional[Dict]:
    fp = eval_dir / f"overlap_metrics_{mode}.json"
    if not fp.exists():
        return None
    with open(fp, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_get_scalar(df: pd.DataFrame, scope: str, name: str, metric: str) -> Optional[float]:
    """
    Fetch a single numeric 'value' from metrics_summary_* by (scope, name, metric).
    Returns None if missing.
    """
    sub = df[(df["scope"] == scope) & (df["name"] == name) & (df["metric"] == metric)]
    if sub.empty:
        return None
    try:
        return float(sub["value"].iloc[0])
    except Exception:
        return None


def collect_for_mode(eval_dir: Path, mode: str) -> Dict[str, object]:
    ms = read_metrics_summary(eval_dir, mode)
    bypdf = read_summary_by_pdf(eval_dir, mode)
    ov = read_overlap(eval_dir, mode) or {}

    # ---------- accepted modules & mean fields filled ----------
    try:
        accepted_modules = int(bypdf["modules_found"].sum())
    except Exception:
        accepted_modules = None

    try:
        num_pdfs = int(bypdf.shape[0])
        avg_modules_per_pdf = (accepted_modules / num_pdfs) if (accepted_modules is not None and num_pdfs > 0) else None
        mean_fields_filled_overall = float(bypdf["mean_fields_filled"].mean()) if "mean_fields_filled" in bypdf else None
    except Exception:
        avg_modules_per_pdf = None
        mean_fields_filled_overall = None

    # ---------- intrinsic overall (from CSV) ----------
    gold_items = safe_get_scalar(ms, "intrinsic_overall", "all", "NUM_ITEMS")
    macro_token_f1 = safe_get_scalar(ms, "intrinsic_overall", "all", "OVERALL_MACRO_TOKEN_F1")
    macro_rougel_f1 = safe_get_scalar(ms, "intrinsic_overall", "all", "OVERALL_MACRO_ROUGEL_F1")
    exact_match = safe_get_scalar(ms, "intrinsic_overall", "all", "EXACT_MATCH_ALL_FIELDS")
    intrinsic_seconds = safe_get_scalar(ms, "intrinsic_overall", "all", "SECONDS")

    # ---------- computational overall ----------
    avg_latency = safe_get_scalar(ms, "computational_overall", "all", "AVG_LATENCY_SECONDS")
    p95_latency = safe_get_scalar(ms, "computational_overall", "all", "P95_LATENCY_SECONDS")
    thr_pipeline = safe_get_scalar(ms, "computational_overall", "all", "THROUGHPUT_MODULES_PER_SEC")
    thr_oponly = safe_get_scalar(ms, "computational_overall", "all", "OP_ONLY_THROUGHPUT_MODULES_PER_SEC")
    peak_ram_mb = safe_get_scalar(ms, "computational_overall", "all", "PEAK_RSS_MB_OVER_RUN")

    # ---------- overlap-derived (heuristic coverage & over-extraction) ----------
    num_matched = ov.get("NUM_MATCHED", None)
    coverage_pct = (float(num_matched) / float(gold_items) * 100.0) if (num_matched is not None and gold_items and gold_items > 0) else None
    over_extraction_rate = None
    if accepted_modules and accepted_modules > 0 and num_matched is not None:
        over_extraction_rate = max(accepted_modules - int(num_matched), 0) / float(accepted_modules)

    return {
        "mode": mode,
        # operational acceptance
        "gold_items": gold_items,
        "accepted_modules": accepted_modules,
        "avg_modules_per_pdf": avg_modules_per_pdf,
        "mean_fields_filled": mean_fields_filled_overall,
        # overlap proxies
        "num_matched_overlap": num_matched,
        "pct_modules_identified": coverage_pct,          # %
        "over_extraction_rate": over_extraction_rate,    # 0..1
        # intrinsic quality
        "macro_token_f1": macro_token_f1,
        "macro_rougel_f1": macro_rougel_f1,
        "exact_match": exact_match,
        "intrinsic_seconds": intrinsic_seconds,
        # computational
        "avg_latency_s": avg_latency,
        "p95_latency_s": p95_latency,
        "throughput_modules_per_sec": thr_pipeline,
        "op_only_throughput_modules_per_sec": thr_oponly,
        "peak_ram_mb": peak_ram_mb,
    }


def to_markdown_table(df: pd.DataFrame) -> str:
    # Nice display order
    cols = [
        "mode",
        "gold_items",
        "accepted_modules",
        "avg_modules_per_pdf",
        "mean_fields_filled",
        "num_matched_overlap",
        "pct_modules_identified",
        "over_extraction_rate",
        "macro_token_f1",
        "macro_rougel_f1",
        "exact_match",
        "intrinsic_seconds",
        "avg_latency_s",
        "p95_latency_s",
        "throughput_modules_per_sec",
        "op_only_throughput_modules_per_sec",
        "peak_ram_mb",
    ]
    existing = [c for c in cols if c in df.columns]
    sdf = df[existing].copy()

    # Format some columns for readability
    fmt = {
        "avg_modules_per_pdf": "{:.1f}",
        "mean_fields_filled": "{:.3f}",
        "pct_modules_identified": "{:.1f}",
        "over_extraction_rate": "{:.2%}",
        "macro_token_f1": "{:.3f}",
        "macro_rougel_f1": "{:.3f}",
        "exact_match": "{:.3f}",
        "intrinsic_seconds": "{:.2f}",
        "avg_latency_s": "{:.2f}",
        "p95_latency_s": "{:.2f}",
        "throughput_modules_per_sec": "{:.3f}",
        "op_only_throughput_modules_per_sec": "{:.3f}",
        "peak_ram_mb": "{:.1f}",
    }
    for c, f in fmt.items():
        if c in sdf.columns:
            sdf[c] = sdf[c].apply(lambda x: f.format(x) if pd.notnull(x) else "")

    # Build markdown
    header = "| " + " | ".join(existing) + " |"
    sep = "| " + " | ".join(["---"] * len(existing)) + " |"
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for _, row in sdf.iterrows()]
    return "\n".join([header, sep] + rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="evaluation", type=str, help="Path to evaluation/ directory")
    ap.add_argument("--modes", nargs="+", default=["t5", "qa", "ner", "gemma"], help="Models to aggregate")
    ap.add_argument("--out_csv", default="evaluation/summary_all.csv", type=str, help="Output CSV path")
    ap.add_argument("--out_md", default="evaluation/summary_all.md", type=str, help="Output Markdown path")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    results: List[Dict[str, object]] = []
    missing: List[str] = []

    for m in args.modes:
        try:
            res = collect_for_mode(eval_dir, m)
            results.append(res)
        except FileNotFoundError as e:
            missing.append(f"{m}: {e}")

    if not results:
        raise SystemExit(f"No results aggregated. Missing: {missing}")

    df = pd.DataFrame(results).sort_values("mode")
    # Write CSV
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    # Write Markdown
    out_md = Path(args.out_md)
    md = to_markdown_table(df)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md + "\n")

    # Console summary
    print("\nAggregated summary (preview):")
    print(md)
    if missing:
        print("\nWarnings (skipped models):")
        for w in missing:
            print("  -", w)
    print(f"\nWrote:\n  {out_csv}\n  {out_md}")


if __name__ == "__main__":
    main()
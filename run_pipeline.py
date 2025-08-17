"""
run_pipeline.py — One-click orchestrator over operational + intrinsic evaluation (CPU-only).

What it does (in order):
1) Runs the operational pass over PDFs (using `run_operational_eval.run_operational`):
   - Reads text from rendered_text/<pdf_stem>.txt (or lets `pdf_text_extractor` create it if missing).
   - Chunks, extracts schema with the selected model, accepts/deduplicates records.
   - Writes:
     * evaluation/<mode>_predictions.jsonl
     * evaluation/<mode>_summary_by_pdf.csv       (modules_found, mean_fields_filled)
     * evaluation/<mode>_latency_log.csv          (per-PDF wall time)
   - If a per-PDF gold JSONL is present, computes permanent "overlap" metrics.

2) Runs the intrinsic evaluation over the gold text set (using `run_intrinsic_eval.run_intrinsic`):
   - IE metrics: token-F1, ROUGE-L F1 (per-field macros), exact-match (all fields).
   - Adds PDF-level stats when `pdf_name` is present in gold rows.
   - Writes:
     * evaluation/detailed_<mode>.jsonl
     * evaluation/errors_<mode>.jsonl
     * evaluation/metrics_<mode>.csv   (includes a PDF_LEVEL_STATS block appended at the end)

3) Consolidates numeric metrics from both steps into ONE file:
   - evaluation/metrics_summary_<mode>.csv   <-- includes the model identifier in the filename
     (sections: operational_by_pdf, operational_latency, intrinsic_overall,
      intrinsic_per_field, intrinsic_by_pdf, overlap, computational_overall)

Also prints to terminal (so reviewers don’t have to open files):
   - AVG_LATENCY_SECONDS (per-pdf average, operational)
   - P95_LATENCY_SECONDS (per-pdf 95th percentile, operational)
   - THROUGHPUT_MODULES_PER_SEC (total accepted modules / (sum operational time + intrinsic time))
   - PEAK_RSS_MB_OVER_RUN (peak resident set size for the process over the whole pipeline)

Inputs & defaults:
- Mode (required): one of {qa, t5, gemma, ner}
- --limit (default 10): number of PDFs to process (first N in input_pdfs/)
- --max-chunks (default 80): top-K scored chunks per PDF to try
- --max-new-tokens (default 160): generation budget for T5/Gemma
- --gold (default: testing_data/10_sample_truth_with_input.jsonl): path to gold JSONL
- The output root can be overridden via env var EVAL_OUTDIR (default: evaluation/)

Environment & performance:
- Enforces CPU-only execution (disables CUDA and limits threading) — safe for macOS 16 GB.
- Requires HF_TOKEN to be set for loading models from Hugging Face.

Prerequisites:
- `run_operational_eval.py` and `run_intrinsic_eval.py` must be in the same project and expose:
    op.run_operational(mode, limit, max_chunks, max_new_tokens, relaxed_accept, gold_pdf_jsonl)
    intr.run_intrinsic(mode, gold_path)
- PDFs live in input_pdfs/; rendered text lives in rendered_text/ (auto-generated if missing).

Example usage:
  # Quick run with defaults (CPU-only), using the provided 10-sample gold set
  python run_pipeline.py qa

  # T5 with tighter chunk budget and a custom gold path
  python run_pipeline.py t5 --limit 10 --max-chunks 60 --max-new-tokens 160 \
    --gold /Users/Apurva/SRH/Master_Thesis/thesis_project/testing_data/10_sample_truth_with_input.jsonl

  # NER mode; write outputs to a custom directory
  EVAL_OUTDIR=/Users/Apurva/SRH/Master_Thesis/thesis_project/evaluation \
    python run_pipeline.py ner --limit 10

  # Gemma with fewer PDFs (e.g., smoke test)
  python run_pipeline.py gemma --limit 3

Outputs to look for:
- evaluation/metrics_summary_<mode>.csv   (single consolidated table of all numeric metrics)
- evaluation/<mode>_predictions.jsonl
- evaluation/<mode>_summary_by_pdf.csv
- evaluation/<mode>_latency_log.csv
- evaluation/detailed_<mode>.jsonl
- evaluation/errors_<mode>.jsonl
"""

import os, csv, time, math, sys
from pathlib import Path
from argparse import ArgumentParser

# Force CPU (safe on macOS)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

BASE = Path("/Users/Apurva/SRH/Master_Thesis/thesis_project")
# Safe default if env var is missing
os.environ.setdefault("EVAL_OUTDIR", str(BASE / "evaluation"))

# Import AFTER env is set
import run_operational_eval as op
import run_intrinsic_eval as intr

def append(rows, scope, name, metric, value, **extra):
    r = {"scope": scope, "name": name, "metric": metric, "value": value}
    r.update(extra)
    rows.append(r)

def write_csv(path: Path, rows):
    keys = {"scope","name","metric","value"}
    for r in rows: keys |= set(r.keys())
    header = ["scope","name","metric","value"] + sorted(k for k in keys if k not in ("scope","name","metric","value"))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: (str(r.get(k,"")).replace("\n"," ").replace(",",";")) for k in header})

def read_operational_summary_csv(path: Path):
    out = []
    if not path.exists(): return out
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append({
                "pdf_name": row.get("pdf_name",""),
                "modules_found": int(row.get("modules_found", "0") or 0),
                "mean_fields_filled": float(row.get("mean_fields_filled", "0") or 0.0),
            })
    return out

def read_latency_csv(path: Path):
    out = []
    if not path.exists(): return out
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append({
                "pdf_name": row.get("pdf_name",""),
                "seconds": float(row.get("seconds","0") or 0.0),
                "mode": row.get("mode",""),
            })
    return out

def _p95(values):
    if not values: return 0.0
    xs = sorted(values)
    idx = max(0, min(len(xs)-1, math.ceil(0.95*len(xs)) - 1))
    return xs[idx]

def _peak_rss_mb():
    # macOS returns bytes; Linux returns kilobytes
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return round(rss / (1024*1024), 1)  # bytes -> MB
        else:
            return round(rss / 1024, 1)        # kB -> MB
    except Exception:
        return 0.0

def main():
    ap = ArgumentParser()
    ap.add_argument("mode", choices=["qa","t5","gemma","ner"])
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--max-chunks", type=int, default=80)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--gold", type=str, default="/Users/Apurva/SRH/Master_Thesis/thesis_project/testing_data/10_sample_truth_with_input.jsonl")
    args = ap.parse_args()

    eval_dir = Path(os.getenv("EVAL_OUTDIR", str(BASE / "evaluation")))
    eval_dir.mkdir(parents=True, exist_ok=True)

    pipeline_t0 = time.time()

    # 1) Operational (writes artifacts + computes overlap if gold file exists)
    op_res = op.run_operational(
        mode=args.mode,
        limit=args.limit,
        max_chunks=args.max_chunks,
        max_new_tokens=args.max_new_tokens,
        relaxed_accept=True,
        gold_pdf_jsonl=args.gold,  # per-PDF gold for overlap metrics
    )

    # 2) Intrinsic (from gold text set jsonl)
    intr_res = intr.run_intrinsic(args.mode, gold_path=args.gold)

    pipeline_t1 = time.time()

    # Consolidate numeric metrics into ONE CSV
    rows = []

    # Operational by-pdf stats + latency (read from CSVs written by run_operational)
    op_summary_rows = read_operational_summary_csv(Path(op_res["summary_csv_path"]))
    for s in op_summary_rows:
        append(rows, "operational_by_pdf", s["pdf_name"], "modules_found", s["modules_found"], mode=args.mode)
        append(rows, "operational_by_pdf", s["pdf_name"], "mean_fields_filled", s["mean_fields_filled"], mode=args.mode)

    op_latency_rows = read_latency_csv(Path(op_res["latency_csv_path"]))
    for r in op_latency_rows:
        append(rows, "operational_latency", r["pdf_name"], "seconds", r["seconds"], mode=args.mode)

    # Intrinsic overall + per-field + per-pdf
    for k, v in intr_res["overall"].items():
        append(rows, "intrinsic_overall", "all", k, v, mode=args.mode)
    for pf in intr_res["per_field"]:
        append(rows, "intrinsic_per_field", pf["field"], "token_f1", pf["token_f1"], mode=args.mode)
        append(rows, "intrinsic_per_field", pf["field"], "rougeL_f1", pf["rougeL_f1"], mode=args.mode)
    for b in intr_res["by_pdf"]:
        append(rows, "intrinsic_by_pdf", b["pdf_name"], "macro_token_f1", b["intrinsic_macro_token_f1"], mode=args.mode)
        append(rows, "intrinsic_by_pdf", b["pdf_name"], "macro_rougeL_f1", b["intrinsic_macro_rougeL_f1"], mode=args.mode)
        append(rows, "intrinsic_by_pdf", b["pdf_name"], "exact_match_rate", b["intrinsic_exact_match_rate"], mode=args.mode)
        append(rows, "intrinsic_by_pdf", b["pdf_name"], "num_items", b["num_items"], mode=args.mode)

    # Overlap metrics (permanent if gold file existed)
    if op_res.get("overlap_metrics"):
        for k, v in (op_res["overlap_metrics"] or {}).items():
            append(rows, "overlap", "matched_by_pdf_order", k, v, mode=args.mode)

    # ---- Computational (overall averages) ----
    latencies = [r["seconds"] for r in op_latency_rows]
    avg_latency = round(sum(latencies)/len(latencies), 2) if latencies else 0.0
    p95_latency = round(_p95(latencies), 2) if latencies else 0.0

    total_modules = sum(s["modules_found"] for s in op_summary_rows)
    intrinsic_time = float(intr_res["overall"].get("SECONDS", 0.0))
    operational_time = round(sum(latencies), 2)
    total_time = operational_time + intrinsic_time  # definition we agreed on

    pipeline_throughput = round(total_modules / total_time, 3) if total_time > 0 else 0.0
    op_only_throughput  = round(total_modules / operational_time, 3) if operational_time > 0 else 0.0
    peak_mb = _peak_rss_mb()

    append(rows, "computational_overall", "all", "AVG_LATENCY_SECONDS", avg_latency, mode=args.mode)
    append(rows, "computational_overall", "all", "P95_LATENCY_SECONDS", p95_latency, mode=args.mode)
    append(rows, "computational_overall", "all", "THROUGHPUT_MODULES_PER_SEC", pipeline_throughput, mode=args.mode)
    append(rows, "computational_overall", "all", "OP_ONLY_THROUGHPUT_MODULES_PER_SEC", op_only_throughput, mode=args.mode)
    append(rows, "computational_overall", "all", "PEAK_RSS_MB_OVER_RUN", peak_mb, mode=args.mode)

    # Write single consolidated CSV (now model-specific name)
    metrics_path = eval_dir / f"metrics_summary_{args.mode}.csv"
    write_csv(metrics_path, rows)

    # ---- Console summary block (easy to find for reviewers) ----
    print("\nCOMPUTATIONAL (overall):")
    print(f"  avg latency per PDF (s):      {avg_latency}")
    print(f"  p95 latency per PDF (s):      {p95_latency}")
    print(f"  throughput (pipeline modules/sec):  {pipeline_throughput}")
    print(f"  throughput (operational-only):      {op_only_throughput}")
    print(f"  peak RAM over run (MB):       {peak_mb}")
    print(f"  totals — modules: {total_modules}, op_time(s): {operational_time}, intrinsic_time(s): {intrinsic_time:.2f}, total_time(s): {total_time:.2f}")

    # Final pointer list
    print("\nWROTE:")
    print(" ", op_res["predictions_path"])
    print(" ", op_res["summary_csv_path"])
    print(" ", op_res["latency_csv_path"])
    print(" ", intr_res["detailed_path"])
    print(" ", intr_res["errors_path"])
    print(" ", metrics_path)
    print("Done.")

if __name__ == "__main__":
    main()
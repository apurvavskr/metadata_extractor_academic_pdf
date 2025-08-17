# Compact Language Models: Efficient Metadata Extraction on CPU for Academic Handbooks

## Goal
Extract a fixed schema from university module-handbook PDFs on a CPU-only device (MacBook M2 Pro 16 GB), comparing small model classes to pick a practical baseline for a prototype.

## Schema
`module_name, duration, language_of_instruction, semester, responsible_lecturer, credit_points`

## Constraint
Models are less than or equal to 1B parameters in size. All evaluation is run on CPU.

## Models used
- T5 extractor: `apurva-vasaikar/t5-base-ie`
- QA extractor: `apurva-vasaikar/bert-qa-ie`
- NER extractor: `apurva-vasaikar/bert-ner-ie`
- Gemma extractor: `apurva-vasaikar/gemma3-1b-ie-merged`

## Quickstart
### 1) Clone & enter
```
git clone https://github.com/apurvavskr/metadata_extractor_academic_pdf.git && cd metadata_extractor_academic_pdf
```

### 2) (Optional) Create venv
```
python3 -m venv .venv && source .venv/bin/activate
```

### 3) Install
```
pip install -r requirements.txt
```
*Tested with Python 3.10.17, PyTorch 2.8.0, Transformers 4.55.1

### 4) Set HF token
```
echo "HF_TOKEN=hf_xxx" > .env
```
The models are public now, so no need for HF token to access them.

### 5) Put PDFs here
```
mkdir -p input_pdfs
```

### 6) Get aggregate evaluation metrics for all models
```
python aggregate_metrics_all.py
```
- Writes evaluation/summary_all.csv and evaluation/summary_all.md.
    - input_pdfs/ contains the PDFs to process.
    - rendered_text/ contains per-PDF extracted text files created during the run.

### 7) Run one of the models
- All extractors hard-force CPU (no MPS/CUDA).

```
python run_pipeline.py t5 --limit 10 --max-chunks 60 --max-new-tokens 160
```
```
python run_pipeline.py qa --limit 10
```
```
python run_pipeline.py ner --limit 10
```
```
python run_pipeline.py gemma --limit 10 --max-chunks 60 --max-new-tokens 128
```

- Only `<mode>` (t5/qa/ner/gemma) is mandatory; other flags are optional.
- Known warning: PyMuPDF may print “Cannot set gray non-stroke color” for some PDFs with images; it’s harmless.

### Outputs (under `evaluation/`, filenames include the model id)
- `<mode>_predictions.jsonl` – accepted module records
- `<mode>_summary_by_pdf.csv` – modules found & fill-rate per PDF
- `<mode>_latency_log.csv` – per-PDF wall time
- `detailed_<mode>.jsonl` / `errors_<mode>.jsonl` – intrinsic details / mismatches
- `metrics_<mode>.csv` – intrinsic metrics (+ per-PDF block)
- `metrics_summary_<mode>.csv` – consolidated operational + intrinsic metrics
- `overlap_metrics_<mode>.json` – overlap stats if gold aligns by `pdf_name`

*Note:* The terminal also prints avg/p95 latency, throughput, and peak RAM for convenience.


## How the pipeline works
**1. PDF -> text (rendered)**
A combination of **PyMuPDF** (for text extraction) and **pdfplumber** (for table data) is used to extract raw text from the PDF files. The output is stored in the rendered_text folder.

2. **Chunk and Extract**
Pick top-k chunks ranked by a heuristic (labels, digits, language tokens, hints), run one extractor (BERT-QA, BERT-NER, Gemma-3-1B, or T5-Base), then normalize to the schema.

3. **Accept and dedupe** 
Keep only the non-duplicate module (keyed by (module_name_lower, credit_points_int_or_none, responsible_lecturer_lower)).

4. **Evaluate**
- Intrinsic (text quality) on a labeled gold set
- Operational (compute) on the machine: latency, throughput, peak RAM

## Evaluation: What the metrics mean
### Intrinsic (field-level quality)
1. Token-level F1 (per field, macro across examples)
- Measures the overlap of unique tokens between prediction and gold.
    - Example:
        Gold: duration = "1 semester" → tokens {1, semester}
        Pred:  duration = "one semester" → tokens {one, semester}
        Overlap: {semester} → Precision = 1/2, Recall = 1/2 → F1 = 0.5
- Robust to punctuation/casing, but penalizes missing or spurious words.

2. ROUGE-L F1 (per field, macro)
- Uses longest common subsequence of tokens—tolerant to re-ordering.
	-   Example:
        Gold: responsible_lecturer = "Prof. Dr. Alice Smith"
        Pred:  "Alice Smith"
        Longest Common Sequence is ["Alice", "Smith"] ⇒ high precision/recall on the main content.

3. Strict Exact Match (per example)
    - All schema fields must match exactly after normalization; very harsh, useful as a high-bar sanity check.

### Operational (compute on CPU)
1. Avg latency per PDF (s) – mean wall time per document.

2. p95 latency (s) – 95th percentile; captures worst-case spikes.

3. Throughput (modules/sec) – accepted modules per second across the whole pipeline (a second “operational-only” throughput may be printed for some runs).
    - Pipeline throughput: total_accepted_modules ÷ (Operational time + Intrinsic evaluation time) — end-to-end speed, including intrinsic evaluation. This reflects the full workflow the pipeline executes.

    - Operational-only throughput: total_accepted_modules ÷ Operational time — speed of just the extraction path (PDF→text, chunking, model inference, accept+dedupe). Use this when estimating production performance if you won’t run intrinsic scoring online.
    
    - What the two timers mean:
        - Operational time:
            This is the time the system spends actually extracting module information from the PDF. Open PDF -> turn it into raw text -> split into chunks -> run the model -> keep good results and remove duplicates -> save files
    
        - Intrinsic evaluation time:
            After extraction, a separate pass is run where the model is tested on the gold set (small hand-labeled set) to see how accurate it is. This doesn't extract anything new and only scores the model. This step is run only for reporting and won't be run in production.
    

4. Peak RAM (MB) – maximum resident set size over the run (RSS).

## Data provenance & ethics
- **Gold test set:** 10 PDFs with expected outputs bootstrapped via Perplexity prompts and then curated.
- **Training data:** Augmented from a small, manually curated seed (one example per PDF from 50+ input PDFs) using simple template/synonym perturbations.
- **Privacy note:** PDFs include names/titles of lecturers; data used only for research.
- **Planned rerun:** A larger gold set (all 50+ PDFs) is planned; current results reflect the 10-PDF subset due to time constraints.

## Results (10 PDFs, MacBook M2 Pro, 16 GB RAM, CPU-only)
| mode | gold_items | accepted_modules | avg_modules_per_pdf | mean_fields_filled | num_matched_overlap | pct_modules_identified | over_extraction_rate | macro_token_f1 | macro_rougel_f1 | exact_match | intrinsic_seconds | avg_latency_s | p95_latency_s | throughput_modules_per_sec | op_only_throughput_modules_per_sec | peak_ram_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemma | 218.0 | 87 | 8.7 | 0.982 | 80 | 36.7 | 8.05% | 0.078 | 0.076 | 0.000 | 10469.98 | 1689.37 | 3663.27 | 0.003 | 0.005 | 5614.0 |
| ner | 218.0 | 378 | 37.8 | 0.595 | 202 | 92.7 | 46.56% | 0.093 | 0.093 | 0.000 | 48.42 | 13.39 | 24.25 | 2.074 | 2.823 | 1580.1 |
| qa | 218.0 | 408 | 40.8 | 0.880 | 206 | 94.5 | 49.51% | 0.145 | 0.144 | 0.000 | 991.57 | 59.49 | 134.21 | 0.257 | 0.686 | 1587.1 |
| t5 | 218.0 | 65 | 6.5 | 1.000 | 63 | 28.9 | 3.08% | 0.445 | 0.444 | 0.000 | 861.11 | 148.09 | 241.62 | 0.028 | 0.044 | 2884.3 |

### Metrics used (quick definitions)
- **pct_modules_identified:** `NUM_MATCHED / gold_items`  
  “Of all gold modules, what percent did the model line up with (by document order match)?”  
  *Recall-ish at module level; can undercount if ordering differs.*

- **over_extraction_rate:** `(accepted_modules − NUM_MATCHED) / accepted_modules`  
  “Of everything the model accepted, how much looks extra (not matched to gold)?”  
  *Precision-ish at module level; high means duplicates/non-modules are being accepted.*

- **mean_fields_filled:** average fraction of the 6 fields that are non-empty in accepted records (0–1).  
  *Completeness, not correctness.*

- **macro Token-F1 / macro ROUGE-L:** field-level text quality, averaged across fields.  
  *Token-F1 = word overlap; ROUGE-L = longest common subsequence (tolerates re-ordering).*

*NOTE*
- **Gemma caveat:** The finetuned adapters **were not applied at inference** in this pipeline; the results likely reflect near-base behavior. 
- However, even if we assume that Gemma-3-1B gives better quality output with adapters, its CPU runtime is quite heavy in this setup and shouldn't be considered for a production solution.
- So, instead of Gemma-3-1B, another decoder-only model of less than 1B parameters should be tested to make this study and conclusion more robust.

### Takeaways
- For quality on CPU, **T5-Base** performed best among the models tested.
- **BERT-NER** and **BERT-QA** are much faster but had lower field-level quality on this schema.
- **Gemma-3-1B** is not practical on CPU in this setup (very high latency).

## Reproducing the reported numbers
### T5 (quality-focused; CPU only)
```
python run_pipeline.py t5 --limit 10 --max-chunks 60 --max-new-tokens 160
```

### QA/BERT (encoder-only QA)
```
python run_pipeline.py qa --limit 10
```

### NER/BERT (token tagger)
```
python run_pipeline.py ner --limit 10
```

### Gemma-3-1B (decoder-only; slow on CPU)
```
python run_pipeline.py gemma --limit 10 --max-chunks 60 --max-new-tokens 128
```
*Note:* Decoding uses `do_sample=False` (beam search). Minor variability can still occur due to library/runtime differences.

## Summary of evaluation
```
python aggregate_metrics_all.py
```

*Note:* The terminal prints a **COMPUTATIONAL (overall)** block (avg/p95 latency, throughput, peak RAM). Full details are also in `evaluation/metrics_summary_<mode>.csv`.

## Notes and Limits
- Tested on MacBook Pro (M2 Pro, 16 GB RAM), CPU-only.
- CPU-only runs are enforced inside the scripts.
- Current gold set (10 PDFs) is small; a larger rerun is planned before reporting final numbers.
- Strict Exact Match is intentionally harsh; field-level Token-F1 / ROUGE-L are the main quality metrics.
- Overlap-based module metrics assume gold/predicted modules are aligned by document order; if ordering differs, `pct_modules_identified` can undercount.

## Future work
- Explore a smaller/faster decoder-only and a larger encoder-decoder (less than 1B)
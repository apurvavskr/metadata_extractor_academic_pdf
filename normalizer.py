"""
normalizer.py — field-wise normalization + schema shaping for IE outputs

Purpose
  - Take raw candidates (from hints or models) and produce an evaluation-ready record:
      {
        "module_name":            {"value": str, "raw": str},
        "duration":               {"value": int|None, "unit": "semester|month|week|None", "raw": str},
        "language_of_instruction":{"value": "English|German|...", "raw": str},
        "semester":               {"value": str, "raw": str},
        "responsible_lecturer":   {"value": str, "raw": str},
        "credit_points":          {"value": int|None, "unit": "ECTS|None", "raw": str}
      }
  - Provide utilities to:
      * canonicalize model-emitted JSON keys to our schema (label→field synonym map)
      * normalize either the "best" string per field or multiple candidates (keep first non-empty)
      * validate minimal completeness (optional)

Design
  - Delegates per-field logic to `synonyms.normalize_field` (which uses minimal regex for numbers).
  - No heavy regex or layout parsing here—just string normalization and structuring.

Refs
  - Transformers output post-processing is commonly normalized to task schema; see HF pipelines docs:
    https://huggingface.co/docs/transformers
"""

from __future__ import annotations
from typing import Dict, List, Any, Optional

from synonyms import (
    CANON_FIELDS,
    canonicalize_predicted_kv,
    normalize_field,
)

SchemaValue = Dict[str, Any]
SchemaRecord = Dict[str, SchemaValue]


def pick_first_nonempty(values: List[str]) -> str:
    """Return first non-empty trimmed string or ''."""
    for v in values:
        if isinstance(v, str):
            vt = v.strip()
            if vt:
                return vt
    return ""


def normalize_candidates(candidates: Dict[str, List[str]]) -> SchemaRecord:
    """
    Normalize a dict of raw candidate strings per field into the schema.
    We pick the first non-empty candidate per field and normalize it.
    """
    out: SchemaRecord = {}
    for field in CANON_FIELDS:
        raw = pick_first_nonempty(candidates.get(field, []))
        out[field] = normalize_field(field, raw)
    return out


def _coerce_value_to_str(x: Any) -> str:
    """Helper: turn any scalar into a trimmed string safely."""
    if x is None:
        return ""
    if isinstance(x, (int, float)):
        return str(int(x)) if isinstance(x, float) and x.is_integer() else str(x)
    return str(x).strip()


def normalize_single_prediction(raw_pred: Dict[str, str], *, use_fuzzy_keys: bool = False) -> SchemaRecord:
    """
    Normalize a single JSON-like prediction (e.g., from T5/Gemma) into the schema.

    Steps:
      1) Canonicalize keys to our fields (maps 'ECTS'→'credit_points', 'Lang.'→'language_of_instruction', etc.)
      2) For each canonical field, normalize via `normalize_field`.
      3) NEW (permissive fallback): if normalization yields an empty/None 'value',
         keep the original raw string as the 'value' (so we don't lose valid info).
         - For credit_points/duration, we still keep whatever unit/value `normalize_field`
           found (if any); otherwise unit may remain None while value preserves raw.
    """
    canon = canonicalize_predicted_kv(raw_pred, use_fuzzy=use_fuzzy_keys)
    out: SchemaRecord = {}

    for field in CANON_FIELDS:
        raw_text = _coerce_value_to_str(canon.get(field, ""))

        # Run the strict/primary normalization
        norm = normalize_field(field, raw_text)

        # If value is empty/None but raw_text is non-empty, keep the raw as value.
        # This prevents the pipeline from dropping good strings like titles or "6".
        v = norm.get("value", None)
        v_str = _coerce_value_to_str(v)

        if (not v_str) and raw_text:
            # Preserve raw evidence
            norm["raw"] = raw_text
            # Keep raw as value so downstream token-F1/ROUGE-L can score partial matches
            norm["value"] = raw_text

            # Do NOT invent units here; if normalize_field didn't find unit, leave it as-is.
            # (For free-text fields there is no 'unit' key; for numeric fields, unit may stay None.)
        else:
            # Ensure 'raw' is always present
            norm.setdefault("raw", raw_text)

        out[field] = norm

    return out


def merge_hint_and_model(hints: Dict[str, List[str]], model_pred: Dict[str, str]) -> SchemaRecord:
    """
    Convenience: combine hints (lists) and a single model JSON dict.
    - Prefer the first non-empty hint; if empty, fall back to model value.
    - Then normalize.
    """
    # Canonicalize model keys
    canon_model = canonicalize_predicted_kv(model_pred, use_fuzzy=False)
    combined: Dict[str, List[str]] = {k: [] for k in CANON_FIELDS}
    for k in CANON_FIELDS:
        # hints (list) first
        for v in hints.get(k, []):
            if v and v not in combined[k]:
                combined[k].append(v)
        # then model single value (if any)
        mv = (canon_model.get(k, "") or "").strip()
        if mv and mv not in combined[k]:
            combined[k].append(mv)
    return normalize_candidates(combined)


def minimal_completeness(rec: SchemaRecord) -> Dict[str, bool]:
    """
    Quick, explainable completeness checks per field.
    - credit_points: has integer value
    - duration: has integer value and unit
    - language_of_instruction: has non-empty value
    - semester: non-empty value (free text ok)
    - responsible_lecturer: non-empty value
    - module_name: non-empty value
    """
    checks = {}
    cp = rec["credit_points"]
    dur = rec["duration"]
    checks["credit_points"] = (cp.get("value") is not None)
    checks["duration"] = (dur.get("value") is not None) and bool(dur.get("unit"))
    checks["language_of_instruction"] = bool(rec["language_of_instruction"].get("value"))
    checks["semester"] = bool(rec["semester"].get("value"))
    checks["responsible_lecturer"] = bool(rec["responsible_lecturer"].get("value"))
    checks["module_name"] = bool(rec["module_name"].get("value"))
    return checks


# ---------------------------
# Tiny self-test
# ---------------------------
if __name__ == "__main__":
    # Hints-only example
    hints = {
        "language_of_instruction": ["engl."],
        "credit_points": ["6"],
        "semester": ["1 or 2"],
        "responsible_lecturer": ["Prof. Dr. X Y"],
        "module_name": ["Data Integration"],
        "duration": ["1 sem"],
    }
    rec = normalize_candidates(hints)
    assert rec["language_of_instruction"]["value"] == "English"
    assert rec["credit_points"]["value"] == 6
    assert rec["duration"]["unit"] == "semester"
    assert rec["module_name"]["value"] == "Data Integration"

    # Model JSON example with mixed keys
    model_pred = {"ECTS": "6 CP", "Lang.": "engl.", "Module Title": "Data Integration"}
    rec2 = normalize_single_prediction(model_pred)
    # permissive fallback still normalizes when possible
    assert rec2["credit_points"]["value"] in (6, "6", "6 CP")
    assert rec2["language_of_instruction"]["value"] in ("English", "engl.")
    assert rec2["module_name"]["value"] == "Data Integration"

    # Merge hints + model
    merged = merge_hint_and_model(hints, model_pred)
    checks = minimal_completeness(merged)
    assert all(isinstance(v, bool) for v in checks.values())

    print("normalizer.py self-test OK")

# Added to accept a chunk as module information only if the chunk has at least module name and credit points in it
from typing import Dict, Any

def plausible_cp(cp: Dict[str, Any]) -> bool:
    """Accept CP only if integer value is within a reasonable range (1..40)."""
    v = cp.get("value")
    if v is None:
        return False
    try:
        v = int(v)
    except Exception:
        return False
    return 1 <= v <= 40

def plausible_title(name: Dict[str, Any]) -> bool:
    """Reject headings like 'Module 2.1' or bare numbers; require a few letters."""
    s = (name.get("value") or "").strip()
    if not s:
        return False
    low = s.lower()
    # reject pure numbering
    if low.startswith("module ") and any(ch.isdigit() for ch in low) and len(low.split()) <= 3:
        return False
    if all(not ch.isalpha() for ch in s):  # no letters at all
        return False
    # length sanity
    return 3 <= len(s) <= 200

def accept_record(rec: Dict[str, Dict[str, Any]]) -> bool:
    """Final acceptance rule: must have sensible module_name AND credit_points."""
    name = (rec.get("module_name", {}).get("value") or "").strip()
    cpv  = rec.get("credit_points", {}).get("value")
    if not name:
        return False
    try:
        cp_int = int(cpv) if cpv is not None else None
    except Exception:
        cp_int = None
    return cp_int is not None and 1 <= cp_int <= 40
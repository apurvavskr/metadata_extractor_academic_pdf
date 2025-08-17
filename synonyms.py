"""
shared label→field mapping and value normalization
Refs:
  - HF Transformers (pipelines use canonical JSON keys): https://huggingface.co/docs/transformers
  - RapidFuzz (optional fuzzy label matching): https://github.com/maxbachmann/RapidFuzz
Design:
  - No regex for discovery; only minimal, readable regex for numeric/unit normalization.
  - Dictionary-first mapping; optional fuzzy fallback (off by default).
"""

from typing import Dict, Optional, Any
import re

# Safe placeholders so static checkers don't complain if RapidFuzz is missing
rf_process: Any = None
rf_fuzz: Any = None
_HAS_RAPIDFUZZ = False
try:
    from rapidfuzz import process as rf_process, fuzz as rf_fuzz  # optional
    _HAS_RAPIDFUZZ = True
except Exception:
    _HAS_RAPIDFUZZ = False

# ---------------------------
# Canonical IE fields
# ---------------------------
CANON_FIELDS = [
    "module_name",
    "duration",
    "language_of_instruction",
    "semester",
    "responsible_lecturer",
    "credit_points",
]

# ---------------------------
# Label → Canonical field map (lowercased keys)
# Includes English + common German/abbr. variants seen in samples
# ---------------------------
LABEL_TO_FIELD: Dict[str, str] = {
    # credit points
    "ects": "credit_points",
    "cp": "credit_points",
    "lp": "credit_points",
    "credits": "credit_points",
    "credit points": "credit_points",
    "leistungspunkte": "credit_points",

    # language of instruction
    "language of instruction": "language_of_instruction",
    "language": "language_of_instruction",
    "lang.": "language_of_instruction",
    "unterrichtssprache": "language_of_instruction",
    "lehrsprache": "language_of_instruction",
    "sprache": "language_of_instruction",

    # duration
    "duration": "duration",
    "length": "duration",
    "dauer": "duration",

    # semester / term
    "semester": "semester",
    "sem.": "semester",
    "sem": "semester",
    "term": "semester",
    "turn": "semester",
    "ws": "semester",  # winter semester
    "ss": "semester",  # summer semester

    # responsible lecturer / coordinator
    "responsible lecturer": "responsible_lecturer",
    "module coordinator": "responsible_lecturer",
    "module head": "responsible_lecturer",
    "responsible for the module": "responsible_lecturer",
    "modulverantwortliche": "responsible_lecturer",
    "modulverantwortlicher": "responsible_lecturer",
    "responsible person": "responsible_lecturer",
    "coordinator": "responsible_lecturer",

    # module name/title
    "module title": "module_name",
    "module name": "module_name",
    "modulbezeichnung": "module_name",
    "titel": "module_name",
    "title": "module_name",
}

# ---------------------------
# Language canonicalization
# ---------------------------
LANG_NORMAL: Dict[str, str] = {
    "english": "English",
    "englisch": "English",
    "engl.": "English",
    "en": "English",
    "german": "German",
    "deutsch": "German",
    "deu.": "German",
    "de": "German",
    "french": "French",
    "französisch": "French",
    "fr": "French",
}

# Units for credit points
UNIT_NORMAL: Dict[str, str] = {
    "cp": "ECTS",
    "ects": "ECTS",
    "lp": "ECTS",
}

# Duration unit variants
DURATION_UNITS: Dict[str, str] = {
    # semester
    "semester": "semester", "sem": "semester", "sem.": "semester",
    # months
    "month": "month", "months": "month",
    "monat": "month", "monate": "month",
    # weeks
    "week": "week", "weeks": "week",
    "woche": "week", "wochen": "week",
}

# ---------------------------
# Helpers
# ---------------------------
def _clean_label(s: str) -> str:
    s = (s or "").strip().lower()
    # do NOT strip '.', we want "lang." to remain "lang."
    s = s.rstrip(" :;-")
    return s

def canonical_field(label: str, use_fuzzy: bool = False, score_cutoff: int = 90) -> Optional[str]:
    """
    Map a free-text label to a canonical field using dict lookup (and optional fuzzy).
    Returns None if no good match found.
    """
    key = _clean_label(label)
    if key in LABEL_TO_FIELD:
        return LABEL_TO_FIELD[key]
    if use_fuzzy and _HAS_RAPIDFUZZ and rf_process and rf_fuzz:
        match = rf_process.extractOne(
            key, LABEL_TO_FIELD.keys(),
            scorer=rf_fuzz.ratio, score_cutoff=score_cutoff
        )
        if match:
            return LABEL_TO_FIELD[match[0]]
    return None

# ---------------------------
# Normalizers (minimal regex; readable)
# ---------------------------
_num_re = re.compile(r"\d+")
_num_unit_re = re.compile(r"\d+")

def normalize_credit_points(raw_value: str) -> Dict[str, Any]:
    """
    Normalize credit points into {value:int, unit:'ECTS', raw:str}.
    Accepts shapes like '6', '6 CP', 'ECTS 6', 'LP: 6'.
    Minimal regex for number; unit decided by presence of cp/ects/lp tokens.
    """
    raw = (raw_value or "").strip()
    low = raw.lower()
    # find first integer
    m = _num_re.search(low)
    value = int(m.group(0)) if m else None

    unit = None
    for tok, canon in UNIT_NORMAL.items():
        if f" {tok}" in f" {low} ":
            unit = canon
            break
    if unit is None:
        # Default to ECTS in EU academic context if a number is present
        unit = "ECTS" if value is not None else None

    return {"value": value, "unit": unit, "raw": raw}

def normalize_duration(raw_value: str) -> Dict[str, Any]:
    """
    Normalize duration into {value:int, unit∈{semester,month,week}, raw:str}.
    Accepts '1', '1 sem', '1 semester', '4 weeks', '6 Monate', etc.
    Strategy: find integer; pick the first known unit token; default to 'semester' if ambiguous.
    """
    raw = (raw_value or "").strip()
    low = raw.lower()

    # integer value
    m = _num_unit_re.search(low)
    value = int(m.group(0)) if m else None

    # pick a unit by token presence
    unit = None
    for k, canon in DURATION_UNITS.items():
        if f" {k}" in f" {low} ":
            unit = canon
            break

    # default if we saw a number but no unit
    if unit is None and value is not None:
        unit = "semester"

    return {"value": value, "unit": unit, "raw": raw}

def normalize_language(raw_value: str) -> Dict[str, Any]:
    """
    Normalize language into {value: Canonical, raw:str}.
    Uses dictionary mapping; if unknown, returns original as value.
    """
    raw = (raw_value or "").strip()
    low = raw.lower()
    value = LANG_NORMAL.get(low, raw if raw else "")
    return {"value": value, "raw": raw}

def pass_through(raw_value: str) -> Dict[str, Any]:
    """Keep raw string; mirror into value (trimmed)."""
    raw = (raw_value or "").strip()
    return {"value": raw, "raw": raw}

# ---------------------------
# Canonicalize JSON-like dicts from models
# - Renames keys using LABEL_TO_FIELD (with optional fuzzy)
# - Returns a dict restricted to CANON_FIELDS
# ---------------------------
def canonicalize_predicted_kv(pred: Dict[str, str], use_fuzzy: bool = False) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in (pred or {}).items():
        field = canonical_field(k, use_fuzzy=use_fuzzy)
        if field:
            out[field] = v
    # keep only canonical fields
    return {k: out.get(k, "") for k in CANON_FIELDS}

# ---------------------------
# Field-wise normalizer dispatcher
# ---------------------------
def normalize_field(field: str, raw_value: str) -> Dict[str, Any]:
    if field == "credit_points":
        return normalize_credit_points(raw_value)
    if field == "duration":
        return normalize_duration(raw_value)
    if field == "language_of_instruction":
        return normalize_language(raw_value)
    # these remain free text for now
    if field in ("semester", "responsible_lecturer", "module_name"):
        return pass_through(raw_value)
    # unknown field: pass through
    return pass_through(raw_value)

# ---------------------------
# Tiny self-test (run: python synonyms.py)
# ---------------------------
if __name__ == "__main__":
    # Label mapping
    assert canonical_field("ECTS") == "credit_points"
    assert canonical_field("Lang.") == "language_of_instruction"
    assert canonical_field("Module Head") == "responsible_lecturer"

    # Credit points
    assert normalize_credit_points("6 CP")["value"] == 6
    assert normalize_credit_points("LP: 5")["unit"] == "ECTS"

    # Duration
    assert normalize_duration("1 sem")["unit"] == "semester"
    assert normalize_duration("4 weeks")["unit"] == "week"
    assert normalize_duration("2")["unit"] == "semester"  # default

    # Language
    assert normalize_language("engl.")["value"] == "English"

    # Canonicalize model JSON
    js = {"ECTS": "6", "Lang.": "engl.", "Module Title": "Data Integration"}
    canon = canonicalize_predicted_kv(js)
    assert set(canon.keys()) == set(CANON_FIELDS)
    print("synonyms.py self-test OK")
"""
lightweight key–value hints from tables and colon-lines

Purpose:
  - Derive cheap, high-precision candidates from:
      1) Markdown tables inside [TABLE START] ... [TABLE END]
      2) Simple "Label: value" lines in prose
  - Map labels to canonical fields via synonyms.LABEL_TO_FIELD (dict; optional fuzzy).
  - Return a per-field dict of raw strings (normalization happens later).
  - Provide an optional `render_hints_footer()` for appending to chunks to help generators.

Design:
  - No heavy regex; line-based parsing + dictionary lookups.
  - Works with uneven tables because we read row-wise cells rather than fixed columns.
  - Leaves original chunk text untouched; this module only *reads*.

Refs:
  - Markdown table basics (we treat '|' as a delimiter and ignore alignment rows like ':---'):
    https://www.markdownguide.org/extended-syntax/#tables
"""

from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import re

from synonyms import (
    LABEL_TO_FIELD, CANON_FIELDS, canonical_field,
)

# Reuse the same table block splitter pattern as in chunker
RE_TABLE_BLOCK = re.compile(r"\[TABLE START\](.*?)\[TABLE END\]", flags=re.S | re.I)

# Alignment row matcher (e.g., |:---|---:|:---:|)
ALIGN_PATTERN = re.compile(r"^:?-{3,}:?$")


def _split_rows(md_block: str) -> List[List[str]]:
    """
    Split a markdown table block (without [TABLE START]/[TABLE END]) into rows of cells.
    - Keeps it robust for uneven columns by padding shorter rows.
    - Skips pure alignment rows.
    """
    lines = [ln.strip() for ln in md_block.strip().splitlines() if ln.strip()]
    # Remove likely header separators (alignment rows)
    cleaned: List[str] = []
    for ln in lines:
        # drop lines that look like pure alignment rows across all pipes
        parts = [c.strip() for c in ln.split("|")]
        # If all non-empty parts are alignment tokens, skip
        if parts and all((p == "" or ALIGN_PATTERN.match(p)) for p in parts):
            continue
        cleaned.append(ln)

    rows: List[List[str]] = []
    for ln in cleaned:
        # Ensure we treat both leading/trailing pipes consistently
        cells = [c.strip() for c in ln.strip("|").split("|")]
        rows.append(cells)

    # Normalize row lengths (pad to max length with empty strings)
    if not rows:
        return []
    max_len = max(len(r) for r in rows)
    norm = [r + [""] * (max_len - len(r)) for r in rows]
    return norm


def _kv_from_table_rows(rows: List[List[str]], use_fuzzy: bool = False) -> Dict[str, List[str]]:
    """
    Heuristic KV extraction from row-wise cells:
      - If a row has exactly 2 non-empty cells -> treat as Label | Value.
      - Else, scan adjacent pairs for Label | Value patterns.
      - Map label via synonyms.canonical_field (dict lookup; optional fuzzy).
    Returns: {canonical_field: [raw_value, ...]}
    """
    out: Dict[str, List[str]] = {k: [] for k in CANON_FIELDS}
    for row in rows:
        non_empty = [(i, c) for i, c in enumerate(row) if c.strip()]
        if not non_empty:
            continue

        # Case A: clear 2-cell KV row
        if len(non_empty) == 2:
            _, left = non_empty[0]
            _, right = non_empty[1]
            field = canonical_field(left, use_fuzzy=use_fuzzy)
            if field and right.strip():
                out[field].append(right.strip())
            continue

        # Case B: scan adjacent pairs for plausible KV
        for i in range(len(row) - 1):
            left, right = row[i].strip(), row[i + 1].strip()
            if not left or not right:
                continue
            field = canonical_field(left, use_fuzzy=use_fuzzy)
            if field:
                out[field].append(right)
                # don't break; a row may contain multiple KVs (e.g., Title | X | ECTS | 6)
    return out


def _kv_from_colon_lines(text_block: str, use_fuzzy: bool = False) -> Dict[str, List[str]]:
    """
    Extract KV pairs from lines like "Label: value".
    - We avoid heavy regex: split at the first ':' if present and non-leading.
    - Map label via synonyms.canonical_field.
    """
    out: Dict[str, List[str]] = {k: [] for k in CANON_FIELDS}
    for ln in text_block.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        # must contain a colon after at least 1 character
        if ":" in ln:
            idx = ln.find(":")
            if idx > 0:
                label = ln[:idx].strip()
                value = ln[idx + 1 :].strip()
                field = canonical_field(label, use_fuzzy=use_fuzzy)
                if field and value:
                    out[field].append(value)
    return out


def merge_hint_dicts(hints_list: List[Dict[str, List[str]]]) -> Dict[str, List[str]]:
    """Merge multiple {field:[values]} dicts, preserving order and removing duplicates."""
    out: Dict[str, List[str]] = {k: [] for k in CANON_FIELDS}
    for hints in hints_list:
        for k in CANON_FIELDS:
            for v in hints.get(k, []):
                if v and v not in out[k]:
                    out[k].append(v)
    return out


def extract_hints(chunk_text: str, use_fuzzy: bool = False) -> Dict[str, List[str]]:
    """
    Main entry point:
      - Find all [TABLE START] ... [TABLE END] blocks; extract KV from each.
      - Extract KV from colon-lines in the non-table text.
      - Merge into a dict: {field: [raw_values...]} (unnormalized).
    """
    hints_acc: List[Dict[str, List[str]]] = []

    # 1) Tables
    for m in RE_TABLE_BLOCK.finditer(chunk_text):
        table_md = m.group(1)
        rows = _split_rows(table_md)
        if rows:
            hints_acc.append(_kv_from_table_rows(rows, use_fuzzy=use_fuzzy))

    # 2) Non-table text blocks (remove tables to avoid double counting)
    non_table_text = RE_TABLE_BLOCK.sub(" ", chunk_text).strip()
    if non_table_text:
        hints_acc.append(_kv_from_colon_lines(non_table_text, use_fuzzy=use_fuzzy))

    return merge_hint_dicts(hints_acc)


def render_hints_footer(hints: Dict[str, List[str]], max_per_field: int = 1) -> str:
    """
    Produce a compact 'HINTS:' line you can append to a chunk to aid generators.
    Example:
      HINTS: language_of_instruction=English; credit_points=6; semester="1 or 2"
    """
    parts: List[str] = []
    for k in CANON_FIELDS:
        vals = hints.get(k, [])[:max_per_field]
        if not vals:
            continue
        # keep raw values verbatim, quote if they contain spaces
        pretty = []
        for v in vals:
            v = v.strip()
            if (" " in v or "\t" in v) and not (v.startswith('"') and v.endswith('"')):
                v = f"\"{v}\""
            pretty.append(v)
        parts.append(f"{k}=" + (pretty[0] if len(pretty) == 1 else "[" + ", ".join(pretty) + "]"))
    return ("HINTS: " + "; ".join(parts)) if parts else ""


# ---------------------------
# Tiny self-test
# ---------------------------
if __name__ == "__main__":
    sample = """
[TABLE START]
| Lang. | engl. |
| ECTS  | 6     |
| Sem.  | 1 or 2|
[TABLE END]

Responsible Lecturer: Prof. Dr. X Y
"""
    hints = extract_hints(sample)
    print("Hints:", hints)
    print("Footer:", render_hints_footer(hints))
"""
page/table-aware chunking with a tiny module-like classifier

Design goals:
  - Consume text produced by your extractor, which includes:
      "=== Page N ===" page markers
      "[TABLE START] ... [TABLE END]" table blocks (markdown inside)
  - Return small, module-focused chunks suitable for CPU-only IE.
  - Skip obvious non-module sections (TOCs, catalogs, prefaces) with a tiny gatekeeper.
  - Minimal regex; rely on dictionaries and line-aware heuristics.

Refs:
  - PyMuPDF (page blocks) docs: https://pymupdf.readthedocs.io/
  - pdfplumber (table extraction) docs: https://github.com/jsvine/pdfplumber
"""

from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import re

# --- Soft dependencies from our synonyms module (labels, canonical fields) ---
from synonyms import LABEL_TO_FIELD, CANON_FIELDS

# Minimal regex (kept readable)
RE_PAGE_SPLIT = re.compile(r"\n=+\s*Page\s+\d+\s*=+\n")
RE_TABLE_BLOCK = re.compile(r"(\[TABLE START\].*?\[TABLE END\])", flags=re.S)
RE_MODULE_HEADING = re.compile(r"\bmodule\s+\d+(?:\.\d+)?\b", flags=re.I)  # simple cue like "Module 2.1"

@dataclass
class Chunk:
    text: str
    page_ids: List[int]
    score: int  # module-likeness score (>=1 means likely module)
    reason: str  # short explanation of how we formed the chunk


class Chunker:
    """
    Page/table-aware chunker with a tiny classifier.

    Pipeline:
      1) Split into pages by "=== Page N ===".
      2) Within each page, separate table blocks from prose (preserve both).
      3) Score each page (module-likeness vs catalog-like).
      4) Build chunks:
         - If page score is low -> skip (likely non-module).
         - Else, look for 'strong cues' (labels or "Module X.Y") to start a module chunk.
           Accumulate subsequent lines/tables until the next strong cue or page end.
         - Fallback: if no strong cue but page is module-like, use the whole page as one chunk.

    Notes:
      - We do NOT parse tables here; we just preserve them. Hints extraction happens later.
      - Minimal regex is used only for page/table markers and a simple "Module X.Y" cue.
    """

    def __init__(self,
                 min_module_score: int = 1,
                 lookahead_pages: int = 0,
                 max_chars: int = 5000):
        """
        Args:
          min_module_score: threshold for deciding a page/chunk is module-like.
          lookahead_pages: if >0, allow merging with next pages when cues continue (kept 0 for now).
          max_chars: if a chunk grows beyond this, split conservatively by paragraph.
        """
        self.min_module_score = min_module_score
        self.lookahead_pages = lookahead_pages
        self.max_chars = max_chars

        # Precompute lowercase label vocabulary (for quick 'contains' checks)
        self._label_vocab = set(LABEL_TO_FIELD.keys())

        # Common catalog/TOC headers to penalize
        self._catalog_headers = {
            "course id", "room", "start", "end", "ects total", "ects/term", "ects per term",
            "time", "weekday", "lecturer", "location", "type", "group"
        }

        # Tokens that strongly suggest a module metadata presence
        self._module_value_tokens = {"ects", "cp", "lp", "lang.", "language"}

    # -------------------
    # Public API
    # -------------------
    def chunk(self, text: str) -> List[Chunk]:
        """Return a list of module-focused chunks."""
        pages = self._split_pages(text)
        chunks: List[Chunk] = []

        for page_idx, page_text in enumerate(pages, start=1):
            # Tokenize page into items while preserving tables
            items = self._split_tables_keep(page_text)

            # Score page
            score, details = self._score_module_like(page_text)

            if score < self.min_module_score:
                # Skip obvious non-module pages
                continue

            # Build chunks inside this page using strong cues
            page_chunks = self._build_chunks_in_page(items, page_idx)
            if not page_chunks:
                # Fallback: whole page as one chunk
                txt = page_text.strip()
                if txt:
                    chunks.append(self._finalize_chunk(txt, [page_idx], score, f"fallback_page score={score}; {details}"))
                continue

            # Post-process long chunks
            for c in page_chunks:
                split_chunks = self._split_if_too_long(c)
                chunks.extend(split_chunks)

        return chunks

    # -------------------
    # Internal helpers
    # -------------------
    def _split_pages(self, text: str) -> List[str]:
        parts = RE_PAGE_SPLIT.split(text)
        # If no explicit markers, treat entire text as a single page
        if len(parts) == 1:
            return [text]
        # The split may produce a leading empty segment; strip empties
        return [p for p in (seg.strip() for seg in parts) if p]

    def _split_tables_keep(self, page_text: str) -> List[Tuple[str, str]]:
        """
        Return a list of (type, content) where type ∈ {"table","text"}.
        Keeps original order.
        """
        segments = RE_TABLE_BLOCK.split(page_text)
        items: List[Tuple[str, str]] = []
        for seg in segments:
            if not seg or not seg.strip():
                continue
            st = seg.strip()
            if st.startswith("[TABLE START]"):
                items.append(("table", st))
            else:
                items.extend(("text", block) for block in self._split_paragraphs(st))
        return items

    def _split_paragraphs(self, text: str) -> List[str]:
        # Light paragraph split: double newline or markdown table boundary already handled outside
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        return paras if paras else ([text.strip()] if text.strip() else [])

    def _score_module_like(self, text: str) -> Tuple[int, str]:
        """
        Tiny gatekeeper: +1 for module signals, -1 for catalog/TOC signals.
        Decision is deliberately simple and explainable.
        """
        lines = [ln.strip().lower() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return 0, "empty"

        pos = 0
        neg = 0

        # Positive signals
        # - Any known label token present anywhere
        if any(any(lab in ln for lab in self._label_vocab) for ln in lines):
            pos += 1
        # - A simple "module X(.Y)" cue
        if any(RE_MODULE_HEADING.search(ln) for ln in lines):
            pos += 1
        # - ECTS/CP/LP or Language token and a number on the same line
        for ln in lines:
            if any(tok in ln for tok in self._module_value_tokens):
                # "number on same line" without heavy regex: check any digit char present
                if any(ch.isdigit() for ch in ln) or "english" in ln or "deutsch" in ln or "german" in ln:
                    pos += 1
                    break

        # Negative signals (catalog/TOC-like)
        # - Many short lines dominated by headers such as "course id | room | start"
        short_lines = sum(1 for ln in lines if len(ln) <= 40)
        if short_lines >= max(6, len(lines)//2):
            # Check if typical catalog headers appear
            if any(h in " ".join(lines[:10]) for h in self._catalog_headers):
                neg += 1

        score = pos - neg
        details = f"pos={pos} neg={neg}"
        return score, details

    def _is_strong_cue(self, text_block: str) -> bool:
        """
        Strong cue to start a new module chunk: presence of a label token
        or an explicit 'module X(.Y)' cue.
        """
        low = text_block.strip().lower()
        if not low:
            return False
        if any(lab in low for lab in self._label_vocab):
            return True
        if RE_MODULE_HEADING.search(low):
            return True
        return False

    def _build_chunks_in_page(self, items: List[Tuple[str, str]], page_idx: int) -> List[Chunk]:
        chunks: List[Chunk] = []
        cur: List[str] = []
        in_chunk = False
        reasons: List[str] = []

        for kind, content in items:
            if kind == "text":
                if self._is_strong_cue(content):
                    # start a new chunk
                    if in_chunk and cur:
                        chunks.append(self._finalize_chunk("\n\n".join(cur), [page_idx], 1, "; ".join(reasons) or "strong cues"))
                        cur, reasons = [], []
                    in_chunk = True
                    reasons.append("strong-cue:text")
                    cur.append(content)
                else:
                    if in_chunk:
                        cur.append(content)
            else:  # table
                # A table with label-like headers is also a cue
                table_low = content.lower()
                table_is_cue = any(lab in table_low for lab in self._label_vocab)
                if table_is_cue and not in_chunk:
                    in_chunk = True
                    reasons.append("strong-cue:table")
                if in_chunk:
                    cur.append(content)

        if in_chunk and cur:
            chunks.append(self._finalize_chunk("\n\n".join(cur), [page_idx], 1, "; ".join(reasons) or "strong cues"))

        return chunks

    def _split_if_too_long(self, chunk: Chunk) -> List[Chunk]:
        txt = chunk.text
        if len(txt) <= self.max_chars:
            return [chunk]
        # Conservative split by paragraphs
        paras = self._split_paragraphs(txt)
        acc: List[str] = []
        out: List[Chunk] = []
        for p in paras:
            nxt = ("\n\n".join(acc + [p])).strip()
            if len(nxt) > self.max_chars and acc:
                out.append(self._finalize_chunk("\n\n".join(acc), chunk.page_ids, chunk.score, chunk.reason + "; split"))
                acc = [p]
            else:
                acc.append(p)
        if acc:
            out.append(self._finalize_chunk("\n\n".join(acc), chunk.page_ids, chunk.score, chunk.reason + "; split"))
        return out

    def _finalize_chunk(self, text: str, page_ids: List[int], score: int, reason: str) -> Chunk:
        return Chunk(text=text.strip(), page_ids=page_ids, score=score, reason=reason)


# ---------------------------
# Tiny self-test
# ---------------------------
if __name__ == "__main__":
    sample = """
=== Page 1 ===
Intro text about the program, vision and learning culture.

=== Page 2 ===
[TABLE START]
| Module | 2.1 | Title | Data Integration |
| Lang. | engl. | ECTS | 6 |
[TABLE END]

Module Profile:
Some prose about objectives.

Responsible Lecturer: Prof. Dr. X Y
"""

    ch = Chunker()
    chunks = ch.chunk(sample)
    print(f"Found {len(chunks)} chunk(s).")
    for i, c in enumerate(chunks, 1):
        print(f"\n--- Chunk {i} ---")
        print("pages:", c.page_ids, "score:", c.score, "reason:", c.reason)
        print(c.text[:300], "...")
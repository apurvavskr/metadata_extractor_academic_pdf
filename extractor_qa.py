"""
extractor_qa.py — Single-model mode: BERT-QA over top-K relevant chunks
"""
from __future__ import annotations
"""
Refs:
  - Hugging Face Transformers — QA pipeline:
    https://huggingface.co/docs/transformers/en/main_classes/pipelines#question-answering
  - Auto classes:
    https://huggingface.co/docs/transformers/en/model_doc/auto
"""

from dataclasses import dataclass
from typing import Dict, List, Any, Optional
import os
import re

from dotenv import load_dotenv; load_dotenv()
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, pipeline

# Local modules
from chunker import Chunker, Chunk
from hints import extract_hints
from synonyms import LABEL_TO_FIELD, CANON_FIELDS
from normalizer import normalize_candidates

# ---------------------------
# Questions per field
# ---------------------------
QA_QUESTIONS: Dict[str, str] = {
    "language_of_instruction": "What is the Language of Instruction?",
    "credit_points": "How many ECTS (CP/LP) are assigned?",
    "duration": "What is the duration of the module (with unit)?",
    "semester": "In which semester(s) is the module offered?",
    "responsible_lecturer": "Who is the responsible lecturer or module coordinator?",
    "module_name": "What is the module name or title?",
}

# ---------------------------
# Result dataclasses
# ---------------------------
@dataclass
class FieldAnswer:
    answer: str
    score: float
    chunk_id: int

@dataclass
class QAResult:
    raw_answers: Dict[str, str]                # {field: answer_str}
    per_field: Dict[str, FieldAnswer]          # detailed info
    chosen_chunks: List[int]                   # chunk ids considered (top-K)
    chunks_meta: List[Dict[str, Any]]          # info about all chunks (len, score, reason)

class QAExtractor:
    """
    BERT-QA single-model mode (forced CPU).

    Usage:
        qa = QAExtractor("apurva-vasaikar/bert-qa-ie", hf_token=os.getenv("HF_TOKEN"))
        result = qa.predict(document_text, top_k=3)
    """

    # Small vocabularies (kept for windowing/heuristics; post-filter is now loose)
    LANG_TOKS = {"english", "engl.", "german", "deutsch", "deu.", "fr", "french", "französisch"}
    DUR_TOKS  = {"sem", "sem.", "semester", "week", "weeks", "woche", "wochen", "month", "months", "monat", "monate"}
    CP_TOKS   = {"ects", "cp", "lp"}
    _NUM_RE   = re.compile(r"\d+")

    def __init__(self, repo_id: str, hf_token: Optional[str] = None):
        self.repo_id = repo_id
        self.hf_token = hf_token
        self._chunker = Chunker()

        # Load tokenizer/model
        tok = AutoTokenizer.from_pretrained(repo_id, token=hf_token)
        mdl = AutoModelForQuestionAnswering.from_pretrained(repo_id, token=hf_token)

        # ---- Force CPU for consistency across OSes ----
        self.device = torch.device("cpu")
        mdl.to(self.device)
        print("Device set to use cpu")

        # CPU-only pipeline (device=-1)
        self._qa = pipeline("question-answering", model=mdl, tokenizer=tok, device=-1)

        # Precompute synonym vocab for quick contains checks
        self._label_vocab = set(LABEL_TO_FIELD.keys())
        self._value_tokens = {"ects", "cp", "lp", "lang.", "language"}

    # ---------------------------
    # Public API
    # ---------------------------
    def predict(self, full_text: str, top_k: int = 3) -> QAResult:
        # 1) Chunk
        chunks = self._chunker.chunk(full_text)

        # 2) Score chunks for relevance
        scored = [(i, self._score_chunk(ch)) for i, ch in enumerate(chunks)]
        ranked = sorted(scored, key=lambda x: x[1], reverse=True)
        keep_ids = [i for i, _ in ranked[:max(1, top_k)]]

        # 3) QA per field on top-K chunks (using local windows + loose post-filters)
        per_field: Dict[str, FieldAnswer] = {}
        raw_answers: Dict[str, str] = {}
        for field, question in QA_QUESTIONS.items():
            best = FieldAnswer(answer="", score=-1.0, chunk_id=-1)
            for cid in keep_ids:
                ch_text = chunks[cid].text
                # Try small windows first
                windows = self._candidate_windows_for_field(field, ch_text, max_windows=3, win_lines=2)
                for ctx in windows:
                    try:
                        out_obj = self._qa(question=question, context=ctx, top_k=1)
                        if isinstance(out_obj, list) and out_obj:
                            out = out_obj[0]
                        elif isinstance(out_obj, dict):
                            out = out_obj
                        else:
                            out = {}
                        ans = (out.get("answer") or "").strip()
                        score = float(out.get("score") or 0.0)
                        ans = self._postprocess_answer(field, ans)
                        if ans and score > best.score:
                            best = FieldAnswer(answer=ans, score=score, chunk_id=cid)
                    except Exception:
                        continue
                # if we already found something, skip whole-chunk fallback
                if best.answer:
                    continue
                # fallback: whole chunk
                try:
                    out_obj = self._qa(question=question, context=ch_text, top_k=1)
                    if isinstance(out_obj, list) and out_obj:
                        out = out_obj[0]
                    elif isinstance(out_obj, dict):
                        out = out_obj
                    else:
                        out = {}
                    ans = (out.get("answer") or "").strip()
                    score = float(out.get("score") or 0.0)
                    ans = self._postprocess_answer(field, ans)
                    if ans and score > best.score:
                        best = FieldAnswer(answer=ans, score=score, chunk_id=cid)
                except Exception:
                    pass
            per_field[field] = best
            raw_answers[field] = best.answer

        # 4) Meta
        chunks_meta = [
            {"id": i, "score": s, "chars": len(chunks[i].text), "pages": chunks[i].page_ids, "reason": chunks[i].reason}
            for i, s in scored
        ]
        return QAResult(
            raw_answers=raw_answers,
            per_field=per_field,
            chosen_chunks=keep_ids,
            chunks_meta=chunks_meta
        )

    def predict_normalized(self, full_text: str, top_k: int = 3) -> Dict[str, Dict[str, Any]]:
        """
        Convenience: run predict() and return a normalized, DB-ready record
        (first non-empty answer per field).
        """
        res = self.predict(full_text, top_k=top_k)
        return normalize_candidates({k: [v] if v else [] for k, v in res.raw_answers.items()})

    # ---------------------------
    # Internals
    # ---------------------------
    def _score_chunk(self, chunk: Chunk) -> float:
        """
        Simple relevance score:
          +1 if any label token appears
          +1 if 'module' + number appears
          +1 if a value-token (ects/cp/lp/lang./language) appears with a digit or a known language
          +0.2 * (#labels found by hints)
          small length penalty for very long chunks
        """
        txt = chunk.text
        low = txt.lower()

        score = 0.0
        if any(lab in low for lab in self._label_vocab):
            score += 1.0
        if "module" in low and any(ch.isdigit() for ch in low):
            score += 1.0
        if any(tok in low for tok in self._value_tokens):
            if any(ch.isdigit() for ch in low) or any(lang in low for lang in ("english", "german", "deutsch")):
                score += 1.0
        try:
            hints = extract_hints(txt, use_fuzzy=False)
            label_hits = sum(1 for k in hints if hints.get(k))
            score += 0.2 * label_hits
        except Exception:
            pass
        L = len(txt)
        if L > 4500: score -= 0.5
        elif L > 8000: score -= 1.0
        return score

    def _candidate_windows_for_field(self, field: str, chunk_text: str, max_windows: int = 3, win_lines: int = 2) -> List[str]:
        """
        Return up to `max_windows` small context windows (as strings) around lines that
        look relevant for a field. We search for label synonyms per field and
        take +/- `win_lines` lines around a hit. Fallback: whole chunk.
        """
        lines = [ln for ln in chunk_text.splitlines()]
        lows  = [ln.lower() for ln in lines]

        def around(idx: int) -> str:
            lo = max(0, idx - win_lines)
            hi = min(len(lines), idx + win_lines + 1)
            return "\n".join(lines[lo:hi]).strip()

        label_keys: List[str] = []
        if field == "credit_points":
            label_keys = ["ects", "cp", "lp", "leistungspunkte", "credit points", "credits"]
        elif field == "language_of_instruction":
            label_keys = ["language of instruction", "language", "lang.", "unterrichtssprache", "lehrsprache", "sprache"]
        elif field == "duration":
            label_keys = ["duration", "length", "dauer", "sem.", "semester", "weeks", "wochen", "months", "monate"]
        elif field == "semester":
            label_keys = ["semester", "sem.", "term", "turn", "ws", "ss"]
        elif field == "responsible_lecturer":
            label_keys = ["responsible lecturer", "module coordinator", "module head",
                          "responsible for the module", "modulverantwortliche", "modulverantwortlicher",
                          "responsible person", "coordinator"]
        elif field == "module_name":
            label_keys = ["module title", "module name", "modulbezeichnung", "titel", "title"]

        hits: List[int] = []
        for i, low in enumerate(lows):
            if any(k in low for k in label_keys):
                hits.append(i)

        # if no explicit labels, try generic tokens for some fields
        if not hits:
            toks = self.CP_TOKS if field == "credit_points" else (self.DUR_TOKS if field == "duration" else set())
            if toks:
                for i, low in enumerate(lows):
                    if any(t in low for t in toks):
                        hits.append(i)

        windows: List[str] = []
        seen_spans = set()
        for idx in hits:
            ctx = around(idx)
            span = (max(0, idx - win_lines), min(len(lines), idx + win_lines + 1))
            if span not in seen_spans and ctx:
                windows.append(ctx)
                seen_spans.add(span)
            if len(windows) >= max_windows:
                break

        if not windows:
            windows = [chunk_text.strip()]
        return windows

    def _postprocess_answer(self, field: str, ans: str) -> str:
        """Looser filtering: just strip, keep obvious abbreviations, and defer strict checks to normalizer."""
        if not ans:
            return ""
        ans = ans.strip()

        if field == "language_of_instruction":
            # Allow short forms like 'engl.'; normalization will map later
            return ans

        if field == "credit_points":
            # Keep if any digit appears; normalization will decide exact value/unit
            return ans if any(ch.isdigit() for ch in ans) else ""

        if field == "duration":
            # Keep bare numbers or number+unit; normalization will decide later
            return ans if any(ch.isdigit() for ch in ans) else ""

        # For other text fields, just strip (module_name, semester, responsible_lecturer)
        return ans


# ---------------------------
# Tiny smoke test
# ---------------------------
if __name__ == "__main__":
    SAMPLE = """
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
    token = os.getenv("HF_TOKEN")
    repo = os.getenv("QA_REPO", "apurva-vasaikar/bert-qa-ie")

    if not token:
        print("HF_TOKEN not set — create a .env with HF_TOKEN=... or export it.")
    else:
        qa = QAExtractor(repo_id=repo, hf_token=token)
        res = qa.predict(SAMPLE, top_k=2)
        print("Chosen chunks:", res.chosen_chunks)
        for f in CANON_FIELDS:
            fa = res.per_field[f]
            print(f"{f:>24}: {fa.answer!r}  (score={fa.score:.3f}, chunk={fa.chunk_id})")
# extractor_ner.py
# BERT-NER IE with CPU-only + QA/T5-style chunk ranking.

from __future__ import annotations
import os, re
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from dotenv import load_dotenv; load_dotenv()
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

from chunker import Chunker, Chunk
from synonyms import CANON_FIELDS, LABEL_TO_FIELD
from hints import extract_hints
from normalizer import normalize_candidates

LABEL2FIELD = {
    "MODULE_NAME": "module_name",
    "TITLE": "module_name",
    "LECTURER": "responsible_lecturer",
    "RESPONSIBLE_LECTURER": "responsible_lecturer",
    "LANGUAGE": "language_of_instruction",
    "LANG": "language_of_instruction",
    "CP": "credit_points",
    "ECTS": "credit_points",
    "CREDIT_POINTS": "credit_points",
    "DURATION": "duration",
    "SEMESTER": "semester",
}

CP_RE = re.compile(r'\b(?:(\d{1,2})\s*(ECTS|CP)|(?:ECTS|CP)\s*(\d{1,2}))\b', flags=re.I)

@dataclass
class NERResult:
    raw_candidates: Dict[str, List[str]]
    normalized: Dict[str, Dict[str, Any]]
    chosen_chunks: List[int]
    chunks_meta: List[Dict[str, Any]]

class NERExtractor:
    def __init__(self, repo_id: str, hf_token: Optional[str] = None):
        self._chunker = Chunker()

        # Load on CPU; force pipeline to CPU
        tok = AutoTokenizer.from_pretrained(repo_id, token=hf_token)
        mdl = AutoModelForTokenClassification.from_pretrained(repo_id, token=hf_token)
        self._pipe = pipeline(
            "token-classification",
            model=mdl,
            tokenizer=tok,
            aggregation_strategy="simple",
            device=-1,   # <- force CPU (no MPS/CUDA)
        )
        print("Device set to use cpu")

        # For ranking chunks like QA/T5
        self._label_vocab = set(LABEL_TO_FIELD.keys())
        self._value_tokens = {"ects", "cp", "lp", "lang.", "language"}

    def predict(self, full_text: str, top_k_chunks: int = 3) -> NERResult:
        chunks = self._chunker.chunk(full_text)

        # --- score + rank chunks (same heuristic family as QA/T5) ---
        scored = [(i, self._score_chunk(ch)) for i, ch in enumerate(chunks)]
        ranked = sorted(scored, key=lambda x: x[1], reverse=True)
        chosen = [i for i, _ in ranked[:max(1, top_k_chunks)]]

        candidates: Dict[str, List[str]] = {k: [] for k in CANON_FIELDS}
        meta: List[Dict[str, Any]] = []

        for cid in chosen:
            text = chunks[cid].text
            ents = self._pipe(text)

            for ent in ents:
                label = (ent.get("entity_group") or ent.get("entity") or "").upper().strip()
                word = (ent.get("word") or "").strip()
                if not label or not word:
                    continue
                if "-" in label:
                    label = label.split("-", 1)[-1].strip()

                field = LABEL2FIELD.get(label)
                if not field:
                    continue

                wclean = word.strip().strip(",.;:()[]")
                if not wclean:
                    continue
                # keep digits like "6"; drop ultra-short non-digits
                if len(wclean) <= 2 and not any(ch.isdigit() for ch in wclean):
                    continue

                if wclean not in candidates[field]:
                    candidates[field].append(wclean)

            # also pick CP from raw text (helps when model splits tokens)
            for m in CP_RE.finditer(text):
                num = m.group(1) or m.group(3)
                if num and num not in candidates["credit_points"]:
                    candidates["credit_points"].append(num)

            meta.append({
                "id": cid,
                "chars": len(text),
                "pages": chunks[cid].page_ids,
                "reason": chunks[cid].reason
            })

        # prefer largest CP ≤ 50
        cp_nums = [int(x) for x in candidates["credit_points"] if x.isdigit()]
        if cp_nums:
            best = max([n for n in cp_nums if n <= 50] or cp_nums)
            candidates["credit_points"] = [str(best)]

        norm = normalize_candidates(candidates)
        return NERResult(candidates, norm, chosen, meta)

    # ---- same scoring flavor as QA/T5 ----
    def _score_chunk(self, chunk: Chunk) -> float:
        """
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


if __name__ == "__main__":
    token = os.getenv("HF_TOKEN")
    repo = os.getenv("NER_REPO", "apurva-vasaikar/bert-ner-ie")
    if not token:
        print("HF_TOKEN not set — create a .env with HF_TOKEN=... or export it.")
    else:
        SAMPLE = """
=== Page 2 ===
[TABLE START]
| Module | 2.1 | Title | Data Integration |
| Lang. | engl. | ECTS | 6 |
[TABLE END]

Responsible Lecturer: Prof. Dr. X Y
"""
        ner = NERExtractor(repo_id=repo, hf_token=token)
        res = ner.predict(SAMPLE)
        print("Chosen chunks:", res.chosen_chunks)
        print("Raw candidates:", res.raw_candidates)
        print("Normalized:", res.normalized)
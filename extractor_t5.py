# extractor_t5.py
"""
Single-model mode: T5 (seq2seq) producing STRICT JSON.

What it does
  - Chunk & rank text (same scorer as QA).
  - Build a concise, schema-locked prompt with a strict JSON one-shot example.
  - Generate deterministically (beam search, no sampling).
  - Parse JSON first; if absent, accept "key: value" lines as fallback.
  - Canonicalize keys → normalize → apply acceptance gate (module_name + credit_points).
  - Try next-ranked chunk if the gate fails (up to top_k_try).

Refs
  - Transformers text2text-generation (T5):
    https://huggingface.co/docs/transformers/en/main_classes/pipelines#text2text-generation
  - AutoModelForSeq2SeqLM / AutoTokenizer:
    https://huggingface.co/docs/transformers/en/model_doc/auto
"""

from __future__ import annotations
import os
import json
import re
from dataclasses import dataclass
from typing import Dict, List, Any, Optional, Tuple

from dotenv import load_dotenv; load_dotenv()
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

from chunker import Chunker, Chunk
from hints import extract_hints, render_hints_footer
from synonyms import LABEL_TO_FIELD, CANON_FIELDS, canonicalize_predicted_kv
from normalizer import normalize_single_prediction, accept_record

# match the first balanced-ish {...} quickly (best-effort)
JSON_PATTERN = re.compile(r"\{.*?\}", flags=re.S)


@dataclass
class T5Result:
    raw_json: Dict[str, str]              # canonicalized key→raw string (pre-normalization)
    normalized: Dict[str, Dict[str, Any]] # normalized schema
    used_chunk: int                       # which chunk id was accepted (-1 if none)
    prompt_len: int                       # prompt length (chars)
    gen_text: str                         # raw generated text
    chunks_meta: List[Dict[str, Any]]     # info for debugging (score, len, reason per chunk)


# ---------- helper: robust fallback for one-line "key: value" generations ----------
def _parse_known_fields_pairs(text: str) -> Dict[str, str]:
    """
    Robustly parse generations like:
      module_name: Data Integration duration: 1 semester language_of_instruction: English ...
    Greedily capture the value up to the next known key or end-of-string.
    """
    if not text:
        return {}

    keys = [
        "module_name",
        "duration",
        "language_of_instruction",
        "semester",
        "responsible_lecturer",
        "credit_points",
    ]
    # Lookahead for " next-key : " or end
    keys_alt = "(?:" + "|".join(keys) + ")"
    out: Dict[str, str] = {}

    for k in keys:
        pat = rf"(?:^|\s){k}\s*:\s*(.*?)(?=\s{keys_alt}\s*:|$)"
        m = re.search(pat, text, flags=re.I | re.S)
        if m:
            val = m.group(1).strip()
            if val:
                out[k] = val

    return out


class T5Extractor:
    def __init__(self, repo_id: str, hf_token: Optional[str] = None):
        self.repo_id = repo_id
        self.hf_token = hf_token
        self._chunker = Chunker()

        # Repo may store checkpoint files in a subfolder
        subfolder = os.getenv("T5_SUBFOLDER", "checkpoint-336")

        # Optional task prefix (leave empty if not used during finetune)
        self.task_prefix = os.getenv("T5_TASK_PREFIX", "").strip()

        # Tokenizer: use SentencePiece (slow) because many T5 checkpoints ship only spiece.model
        self._tok = AutoTokenizer.from_pretrained(
            repo_id, token=hf_token, use_fast=False, subfolder=subfolder
        )
        if self._tok.pad_token_id is None and self._tok.eos_token_id is not None:
            # Define a pad token (T5 usually pads with <eos>)
            self._tok.pad_token = self._tok.eos_token

        # Model
        self._mdl = AutoModelForSeq2SeqLM.from_pretrained(
            repo_id, token=hf_token, subfolder=subfolder
        )

        # Force CPU for consistency across runs/OS
        self.device = torch.device("cpu")
        self._mdl.to(self.device)
        print("Device set to use cpu")

        # Primary pipeline (we also keep a manual-generate fallback)
        self._pipe = pipeline(
            "text2text-generation",
            model=self._mdl,
            tokenizer=self._tok,
            device=-1,   # <- force CPU
        )

        self._label_vocab = set(LABEL_TO_FIELD.keys())
        self._value_tokens = {"ects", "cp", "lp", "lang.", "language"}

    # ---------- helpers ----------
    def _safe_canonicalize(self, d: Dict[str, str]) -> Dict[str, str]:
        """
        Keep values for keys that are ALREADY canonical (in CANON_FIELDS),
        and only run synonyms mapping on the remaining keys.
        Ensures we never discard good 'module_name', 'credit_points', etc.
        """
        out: Dict[str, str] = {}
        # 1) Keep already-canonical keys as-is
        for k, v in d.items():
            lk = k.strip().lower()
            if lk in CANON_FIELDS:
                out[lk] = v

        # 2) Canonicalize the non-canonical keys
        rest = {k: v for k, v in d.items() if k.strip().lower() not in CANON_FIELDS}
        if rest:
            mapped = canonicalize_predicted_kv(rest, use_fuzzy=True)  # be generous
            for k, v in mapped.items():
                if k in CANON_FIELDS and k not in out and v:
                    out[k] = v

        # 3) Ensure all fields exist
        for f in CANON_FIELDS:
            out.setdefault(f, "")
        return out

    # ---------- public ----------
    def predict(
        self,
        full_text: str,
        *,
        use_hints_footer: bool = True,
        top_k_try: int = 3,
        max_new_tokens: int = 256,
        require_accept: bool = False,   # kept False for evaluation so that non-empty outputs aren't dropped
        debug: bool = False,
    ) -> T5Result:

        # 1) Chunk & rank
        chunks = self._chunker.chunk(full_text)
        scored = [(i, self._score_chunk(ch)) for i, ch in enumerate(chunks)]
        ranked = sorted(scored, key=lambda x: x[1], reverse=True)

        used_chunk = -1
        accepted_raw: Dict[str, str] = {}
        accepted_norm: Dict[str, Dict[str, Any]] = {}
        accepted_gen_text = ""
        accepted_prompt_len = 0

        best_fallback: Optional[Tuple[float,int,Dict[str,str],Dict[str,Dict[str,Any]],str,int]] = None

        # 2) Try top-K chunks
        for idx, _ in ranked[:max(1, top_k_try)]:
            ch_text = chunks[idx].text
            footer = ""
            if use_hints_footer:
                try:
                    hints = extract_hints(ch_text, use_fuzzy=False)
                    footer = render_hints_footer(hints)
                except Exception:
                    footer = ""

            # ---- Build prompt (with optional task prefix) ----
            prompt = self._build_prompt(ch_text, footer)
            if self.task_prefix:
                prompt = f"{self.task_prefix} {prompt}"
            prompt_len = len(prompt)

            if debug:
                print("\n[T5 DEBUG] Prompt (first 600 chars):")
                print(prompt[:600] + ("..." if len(prompt) > 600 else ""))

            # Try pipeline first
            gen_text = ""
            try:
                out = self._pipe(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=4,
                )
                gen_text = out[0]["generated_text"] if out else ""
            except Exception as e:
                if debug:
                    print(f"[T5 DEBUG] pipeline() failed: {e}")
                gen_text = ""

            # Manual generate() fallback (more control)
            if not gen_text.strip():
                try:
                    inputs = self._tok(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=1024,
                        padding=True,
                    )
                    if debug:
                        print(f"[T5 DEBUG] tokenized input length: {int(inputs['input_ids'].shape[1])} tokens")
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    with torch.no_grad():
                        output_ids = self._mdl.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            num_beams=4,
                            do_sample=False,
                            early_stopping=True,
                            min_new_tokens=8,
                        )
                    gen_text = self._tok.decode(output_ids[0], skip_special_tokens=True)
                except Exception as e:
                    if debug:
                        print(f"[T5 DEBUG] manual generate() failed: {e}")
                    gen_text = ""

            if debug:
                print("[T5 DEBUG] gen_text (first 200):", gen_text[:200].replace("\n", " ") + ("..." if len(gen_text) > 200 else ""))

            # --- parse & normalize ---
            cand = self._parse_output(gen_text)
            if debug:
                print("[T5 DEBUG] parsed cand:", cand)
            cand = self._safe_canonicalize(cand)
            norm = normalize_single_prediction(cand, use_fuzzy_keys=True)

            # debug: show filled fields safely (handles ints)
            def _nonempty_value(x):
                if x is None:
                    return False
                if isinstance(x, (int, float)):
                    return True
                return bool(str(x).strip())
            if debug:
                filled = {k: v.get('value') for k, v in norm.items() if _nonempty_value(v.get('value'))}
                print(f"[T5 idx={idx}] filled={list(filled.keys())}")

            # fallback score = (# non-empty) + bonus for title/CP
            nonempty = sum(1 for v in norm.values() if _nonempty_value(v.get("value")))
            has_title = bool((norm.get("module_name", {}) or {}).get("value"))
            has_cp = bool((norm.get("credit_points", {}) or {}).get("value"))
            fb_score = float(nonempty) + (1.0 if has_title else 0.0) + (1.0 if has_cp else 0.0)
            if nonempty > 0:
                if (best_fallback is None) or (fb_score > best_fallback[0]):
                    best_fallback = (fb_score, idx, cand, norm, gen_text, prompt_len)

            # Gate: require plausible title + CP
            if accept_record(norm):
                used_chunk = idx
                accepted_raw = cand
                accepted_norm = norm
                accepted_gen_text = gen_text
                accepted_prompt_len = prompt_len
                break

        # 3) If nothing accepted and we’re allowed to use a fallback, try the best non-empty
        if used_chunk == -1 and not require_accept:
            if best_fallback is not None:
                _, idx, cand, norm, gen_text, prompt_len = best_fallback
                used_chunk = idx
                accepted_raw = cand
                accepted_norm = norm
                accepted_gen_text = gen_text
                accepted_prompt_len = prompt_len
            else:
                # last-resort retry with a minimal prompt on the top ranked chunk
                if ranked:
                    top_idx = ranked[0][0]
                    minimal_prompt = self._build_minimal_prompt(chunks[top_idx].text)
                    if self.task_prefix:
                        minimal_prompt = f"{self.task_prefix} {minimal_prompt}"
                    try:
                        out = self._pipe(
                            minimal_prompt,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            num_beams=4,
                        )
                        gen_text = out[0]["generated_text"] if out else ""
                    except Exception:
                        gen_text = ""
                    if not gen_text.strip():
                        try:
                            inputs = self._tok(
                                minimal_prompt,
                                return_tensors="pt",
                                truncation=True,
                                max_length=1024,
                                padding=True,
                            )
                            device = self._mdl.device
                            inputs = {k: v.to(device) for k, v in inputs.items()}
                            with torch.no_grad():
                                output_ids = self._mdl.generate(
                                    **inputs,
                                    max_new_tokens=max_new_tokens,
                                    num_beams=4,
                                    do_sample=False,
                                    early_stopping=True,
                                    min_new_tokens=8,
                                )
                            gen_text = self._tok.decode(output_ids[0], skip_special_tokens=True)
                        except Exception:
                            gen_text = ""
                    cand = self._safe_canonicalize(self._parse_output(gen_text))
                    norm = normalize_single_prediction(cand, use_fuzzy_keys=True)
                    nonempty = any((v.get("value") is not None and str(v.get("value")).strip() != "") for v in norm.values())
                    if nonempty:
                        used_chunk = top_idx
                        accepted_raw = cand
                        accepted_norm = norm
                        accepted_gen_text = gen_text
                        accepted_prompt_len = len(minimal_prompt)

        # 4) Wrap up
        chunks_meta = [
            {"id": i, "score": s, "chars": len(chunks[i].text), "pages": chunks[i].page_ids, "reason": chunks[i].reason}
            for i, s in scored
        ]
        return T5Result(
            raw_json=accepted_raw,
            normalized=accepted_norm,
            used_chunk=used_chunk,
            prompt_len=accepted_prompt_len,
            gen_text=accepted_gen_text,
            chunks_meta=chunks_meta,
        )

    # ---------- internals ----------
    def _score_chunk(self, chunk: Chunk) -> float:
        txt = chunk.text
        low = txt.lower()
        score = 0.0
        if any(lab in low for lab in self._label_vocab):
            score += 1.0
        if "module" in low and any(ch.isdigit() for ch in low):
            score += 1.0
        if any(tok in low for tok in self._value_tokens):
            if any(ch.isdigit() for ch in low) or any(lang in low for lang in ("english","german","deutsch")):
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

    def _build_prompt(self, chunk_text: str, footer: str) -> str:
        instr = (
            "Extract the following fields and return ONLY a valid JSON object with exactly these keys:\n"
            "module_name, duration, language_of_instruction, semester, responsible_lecturer, credit_points.\n"
            "- Use exact substrings from the text when possible.\n"
            "- credit_points should include the number and unit if present (e.g., \"6 CP\" or \"6 ECTS\").\n"
            "- Output MUST be a single JSON object and NOTHING else. No explanations, no extra keys, no trailing text.\n\n"
            "Example:\n"
            "TEXT:\n"
            "Lang.: engl.\nECTS: 6\nResponsible Lecturer: Prof. Dr. A B\nTitle: Data Integration\n\n"
            "JSON:\n"
            "{\"module_name\": \"Data Integration\", \"duration\": \"1 semester\", "
            "\"language_of_instruction\": \"English\", \"semester\": \"1\", "
            "\"responsible_lecturer\": \"Prof. Dr. A B\", \"credit_points\": \"6 CP\"}\n\n"
            "Now extract from the following TEXT and return ONLY JSON:\n"
            "TEXT:\n"
        )
        if footer:
            return f"{instr}{chunk_text}\n\n{footer}\nJSON:"
        else:
            return f"{instr}{chunk_text}\n\nJSON:"

    def _build_minimal_prompt(self, chunk_text: str) -> str:
        """A last-resort, very short instruction that some finetunes prefer."""
        return (
            "Return a JSON object with keys: module_name, duration, language_of_instruction, semester, responsible_lecturer, credit_points.\n"
            "Use exact spans from TEXT when possible.\n\nTEXT:\n"
            f"{chunk_text}\n\nJSON:"
        )

    def _parse_output(self, s: str) -> Dict[str, str]:
        """
        Parse strict JSON first; if absent, parse schema-aware 'key: value' pairs.
        Falls back to a generic colon-pair parser, and finally tries the known-keys
        greedy parser again.
        """
        text = (s or "").strip()
        if not text:
            return {}

        # 1) strict JSON
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return {str(k): "" if v is None else str(v) for k, v in obj.items()}
        except Exception:
            pass

        # 2) first {...} block
        m = JSON_PATTERN.search(text)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return {str(k): "" if v is None else str(v) for k, v in obj.items()}
            except Exception:
                pass

        # 3) schema-aware greedy parser FIRST (fits your current generations)
        kv = _parse_known_fields_pairs(text)
        if kv:
            return kv

        # 4) generic 'key: value' extraction (handles many pairs on one line)
        key_anchors = list(re.finditer(r'([A-Za-z][A-Za-z0-9_.\/\-\s]{0,50}):', text))
        for i, m in enumerate(key_anchors):
            k = m.group(1).strip()
            v_start = m.end()
            v_end = key_anchors[i + 1].start() if i + 1 < len(key_anchors) else len(text)
            v = text[v_start:v_end].strip()
            if k and v:
                kv[k] = v

        # 5) last attempt: known-keys greedy again (covers odd whitespace)
        if not kv:
            kv = _parse_known_fields_pairs(text)

        return kv


if __name__ == "__main__":
    # Tiny smoke test
    token = os.getenv("HF_TOKEN")
    repo = os.getenv("T5_REPO", "apurva-vasaikar/t5-base-ie")
    if not token:
        print("HF_TOKEN not set; create a .env with HF_TOKEN=... or export it.")
    else:
        SAMPLE = '''
=== Page 2 ===
[TABLE START]
| Module | 2.1 | Title | Data Integration |
| Lang. | engl. | ECTS | 6 |
[TABLE END]

Module Profile:
Some prose about objectives.

Responsible Lecturer: Prof. Dr. X Y
'''
        ex = T5Extractor(repo_id=repo, hf_token=token)
        # First try without footer (some finetunes prefer a shorter prompt)
        res = ex.predict(
            SAMPLE,
            use_hints_footer=False,
            top_k_try=3,
            max_new_tokens=192,
            require_accept=False,
            debug=True,
        )
        print("used_chunk:", res.used_chunk)
        print("prompt_len:", res.prompt_len)
        print("raw_json:", res.raw_json)
        print("normalized:", res.normalized)
        print("gen_text (trunc):", (res.gen_text[:200] + "...") if res.gen_text else "")
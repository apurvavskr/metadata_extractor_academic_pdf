# extractor_gemma.py
# Minimal Gemma text-generation IE with tolerant parsing (CPU-only).
# - Forces CPU (no MPS/CUDA; no device_map="auto").
# - Robust parser for "JSON-ish" outputs -> valid key/value dict.
# - Supports strict JSON, pipe-tables, and colon pairs.
# - Manual generate() fallback if pipeline returns empty.

from __future__ import annotations
import os, json, re
from dataclasses import dataclass
from typing import Dict, List, Any, Optional

# Quiet transformers logging
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
except Exception:
    pass

from dotenv import load_dotenv; load_dotenv()
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from chunker import Chunker, Chunk
from synonyms import canonicalize_predicted_kv, CANON_FIELDS
from normalizer import normalize_single_prediction

JSON_PATTERN = re.compile(r"\{.*?\}", flags=re.S)


@dataclass
class GemmaResult:
    raw_json: Dict[str, str]
    normalized: Dict[str, Dict[str, Any]]
    used_chunk: int
    gen_text: str
    chunks_meta: List[Dict[str, Any]]


class GemmaExtractor:
    """
    Single-model mode: Gemma (decoder-only) producing STRICT JSON (best-effort).

    What it does
      - Chunk & rank text (length-descending heuristic).
      - Build a concise, schema-locked prompt requesting ONLY JSON.
      - Generate deterministically (beam search, no sampling).
      - Parse strict JSON first; then JSON-ish; then pipe-table / colon pairs.
      - Canonicalize keys → normalize → return partial or full schema.

    CPU-only enforcement:
      - Model moved to CPU and HF pipeline uses device=-1 (CPU).
      - No device_map="auto" so it won’t pick MPS/CUDA even if available.
    """

    def __init__(self, repo_id: str, hf_token: Optional[str] = None):
        self.repo_id = repo_id
        self.hf_token = hf_token
        self._chunker = Chunker()

        # Load tokenizer + model
        self.tok = AutoTokenizer.from_pretrained(repo_id, token=hf_token)
        self.mdl = AutoModelForCausalLM.from_pretrained(repo_id, token=hf_token)

        # ---- Force CPU for consistency across runs/OS ----
        self.mdl = self.mdl.cpu()  # <- avoids pyright/PyTorch overload confusion
        print("Device set to use cpu")

        # CPU-only pipeline (do NOT pass device_map="auto")
        self._gen = pipeline(
            "text-generation",
            model=self.mdl,
            tokenizer=self.tok,
            device=-1,  # CPU
        )

    def predict(
        self,
        full_text: str,
        *,
        top_k_try: int = 2,
        max_new_tokens: int = 256,
        debug: bool = False
    ) -> GemmaResult:
        # 1) chunk & rank (length-descending heuristic)
        chunks = self._chunker.chunk(full_text)
        ranked_ids = sorted(range(len(chunks)), key=lambda i: -len(chunks[i].text))
        ranked_ids = ranked_ids[:max(1, top_k_try)]

        used_chunk = -1
        gen_text = ""
        accepted_raw: Dict[str, str] = {}
        accepted_norm: Dict[str, Dict[str, Any]] = {}

        # 2) try top chunks; parse something, normalize, return
        for cid in ranked_ids:
            prompt = self._build_prompt(chunks[cid].text)

            if debug:
                print("\n[Gemma DEBUG] Prompt (first 600 chars):")
                print(prompt[:600] + ("..." if len(prompt) > 600 else ""))

            # Pipeline first (CPU)
            try:
                out = self._gen(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,   # deterministic
                    num_beams=4,
                    return_full_text=False
                )
                gen_text = out[0]["generated_text"] if out else ""
            except Exception as e:
                if debug:
                    print(f"[Gemma DEBUG] pipeline() failed: {e}")
                gen_text = ""

            # Manual generate() fallback (also CPU)
            if not gen_text.strip():
                try:
                    inputs = self.tok(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=1024,
                        padding=True,
                    )
                    # Ensure tensors on same device as model (CPU)
                    inputs = {k: v.to(self.mdl.device) for k, v in inputs.items()}
                    with torch.no_grad():
                        output_ids = self.mdl.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            num_beams=4,
                            do_sample=False,
                            early_stopping=True,
                            min_new_tokens=8,
                        )
                    gen_text = self.tok.decode(output_ids[0], skip_special_tokens=True)
                except Exception as e:
                    if debug:
                        print(f"[Gemma DEBUG] manual generate() failed: {e}")
                    gen_text = ""

            if debug:
                print("[Gemma DEBUG] gen_text (first 200):", gen_text[:200].replace("\n", " ") + ("..." if len(gen_text) > 200 else ""))

            raw = self._parse_output(gen_text)
            raw = _safe_canonicalize_keep_known(raw)  # keep already-canonical keys, map the rest
            norm = normalize_single_prediction(raw, use_fuzzy_keys=True)

            used_chunk = cid
            accepted_raw = raw
            accepted_norm = norm
            break  # return first viable attempt (consistent with earlier behavior)

        chunks_meta = [
            {"id": i, "chars": len(chunks[i].text), "pages": chunks[i].page_ids, "reason": chunks[i].reason}
            for i in range(len(chunks))
        ]
        return GemmaResult(accepted_raw, accepted_norm, used_chunk, gen_text, chunks_meta)

    # ---------------------------
    # Prompt & parsing
    # ---------------------------
    def _build_prompt(self, chunk_text: str) -> str:
        # Keep it short and consistent. Model may still output a table; parser handles it.
        return (
            "Return ONLY a JSON object with keys: "
            "module_name, duration, language_of_instruction, semester, responsible_lecturer, credit_points.\n"
            "Use exact substrings from TEXT when possible.\n\n"
            "TEXT:\n"
            f"{chunk_text}\n\nJSON:"
        )

    def _parse_output(self, s: str) -> Dict[str, str]:
        """
        Ultra-tolerant (applies in this order):
          1) Strict JSON
          2) First {...} JSON inside
          3) JSON-ish list/dict without quotes (e.g., `[{k: v; ...}]` or `{k: v, ...}`) → coerce → JSON
          4) Pipe-table lines: | key | value |
          5) Colon pairs: key: value
        Returns flat {key: value} (strings).
        """
        text = (s or "").strip()
        if not text:
            return {}

        # 1) strict JSON
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return _dict_str_str(obj)
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                return _dict_str_str(obj[0])
        except Exception:
            pass

        # 2) first {...}
        m = JSON_PATTERN.search(text)
        if m:
            blob = m.group(0)
            try:
                obj = json.loads(blob)
                if isinstance(obj, dict):
                    return _dict_str_str(obj)
            except Exception:
                # 3) coerce JSON-ish single { ... } without quotes
                coerced = _coerce_jsonish_object(blob)
                if coerced:
                    return coerced

        # 3b) coerce JSON-ish list form like "[{...}]" anywhere
        mlist = re.search(r"\[\s*\{.*?\}\s*\]", text, flags=re.S)
        if mlist:
            coerced = _coerce_jsonish_object(mlist.group(0))
            if coerced:
                return coerced

        # 4) pipe-table tolerant
        kv_from_pipes: Dict[str, str] = {}
        for ln in text.splitlines():
            ln = ln.strip()
            if ln.count("|") >= 2:
                cells = [c.strip() for c in ln.split("|") if c.strip() != ""]
                if len(cells) >= 2:
                    k, v = cells[0], cells[1]
                    if k and v:
                        kv_from_pipes[k] = v
        if kv_from_pipes:
            return kv_from_pipes

        # 5) colon pairs (multiple)
        key_anchors = list(re.finditer(r'([A-Za-z][A-Za-z0-9_.\/\-\s]{0,50}):', text))
        kv2: Dict[str, str] = {}
        for i, mm in enumerate(key_anchors):
            k = mm.group(1).strip()
            v_start = mm.end()
            v_end = key_anchors[i + 1].start() if i + 1 < len(key_anchors) else len(text)
            v = text[v_start:v_end].strip()
            if k and v:
                kv2[k] = v
        if kv2:
            return kv2

        return {}


# ---------------------------
# Helpers
# ---------------------------
def _dict_str_str(d: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in d.items():
        ks = "" if k is None else str(k)
        vs = "" if v is None else str(v)
        out[ks] = vs
    return out

def _normalize_whitespace(s: str) -> str:
    s = s.replace("\u00A0", " ").replace("\u202F", " ").replace("\u2009", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _coerce_jsonish_object(blob: str) -> Dict[str, str]:
    """
    Convert JSON-ish text like:
      {module_title: Data Integration; duration: 1 semester; credit_point_value: 6 ЕCTS}
      [{module_title: Data Integration; ...}]
    into a dict of strings.
    """
    if not blob:
        return {}
    txt = blob.strip()
    # Trim outer brackets if it's a list of one object
    if txt.startswith("[") and txt.endswith("]"):
        txt = txt[1:-1].strip()

    # Expect something like { ... }
    if txt.startswith("{") and txt.endswith("}"):
        txt = txt[1:-1]

    # Replace common Unicode confusions (Cyrillic E in ECTS, etc.)
    txt = txt.replace("ЕCTS", "ECTS")  # Cyrillic E -> Latin
    txt = _normalize_whitespace(txt)

    # Split pairs by ';' OR by ',' only when it looks like a pair boundary.
    if ";" in txt:
        parts = [p.strip() for p in txt.split(";") if p.strip()]
    else:
        parts = re.split(r",(?![^{}]*\})", txt)
        parts = [p.strip() for p in parts if p.strip()]

    out: Dict[str, str] = {}
    for part in parts:
        m = re.match(r"([A-Za-z][A-Za-z0-9_ .\-/?]+?)\s*:\s*(.*)$", part)
        if not m:
            continue
        k = _normalize_whitespace(m.group(1))
        v = _normalize_whitespace(m.group(2))
        v = v.strip(", ").strip("[]").rstrip("}]")
        if k and v:
            out[k] = v
    return out

def _safe_canonicalize_keep_known(d: Dict[str, str]) -> Dict[str, str]:
    """
    Keep values for keys that are ALREADY canonical (in CANON_FIELDS),
    and only run synonyms mapping on the remaining keys (fuzzy).
    """
    out: Dict[str, str] = {}
    for k, v in d.items():
        lk = k.strip().lower()
        if lk in CANON_FIELDS:
            out[lk] = v
    rest = {k: v for k, v in d.items() if k.strip().lower() not in CANON_FIELDS}
    if rest:
        mapped = canonicalize_predicted_kv(rest, use_fuzzy=True)
        for k, v in mapped.items():
            if k in CANON_FIELDS and k not in out and v:
                out[k] = v
    for f in CANON_FIELDS:
        out.setdefault(f, "")
    return out


# ---------------------------
# Tiny smoke test
# ---------------------------
if __name__ == "__main__":
    token = os.getenv("HF_TOKEN")
    repo = os.getenv("GEMMA_REPO", "apurva-vasaikar/gemma3-1b-ie-merged")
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
        ex = GemmaExtractor(repo_id=repo, hf_token=token)
        res = ex.predict(SAMPLE, top_k_try=2, max_new_tokens=200, debug=True)
        print("Used chunk:", res.used_chunk)
        print("Raw JSON:", res.raw_json)
        print("Normalized:", res.normalized)
        print("Gen (truncated):", (res.gen_text[:200] + "...") if res.gen_text else "")
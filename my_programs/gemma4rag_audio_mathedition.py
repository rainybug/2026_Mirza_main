#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gemini_audiorag_main.py

Batch hybrid (H_phase + H_lecture) OCR post-correction using Gemini.

- Read all OCR result files under --ocr-dir (default: ../pad_js_audio)
  * files matching pattern "*_res.json" or "*_res.jsonl"
- For each input file: write output to --out-dir (default: ../gemini_audiorag)
  * filename: replace "_res" with "_gemini_audiorag" (same extension as input)
    e.g., 3_785_res.json -> ../gemini_audiorag/3_785_gemini_audiorag.json
- Transcript is shared: --transcript (required), final segments jsonl
- Image path for low-conf: --images-dir / "{video_id}_{t}_img.(jpg|png|...)" (t rounded to int)
"""

from __future__ import annotations

import os
import re
import json
import math
import argparse
import difflib
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import google.generativeai as genai
from PIL import Image


# -----------------------------
# Phase boundaries (video3)
# -----------------------------
_PHASES = [
    ("phase1",   0.0,            17 * 60 + 23),
    ("phase2",   17 * 60 + 23,   34 * 60 + 28),
    ("phase3",   34 * 60 + 28,   54 * 60 + 17),
    ("break",    54 * 60 + 17,   65 * 60 + 47),
    ("phase4",   65 * 60 + 47,   80 * 60 + 35),
    ("phase5",   80 * 60 + 35,   83 * 60 + 50),
]

CONF_HIGH = 0.87 #past : 0.90
CONF_MID = 0.71

W = 20.0
W_FWD = W / 2.0


# -----------------------------
# Utils: JSON/JSONL I/O
# -----------------------------
def load_json_or_jsonl_any(path: Path) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    txt = path.read_text(encoding="utf-8")
    s = txt.lstrip()

    if s.startswith("{") or s.startswith("["):
        try:
            return json.loads(txt)
        except json.JSONDecodeError:
            pass

    objs: List[Dict[str, Any]] = []
    buf: List[str] = []
    depth = 0

    for raw_line in txt.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        buf.append(raw_line)
        depth += raw_line.count("{") - raw_line.count("}")

        if depth == 0 and buf:
            chunk = "\n".join(buf).strip()
            buf = []
            if chunk:
                objs.append(json.loads(chunk))

    if buf:
        chunk = "\n".join(buf).strip()
        raise ValueError(f"Incomplete JSON object at EOF: {chunk[:120]!r}")

    return objs


def write_json_or_jsonl_any(obj: Union[Dict[str, Any], List[Dict[str, Any]]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".jsonl":
        if isinstance(obj, dict):
            with out_path.open("w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        else:
            with out_path.open("w", encoding="utf-8", newline="\n") as f:
                for r in obj:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        out_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def as_records(obj: Union[Dict[str, Any], List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], bool]:
    """Return (records, was_list)."""
    if isinstance(obj, dict):
        return [obj], False
    if isinstance(obj, list):
        return obj, True
    raise ValueError("Unsupported JSON root type.")


# -----------------------------
# Time / phase helpers
# -----------------------------
def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


_T_FROM_STR_RE = re.compile(r"(?<!\d)(\d{1,6})(?!\d)")
_IMG_PATH_RE = re.compile(r"(?P<vid>\d+)[_-](?P<t>\d+)_img", re.IGNORECASE)

def extract_t_seconds(rec: Dict[str, Any]) -> Optional[float]:
    for k in ("t", "sec", "seconds", "time", "timestamp", "t_sec"):
        if k in rec:
            v = _safe_float(rec.get(k))
            if v is not None and v >= 0:
                return v

    # file-like keys only (avoid uuid-like id)
    for k in ("input_path", "image_path", "path", "file", "filename", "image", "img"):
        v = rec.get(k)
        if isinstance(v, str) and v:
            m = _IMG_PATH_RE.search(v)
            if m:
                return float(m.group("t"))
            # fallback: if you still want, use the last number when "_img" is present
            if "_img" in v.lower():
                nums = re.findall(r"(?<!\d)(\d{1,6})(?!\d)", v)
                if nums:
                    return float(nums[-1])

    # last resort: keep old behavior for numeric keys only (but avoid id)
    for k in ("key", "name"):
        v = rec.get(k)
        if isinstance(v, (int, float)) and float(v) >= 0:
            return float(v)

    return None


def sec_to_phase_id(t: float) -> str:
    for name, a, b in _PHASES:
        if a <= t < b:
            return name
    if t >= _PHASES[-1][2]:
        return _PHASES[-1][0]
    return "unknown"


def phase_bounds(phase_id: str) -> Tuple[float, float]:
    for name, a, b in _PHASES:
        if name == phase_id:
            return a, b
    return (0.0, float("inf"))


# -----------------------------
# Transcript indexing + hints
# -----------------------------
def load_transcript_segments(path: Path) -> List[Dict[str, Any]]:
    obj = load_json_or_jsonl_any(path)
    segs, _ = as_records(obj)

    out = []
    for s in segs:
        st = _safe_float(s.get("start"))
        en = _safe_float(s.get("end"))
        tx = s.get("text", "")
        if st is None or en is None:
            continue
        if not isinstance(tx, str):
            tx = str(tx)
        tx = tx.strip()
        if not tx:
            continue
        out.append({"id": s.get("id", ""), "start": st, "end": en, "text": tx})
    out.sort(key=lambda d: d["start"])
    return out


def collect_segments_in_window(segs: List[Dict[str, Any]], t0: float, t1: float) -> List[str]:
    texts: List[str] = []
    for s in segs:
        if s["end"] < t0:
            continue
        if s["start"] > t1:
            break
        texts.append(s["text"])
    return texts


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[一-龥々〆ヵヶぁ-んァ-ンー]+")


def build_lecture_hint(segs: List[Dict[str, Any]], top_k: int = 40) -> str:
    freq: Dict[str, int] = {}
    for s in segs:
        for tok in _TOKEN_RE.findall(s["text"]):
            tok = tok.strip()
            if len(tok) < 2:
                continue
            freq[tok] = freq.get(tok, 0) + 1
    items = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    vocab = ", ".join([w for w, _ in items])
    return f"[LECTURE_VOCAB_TOP{top_k}]\n{vocab}".strip()


def build_phase_hint(segs: List[Dict[str, Any]], t: float, phase_id: str) -> str:
    a, b = phase_bounds(phase_id)
    t0 = max(a, t - W)
    t1 = min(b, t + W_FWD)
    if not math.isfinite(t0) or not math.isfinite(t1) or t1 <= t0:
        return "[PHASE_HINT]\n"
    texts = collect_segments_in_window(segs, t0, t1)
    if not texts:
        return "[PHASE_HINT]\n"
    joined = "\n".join(texts).strip()
    if len(joined) > 2000:
        joined = joined[-2000:]
    return f"[PHASE_HINT] ({t0:.3f}-{t1:.3f}s)\n{joined}".strip()


# -----------------------------
# OCR text/conf extraction
# -----------------------------
def extract_ocr_text(rec: Dict[str, Any]) -> str:
    # your OCR schema (rec_texts: list[str])
    v = rec.get("rec_texts")
    if isinstance(v, list) and v:
        parts = [str(x).strip() for x in v if str(x).strip()]
        if parts:
            return "\n".join(parts)

    for k in ("ocr_text", "text", "raw_text", "pred_text", "rec_text", "recognized_text"):
        vv = rec.get(k)
        if isinstance(vv, str) and vv.strip():
            return vv.strip()

    for k in ("lines", "items", "tokens", "results"):
        vv = rec.get(k)
        if isinstance(vv, list) and vv:
            parts: List[str] = []
            for it in vv:
                if isinstance(it, dict) and isinstance(it.get("text"), str):
                    parts.append(it["text"])
                elif isinstance(it, str):
                    parts.append(it)
            if parts:
                return "\n".join([p.strip() for p in parts if p.strip()])

    return ""


def extract_confidence(rec: Dict[str, Any]) -> Optional[float]:
    # your OCR schema (rec_scores: list[float])
    v = rec.get("rec_scores")
    if isinstance(v, list) and v:
        vals: List[float] = []
        for x in v:
            fx = _safe_float(x)
            if fx is not None and 0.0 <= fx <= 1.0:
                vals.append(fx)
        if vals:
            return min(vals)  # <-- 평균 대신 최솟값

    for k in ("conf", "confidence", "score"):
        vv = _safe_float(rec.get(k))
        if vv is not None and 0.0 <= vv <= 1.0:
            return vv

    for k in ("lines", "items", "tokens", "results"):
        vv = rec.get(k)
        if isinstance(vv, list) and vv:
            vals2: List[float] = []
            for it in vv:
                if isinstance(it, dict):
                    for ck in ("conf", "confidence", "score"):
                        cv = _safe_float(it.get(ck))
                        if cv is not None and 0.0 <= cv <= 1.0:
                            vals2.append(cv)
                            break
            if vals2:
                return min(vals2)  # <-- 여기서도 최솟값
    return None

def count_low_lines(rec: Dict[str, Any], thr: float = CONF_MID) -> Optional[int]:
    v = rec.get("rec_scores")
    if not (isinstance(v, list) and v):
        return None
    vals: List[float] = []
    for x in v:
        fx = _safe_float(x)
        if fx is not None and 0.0 <= fx <= 1.0:
            vals.append(fx)
    if not vals:
        return None
    return sum(1 for s in vals if s < thr)

def route_by_conf(conf: Optional[float]) -> str:
    if conf is None:
        return "text"
    if conf >= CONF_HIGH:
        return "pass"
    if conf >= CONF_MID:
        return "text"
    return "image"


# -----------------------------
# Output control policies
# -----------------------------
def should_skip_ocr(ocr_text: str) -> bool:
    return (ocr_text is None) or (ocr_text.strip() == "")


_BAD_PATTERNS = [
    r"no ocr text", r"please provide", r"provide the text", r"post-correction",
    r"i can't", r"i cannot", r"cannot.*correct",
]
_BAD_RE = re.compile("|".join(_BAD_PATTERNS), re.IGNORECASE)


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _similarity(a: str, b: str) -> float:
    a2, b2 = _normalize(a), _normalize(b)
    if not a2 or not b2:
        return 0.0
    return difflib.SequenceMatcher(None, a2, b2).ratio()


def _is_bad_output(out_text: str) -> bool:
    if out_text is None:
        return True
    t = out_text.strip()
    if not t:
        return True
    return bool(_BAD_RE.search(t))


def should_fallback(ocr_text: str, out_text: str, h_phase: str, h_lecture: str) -> bool:
    o = (ocr_text or "").strip()
    r = (out_text or "").strip()

    if _is_bad_output(r):
        return True

    if o and len(r) > max(200, int(len(o) * 2.0)):
        return True

    sim_to_ocr = _similarity(r, o) if o else 0.0
    sim_to_hint = max(_similarity(r, h_phase or ""), _similarity(r, h_lecture or ""))

    if sim_to_hint >= 0.65 and sim_to_ocr <= 0.45:
        return True

    return False


# -----------------------------
# Math gate (NEW)
# -----------------------------
_WEAK_MATH_OPS = r"[()\+\-\-−‐–—=]"
_STRONG_MATH_OPS = r"[*/×÷^＿_{}\[\]\\]|∑|Σ|∫|√|≤|≥|≠|≈|→|←|⇒|⇔"
_FUNC_CALL_PAT = re.compile(r"\b(exp|log|ln|sin|cos|tan|softmax|max|min|argmax|argmin)\s*\(", re.IGNORECASE)

_JP_RE = re.compile(r"[ぁ-んァ-ン一-龥々〆ヵヶ]")
# it is sentence

_JP_FUNC_RE = re.compile(r"(です|ます|した|して|する|なる|この|その|あの|こと|ため|ので|から|まで|より|として|つまり|そして|しかし|また|ので|が|を|に|へ|と|で|や|の)")
# it is sentence (2)

_PUNCT_RE = re.compile(r"[。、，,.!?！？：:；;「」『』（）()]")
# default OPS

_LATEX_PAT = re.compile(r"(\\(frac|sum|prod|int|sqrt|mathbf|mathrm|cdot)|\{[^}]*\})")
_SUBSCRIPT_PAT = re.compile(r"[A-Za-z]\s*_\s*\{?\s*\d+\s*\}?")   # x_5, x_{5}
_SUPERSCRIPT_PAT = re.compile(r"[A-Za-z]\s*\^\s*\{?\s*\d+\s*\}?") # x^2, x^{2}
_ASSIGN_PAT = re.compile(r"[A-Za-z0-9]\s*=\s*[A-Za-z0-9]")       # a=b, 1=0
_RATIO_PAT = re.compile(r"\d+\s*/\s*\d+")                        # 1/2
_NUMBER_MANY_PAT = re.compile(r"(?:\d+[.,]?\d*\s*){3,}")         # more than 3 numbers


def normalize_ocr(text: str) -> str:
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text))
    return t.replace("\u3000", " ").strip()

def _char_counts(t: str) -> dict:
    # simple count (except space)
    chars = [c for c in t if not c.isspace()]
    n = len(chars)
    jp = sum(1 for c in chars if _JP_RE.match(c))
    digit = sum(1 for c in chars if c.isdigit())
    latin = sum(1 for c in chars if ("A" <= c <= "Z") or ("a" <= c <= "z"))
    strong = sum(1 for c in chars if re.match(_STRONG_MATH_OPS, c))
    weak = sum(1 for c in chars if re.match(_WEAK_MATH_OPS, c))
    punct = sum(1 for c in chars if _PUNCT_RE.match(c))
    return {"n": n, "jp": jp, "digit": digit, "latin": latin, "strong": strong, "weak": weak, "punct": punct}

def looks_like_sentence(t: str) -> bool:
    c = _char_counts(t)
    n = c["n"]
    if n == 0:
        return True

    # many japanese (you can tuning the ratio)
    if c["jp"] >= 8 and c["jp"] / n >= 0.25: 
        return True

    # many sentency expression
    if _JP_FUNC_RE.search(t):
        return True

    # long and contains default OPs
    if c["punct"] >= 1 and n >= 15:
        return True

    # too long sentence must not be likely math
    if n >= 60:
        return True

    return False

def is_math_like(text: str) -> bool:
    t = normalize_ocr(text)
    if not t:
        return False
    
    if (_LATEX_PAT.search(t) or _SUBSCRIPT_PAT.search(t) or _SUPERSCRIPT_PAT.search(t) or _FUNC_CALL_PAT.search(t)):
        return True
    if _RATIO_PAT.search(t) or _ASSIGN_PAT.search(t):
        return True

    # 0) 문장처럼 보이면 수식 아님
    if looks_like_sentence(t):
        if (_LATEX_PAT.search(t)
            or _SUBSCRIPT_PAT.search(t)
            or _SUPERSCRIPT_PAT.search(t)
            or _FUNC_CALL_PAT.search(t)):   # <-- 추가
            return True
        return False

    # 1) 강한 수식 구조가 있으면 수식
    if _LATEX_PAT.search(t) or _SUBSCRIPT_PAT.search(t) or _SUPERSCRIPT_PAT.search(t):
        return True
    if _RATIO_PAT.search(t) or _ASSIGN_PAT.search(t):
        return True

    # 2) 강한 수식 기호가 포함되면 수식 쪽으로 기울임
    c = _char_counts(t)
    n = c["n"]
    if c["strong"] >= 1:
        # 숫자/라틴/수식기호 비율이 높을 때만
        mathy = c["digit"] + c["latin"] + c["strong"]
        if mathy / max(1, n) >= 0.45:
            return True

    # 3) 약한 기호(+-=() 등)만 있는 경우:
    #    숫자/라틴 비율이 높고, 텍스트가 짧을 때만 수식으로
    if re.search(_WEAK_MATH_OPS, t):
        # 숫자가 꽤 있어야(문장 속 괄호/등호 방지)
        if c["digit"] >= 2 and n <= 40:
            mathy = c["digit"] + c["latin"] + c["strong"] + c["weak"]
            if mathy / max(1, n) >= 0.55:
                return True

    # 4) 숫자가 많이 나열되면(파라미터/행렬/확률표 등) 수식/수치로 간주
    if _NUMBER_MANY_PAT.search(t) and n <= 60:
        return True

    return False


MATH_CORRECTION_SYSTEM_PROMPT = (
    "You are an OCR post-correction engine specialized for mathematical expressions.\n"
    "\n"
    "[STRICT RULES FOR MATH]\n"
    "1) If the input is a formula, output MUST be a single-line LaTeX math expression wrapped in $...$.\n"
    "2) Do NOT output any explanations, metadata, apologies, or bullet points. Output formula only.\n"
    "3) No spaces are allowed inside the math expression. (Bad: $w - 1$  Good: $w-1$)\n"
    "4) Do NOT invent new meaning or add extra terms. Only fix OCR mistakes and formatting.\n"
    "5) Multiplication may be expressed by adjacency or \\, when appropriate.\n"
    "\n"
    "[FORMATTING PREFERENCES]\n"
    "- Concatenated letter+digit (e.g., x5) should become a subscript: x_{5}.\n"
    "- If a single-letter variable is naturally a vector, you may use bold: \\mathbf{w}, \\mathbf{x}.\n"
    "- Otherwise, keep the original structure with minimal changes.\n"
)


_LATEX_MATH_RE = re.compile(r"\$(.+?)\$", re.DOTALL)


def postprocess_math_latex(ocr_text: str, out_text: str) -> str:
    r = (out_text or "").strip()
    if not r:
        return ""

    m = _LATEX_MATH_RE.search(r)
    if m:
        inner = m.group(1).strip()
    else:
        inner = r

    inner = inner.replace(" ", "").replace("\u3000", "")
    inner = inner.replace("−", "-").replace("–", "-").replace("—", "-").replace("‐", "-")

    if not inner:
        return ""
    return f"${inner}$"


def should_fallback_math(ocr_text: str, out_text: str) -> bool:
    r = (out_text or "").strip()
    if _is_bad_output(r):
        return True
    pp = postprocess_math_latex(ocr_text, r)
    if not pp:
        return True
    if not (pp.startswith("$") and pp.endswith("$")):
        return True
    # must be single line
    if "\n" in pp or "\r" in pp:
        return True
    return False


# -----------------------------
# Gemini correction
# -----------------------------
POLICY_INSTRUCTION = """You are an OCR post-correction engine.

GOAL:
- Correct ONLY the given OCR text using hints as reference.

STRICT RULES (MUST FOLLOW):
1) Output ONLY the corrected OCR text. No explanations, no metadata, no apologies, no requests.
2) Do NOT copy any full sentence from hints/transcript. Hints are for verifying words/symbols/numbers only.
3) Minimal edits: keep the OCR text as-is unless you are confident a change is needed.
4) Preserve formatting: keep the number of lines and line breaks the same as the OCR text.
5) If OCR text is empty, output an empty string.

EDIT GUIDANCE:
- Fix obvious kana/kanji confusion, small typos, symbol confusions, numbers, math signs.
- If unsure, keep the original OCR token.
"""


def make_prompt(ocr_text: str, h_phase: str, h_lecture: str) -> str:
    return (
        POLICY_INSTRUCTION
        + "\n\n[OCR_TEXT]\n" + (ocr_text or "").strip()
        + "\n\n[HINT_PHASE]\n" + (h_phase.strip() if h_phase else "")
        + "\n\n[HINT_LECTURE]\n" + (h_lecture.strip() if h_lecture else "")
        + "\n\nREMINDER: Output ONLY corrected OCR text. Keep line breaks."
    )


def make_math_prompt(ocr_text: str, h_phase: str, h_lecture: str) -> str:
    return (
        "[OCR_MATH]\n" + normalize_ocr(ocr_text).strip()
        + "\n\n[HINT_PHASE] (reference only; do NOT copy sentences)\n" + (h_phase.strip() if h_phase else "")
        + "\n\n[HINT_LECTURE] (reference only; do NOT copy sentences)\n" + (h_lecture.strip() if h_lecture else "")
        + "\n\nREMINDER: Output ONLY a single-line LaTeX formula wrapped in $...$. No spaces. No explanations."
    )


def gemini_correct_text(model: genai.GenerativeModel, ocr_text: str, h_phase: str, h_lecture: str) -> str:
    prompt = make_prompt(ocr_text, h_phase, h_lecture)
    resp = model.generate_content(prompt)
    return (resp.text or "").strip()


def gemini_correct_with_image(
    model: genai.GenerativeModel,
    ocr_text: str,
    image_path: Path,
    h_phase: str,
    h_lecture: str,
) -> str:
    prompt = make_prompt(ocr_text, h_phase, h_lecture)
    img = Image.open(image_path).convert("RGB")
    resp = model.generate_content([prompt, img])
    return (resp.text or "").strip()


def gemini_correct_math_text(math_model: genai.GenerativeModel, ocr_text: str, h_phase: str, h_lecture: str) -> str:
    prompt = make_math_prompt(ocr_text, h_phase, h_lecture)
    resp = math_model.generate_content(prompt)
    return (resp.text or "").strip()


def gemini_correct_math_with_image(
    math_model: genai.GenerativeModel,
    ocr_text: str,
    image_path: Path,
    h_phase: str,
    h_lecture: str,
) -> str:
    prompt = make_math_prompt(ocr_text, h_phase, h_lecture)
    img = Image.open(image_path).convert("RGB")
    resp = math_model.generate_content([prompt, img])
    return (resp.text or "").strip()


# -----------------------------
# Image path
# -----------------------------
def find_image(images_dir: Path, video_id: str, t: float) -> Optional[Path]:
    t_int = int(round(t))
    cand_stems = [f"{video_id}_{t_int}_img", f"{video_id}_{t}_img"]
    exts = (".jpg", ".jpeg", ".png", ".webp")
    for stem in cand_stems:
        for ext in exts:
            p = images_dir / f"{stem}{ext}"
            if p.exists():
                return p
    return None


# -----------------------------
# Batch file mapping
# -----------------------------
_OCR_NAME_RE = re.compile(r"^(?P<vid>\d+)[_-](?P<t>\d+)[_-]res$", re.IGNORECASE)


def infer_vid_t_from_filename(p: Path) -> Tuple[Optional[str], Optional[float]]:
    stem = p.stem
    m = _OCR_NAME_RE.match(stem)
    if not m:
        return None, None
    vid = m.group("vid")
    t = float(m.group("t"))
    return vid, t


def out_path_for_infile(in_path: Path, out_dir: Path) -> Path:
    stem = in_path.stem
    if stem.lower().endswith("_res"):
        new_stem = stem[:-4] + "_gemini_audiorag"
    elif stem.lower().endswith("-res"):
        new_stem = stem[:-4] + "-gemini_audiorag"
    else:
        new_stem = stem.replace("res", "gemini_audiorag")
    return out_dir / f"{new_stem}{in_path.suffix}"


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr-dir", type=Path, default=Path("../pad_js_audio"))
    ap.add_argument("--pattern", type=str, default="*_res.json*",
                    help='Glob pattern under --ocr-dir (default: "*_res.json*")')
    ap.add_argument("--transcript", type=Path, required=True, help="Transcript segments (.jsonl)")
    ap.add_argument("--out-dir", type=Path, default=Path("../gemini_audiorag_math"))
    ap.add_argument("--images-dir", type=Path, default=Path("../test_parsed_image"))
    ap.add_argument("--default-video-id", type=str, default="3",
                    help="Fallback video id if not inferable from filename")
    ap.add_argument("--model", type=str, default=os.getenv("GEMINI_MODEL", "gemini-3-flash-preview"))
    ap.add_argument("--topk", type=int, default=40)
    args = ap.parse_args()

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) in environment.")
    genai.configure(api_key=api_key)

    correct_model = genai.GenerativeModel(args.model)
    math_model = genai.GenerativeModel(args.model, system_instruction=MATH_CORRECTION_SYSTEM_PROMPT)

    segs = load_transcript_segments(args.transcript)
    h_lecture = build_lecture_hint(segs, top_k=args.topk)

    in_files = sorted(args.ocr_dir.glob(args.pattern))
    if not in_files:
        raise SystemExit(f"No input files found: {args.ocr_dir} / pattern={args.pattern}")

    for in_path in in_files:
        raw = load_json_or_jsonl_any(in_path)
        records, was_list = as_records(raw)

        vid_from_name, t_from_name = infer_vid_t_from_filename(in_path)
        video_id = vid_from_name or args.default_video_id

        out_records: List[Dict[str, Any]] = []

        for rec in records:
            rec_out = dict(rec)
            low_line_count = count_low_lines(rec, thr=CONF_MID)

            t = extract_t_seconds(rec)
            if t is None:
                t = t_from_name if t_from_name is not None else -1.0

            if t < 0:
                phase_id = "unknown"
                h_phase = "[PHASE_HINT]\n"
            else:
                phase_id = sec_to_phase_id(t)
                h_phase = build_phase_hint(segs, t, phase_id)

            ocr_text = extract_ocr_text(rec)
            conf = extract_confidence(rec)
            mode = route_by_conf(conf)

            if should_skip_ocr(ocr_text):
                corrected = ""
                mode = "pass_empty_ocr"
                rec_out["t_sec"] = t if t >= 0 else rec_out.get("t_sec")
                rec_out["phase_id"] = phase_id
                rec_out["conf_used"] = conf
                rec_out["route"] = mode
                rec_out["gemini_corrected_text"] = corrected
                rec_out["low_line_count"] = low_line_count
                out_records.append(rec_out)
                continue

            # math gate (override)
            math_like = is_math_like(ocr_text)

            corrected = ocr_text
            raw_out: Optional[str] = None

            if math_like:
                img_path = find_image(args.images_dir, video_id, t) if t >= 0 else None
                if img_path is None:
                    raw_out = gemini_correct_math_text(math_model, ocr_text, h_phase, h_lecture)
                    mode = "math_text"
                else:
                    raw_out = gemini_correct_math_with_image(math_model, ocr_text, img_path, h_phase, h_lecture)
                    mode = "math_image"

                if raw_out is not None:
                    if should_fallback_math(ocr_text, raw_out):
                        corrected = ocr_text
                        mode = mode + "_fallback"
                    else:
                        corrected = postprocess_math_latex(ocr_text, raw_out)

            else:
                if mode == "pass":
                    corrected = ocr_text
                elif mode == "text":
                    raw_out = gemini_correct_text(correct_model, ocr_text, h_phase, h_lecture)
                else:
                    img_path = find_image(args.images_dir, video_id, t) if t >= 0 else None
                    if img_path is None:
                        raw_out = gemini_correct_text(correct_model, ocr_text, h_phase, h_lecture)
                        mode = "text_fallback_no_image"
                    else:
                        raw_out = gemini_correct_with_image(correct_model, ocr_text, img_path, h_phase, h_lecture)

                if raw_out is not None:
                    if should_fallback(ocr_text, raw_out, h_phase, h_lecture):
                        corrected = ocr_text
                        mode = mode + "_fallback"
                    else:
                        corrected = raw_out

            rec_out["t_sec"] = t if t >= 0 else rec_out.get("t_sec")
            rec_out["phase_id"] = phase_id
            rec_out["conf_used"] = conf
            rec_out["route"] = mode
            rec_out["math_like"] = bool(math_like)
            rec_out["gemini_corrected_text"] = corrected
            rec_out["low_line_count"] = low_line_count

            out_records.append(rec_out)

        out_path = out_path_for_infile(in_path, args.out_dir)
        out_obj: Union[Dict[str, Any], List[Dict[str, Any]]] = out_records if was_list else out_records[0]
        write_json_or_jsonl_any(out_obj, out_path)
        print(f"[OK] {in_path.name} -> {out_path}")

    print(f"Done. Processed {len(in_files)} file(s).")


if __name__ == "__main__":
    main()

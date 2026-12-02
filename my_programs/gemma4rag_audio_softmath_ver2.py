#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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


_PHASES = [
    ("phase1",   0.0,            17 * 60 + 23),
    ("phase2",   17 * 60 + 23,   34 * 60 + 28),
    ("phase3",   34 * 60 + 28,   54 * 60 + 17),
    ("break",    54 * 60 + 17,   65 * 60 + 47),
    ("phase4",   65 * 60 + 47,   80 * 60 + 35),
    ("phase5",   80 * 60 + 35,   83 * 60 + 50),
]

CONF_HIGH = 0.87
CONF_MID = 0.71

W = 20.0
W_FWD = W / 2.0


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
    if isinstance(obj, dict):
        return [obj], False
    if isinstance(obj, list):
        return obj, True
    raise ValueError("Unsupported JSON root type.")


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


_IMG_PATH_RE = re.compile(r"(?P<vid>\d+)[_-](?P<t>\d+)_img", re.IGNORECASE)

def extract_t_seconds(rec: Dict[str, Any]) -> Optional[float]:
    for k in ("t", "sec", "seconds", "time", "timestamp", "t_sec"):
        if k in rec:
            v = _safe_float(rec.get(k))
            if v is not None and v >= 0:
                return v

    for k in ("input_path", "image_path", "path", "file", "filename", "image", "img"):
        v = rec.get(k)
        if isinstance(v, str) and v:
            m = _IMG_PATH_RE.search(v)
            if m:
                return float(m.group("t"))
            if "_img" in v.lower():
                nums = re.findall(r"(?<!\d)(\d{1,6})(?!\d)", v)
                if nums:
                    return float(nums[-1])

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


def extract_ocr_text(rec: Dict[str, Any]) -> str:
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
    v = rec.get("rec_scores")
    if isinstance(v, list) and v:
        vals: List[float] = []
        for x in v:
            fx = _safe_float(x)
            if fx is not None and 0.0 <= fx <= 1.0:
                vals.append(fx)
        if vals:
            return min(vals)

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
                return min(vals2)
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


_WEAK_MATH_OPS = r"[()\+\-\-−‐–—=,&]"
_STRONG_MATH_OPS = r"[*/×÷^＿_{}\[\]\\|]|∑|Σ|∫|√|≤|≥|≠|≈|→|←|⇒|⇔"

_MATH_FRAGMENT_RE = re.compile(r"^[\s0-9A-Za-z.,;:'\"()\[\]{}^_=&+\-−‐–—*/×÷\\]+$")
_JP_RE = re.compile(r"[ぁ-んァ-ン一-龥々〆ヵヶぁ-んァ-ンー]")
_HIRA_RE = re.compile(r"[ぁ-ん]")
_JP_FUNC_RE = re.compile(r"(です|ます|した|して|する|なる|この|その|あの|こと|ため|ので|から|まで|より|として|つまり|そして|しかし|また|ので|が|を|に|へ|と|で|や|の)")
_PUNCT_RE = re.compile(r"[。、，,.!?！？：:；;「」『』（）()]")

_LATEX_PAT = re.compile(r"(\\(frac|sum|prod|int|sqrt|mathbf|mathrm|cdot|operatorname)|\{[^}]*\})")
_STRONG_MATH_PAT = re.compile(r"(\\|_|\^|=|/|\{|\}|\[|\]|∑|Σ|√|≤|≥|≠|→|⇒)")
_PROB_PAT = re.compile(r"\bP\s*\([^)]*\|[^)]*\)")
_FUNC_CALL_PAT = re.compile(r"\b(exp|log|ln|sin|cos|tan|softmax|max|min|argmax|argmin)\s*\(", re.IGNORECASE)
_SUBSCRIPT_PAT = re.compile(r"[A-Za-z]\s*_\s*\{?\s*\d+\s*\}?")
_SUPERSCRIPT_PAT = re.compile(r"[A-Za-z]\s*\^\s*\{?\s*\d+\s*\}?")
_ASSIGN_PAT = re.compile(r"[A-Za-z0-9]\s*=\s*[A-Za-z0-9]")
_RATIO_PAT = re.compile(r"\d+\s*/\s*\d+")
_NUMBER_MANY_PAT = re.compile(r"(?:\d+[.,]?\d*\s*){3,}")
_PAGE_REF_PAT = re.compile(r"\b[Pp]\.?\s*\d{1,4}\b")
_TEXT_KEY_PAT = re.compile(r"(分類|層|正解|学習|教師|出力|入力|事前分布|現実|データ)")

# --- ADD these globals near the other regex / constants (top-level) ---

# Unicode subscript/superscript digit maps
_SUB_DIGITS = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
})
_SUP_DIGITS = str.maketrans({
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
})

# x₁ -> x_{1}, A₂ -> A_{2}  (after digit translation)
_UNI_SUBSCRIPT_FIX = re.compile(r"([A-Za-z])([0-9])")
_UNI_SUPERSCRIPT_FIX = re.compile(r"([A-Za-z0-9])\^([0-9])")


# --- REPLACE your normalize_ocr() with this patched version ---

def normalize_ocr(text: str) -> str:
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text))
    t = t.replace("\u3000", " ").strip()

    # 1) normalize unicode subscripts/superscripts digits to ASCII digits
    t = t.translate(_SUB_DIGITS).translate(_SUP_DIGITS)

    # 2) if subscripts were originally unicode digits, make them LaTeX-style subscripts
    #    (best-effort; works well for x₁, x₂ ... patterns)
    t = _UNI_SUBSCRIPT_FIX.sub(r"\1_{\2}", t)

    # 3) keep caret superscript as-is but normalize ^digit into ^{digit} (optional safety)
    t = _UNI_SUPERSCRIPT_FIX.sub(r"\1^{\2}", t)

    return t

def _char_counts(t: str) -> dict:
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

    if c["jp"] >= 8 and c["jp"] / n >= 0.25:
        return True

    if n >= 10 and c["jp"] / n >= 0.35:
        return True

    hira = len(_HIRA_RE.findall(t))
    if c["jp"] >= 6 and hira >= 2:
        return True

    if _JP_FUNC_RE.search(t):
        return True
    if c["punct"] >= 1 and n >= 15:
        return True
    if n >= 60:
        return True
    
    if c["jp"] >= 2 and _TEXT_KEY_PAT.search(t) and not _STRONG_MATH_PAT.search(t):
        return True
    
    return False

def is_math_like(text: str) -> bool:
    t = normalize_ocr(text)
    if not t:
        return False
    
    if _PROB_PAT.search(t):
        return True

    if (_LATEX_PAT.search(t) or _SUBSCRIPT_PAT.search(t) or _SUPERSCRIPT_PAT.search(t) or _FUNC_CALL_PAT.search(t)):
        return True
    if _RATIO_PAT.search(t) or _ASSIGN_PAT.search(t):
        return True

    if looks_like_sentence(t):
        if _PAGE_REF_PAT.search(t):
            if not (_LATEX_PAT.search(t) or _SUBSCRIPT_PAT.search(t) or _SUPERSCRIPT_PAT.search(t)
                    or _PROB_PAT.search(t) or _RATIO_PAT.search(t) or _ASSIGN_PAT.search(t)
                    or _FUNC_CALL_PAT.search(t)):
                return False
        # --- B 끝 ---

        if (_LATEX_PAT.search(t)
            or _SUBSCRIPT_PAT.search(t)
            or _SUPERSCRIPT_PAT.search(t)
            or _FUNC_CALL_PAT.search(t)):
            return True
        return False


    if _LATEX_PAT.search(t) or _SUBSCRIPT_PAT.search(t) or _SUPERSCRIPT_PAT.search(t):
        return True
    if _RATIO_PAT.search(t) or _ASSIGN_PAT.search(t):
        return True

    c = _char_counts(t)
    n = c["n"]
    if c["strong"] >= 1:
        mathy = c["digit"] + c["latin"] + c["strong"]
        if mathy / max(1, n) >= 0.45:
            return True

    if re.search(_WEAK_MATH_OPS, t):
        if c["digit"] >= 2 and n <= 40:
            mathy = c["digit"] + c["latin"] + c["strong"] + c["weak"]
            if mathy / max(1, n) >= 0.55:
                return True

    if _NUMBER_MANY_PAT.search(t) and n <= 60:
        return True

    return False


def is_math_mixed_block(ocr_text: str) -> bool:
    raw_lines = (ocr_text or "").splitlines()
    if len(raw_lines) < 2:
        return False
    nonempty = [ln for ln in raw_lines if ln.strip()]
    if len(nonempty) < 2:
        return False
    flags = [is_math_like(ln) for ln in nonempty]
    return (any(flags) and not all(flags))

def is_math_fragment_line(ln: str) -> bool:
    t = normalize_ocr(ln)
    if not t:
        return False
    # 일본어가 섞이면 파편으로 취급하지 않음
    if _JP_RE.search(t):
        return False
    # 너무 길면 제외
    if len([c for c in t if not c.isspace()]) > 8:
        return False
    # 기호/숫자/영문 위주면 파편
    if _MATH_FRAGMENT_RE.match(t) is None:
        return False
    # 최소한 숫자/수식기호 중 하나는 있어야 함
    c = _char_counts(t)
    if (c["digit"] + c["weak"] + c["strong"]) >= 1:
        return True
    return False


def _line_is_obviously_text(ln: str) -> bool:
    t = normalize_ocr(ln)
    if not t:
        return False
    if looks_like_sentence(t):
        return True
    c = _char_counts(t)
    if c["jp"] >= 2 and (c["jp"] / max(1, c["n"])) >= 0.25 and c["strong"] == 0 and not _ASSIGN_PAT.search(t):
        return True
    return False


def detect_split_single_math(ocr_text: str) -> bool:
    lines = [normalize_ocr(x) for x in (ocr_text or "").splitlines()]
    nonempty = [x for x in lines if x.strip()]
    if len(nonempty) < 2:
        return False
    if any(_line_is_obviously_text(x) for x in nonempty):
        return False

    # 여기 완화: 가운데 '8&' 같은 파편도 허용
    ok = True
    for x in nonempty:
        if is_math_like(x):
            continue
        if re.search(_WEAK_MATH_OPS, x):
            continue
        if is_math_fragment_line(x):
            continue
        ok = False
        break
    if not ok:
        return False

    lens = [len([c for c in x if not c.isspace()]) for x in nonempty]
    if max(lens) > 24:
        return False

    joined = " ".join(nonempty).lower()
    has_repeat = any(joined.count(k) >= 2 for k in ("exp(", "sin(", "cos(", "log(", "softmax", "argmax", "sum", "frac"))
    return has_repeat or (sum(lens) <= 30)


def find_math_runs(flags: List[bool]) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    i = 0
    n = len(flags)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        s = i
        while i < n and flags[i]:
            i += 1
        e = i - 1
        runs.append((s, e))
    return runs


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
    if "\n" in pp or "\r" in pp:
        return True
    return False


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


def _apply_text_only_line(
    correct_model: genai.GenerativeModel,
    orig_line: str,
    h_phase: str,
    h_lecture: str,
) -> str:
    ln = orig_line or ""
    if not ln.strip():
        return ""
    out = gemini_correct_text(correct_model, ln, h_phase, h_lecture)
    if should_fallback(ln, out, h_phase, h_lecture):
        return ln
    if (not is_math_like(ln)) and is_math_like(out):
        return ln
    return out


def _math_correct_once(
    math_model: genai.GenerativeModel,
    ocr_math_text: str,
    img_path: Optional[Path],
    h_phase: str,
    h_lecture: str,
) -> Tuple[str, str]:
    if img_path is None:
        raw = gemini_correct_math_text(math_model, ocr_math_text, h_phase, h_lecture)
        mode = "math_text"
    else:
        raw = gemini_correct_math_with_image(math_model, ocr_math_text, img_path, h_phase, h_lecture)
        mode = "math_image"
    if should_fallback_math(ocr_math_text, raw):
        return "", mode + "_fallback"
    pp = postprocess_math_latex(ocr_math_text, raw)
    if not pp:
        return "", mode + "_fallback"
    return pp, mode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr-dir", type=Path, default=Path("../pad_js_audio"))
    ap.add_argument("--pattern", type=str, default="*_res.json*",
                    help='Glob pattern under --ocr-dir (default: "*_res.json*")')
    ap.add_argument("--transcript", type=Path, required=True, help="Transcript segments (.jsonl)")
    ap.add_argument("--out-dir", type=Path, default=Path("../gemini_audiorag"))
    ap.add_argument("--images-dir", type=Path, default=Path("../test_parsed_image"))
    ap.add_argument("--default-video-id", type=str, default="3")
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
            base_mode = route_by_conf(conf)

            if should_skip_ocr(ocr_text):
                rec_out["t_sec"] = t if t >= 0 else rec_out.get("t_sec")
                rec_out["phase_id"] = phase_id
                rec_out["conf_used"] = conf
                rec_out["route"] = "pass_empty_ocr"
                rec_out["gemini_corrected_text"] = ""
                rec_out["low_line_count"] = low_line_count
                rec_out["math_like"] = False
                rec_out["math_mixed"] = False
                rec_out["math_split_single"] = False
                rec_out["merge_realigned"] = False
                out_records.append(rec_out)
                continue

            img_path = find_image(args.images_dir, video_id, t) if t >= 0 else None

            lines = (ocr_text or "").splitlines()
            nonempty_lines = [ln for ln in lines if (ln or "").strip()]

            math_split_single = detect_split_single_math(ocr_text)
            math_mixed = is_math_mixed_block(ocr_text) and (not math_split_single)

            corrected = ocr_text
            route = base_mode
            merge_realigned = False
            any_math = False

            if math_split_single:
                joined = " ".join([normalize_ocr(x) for x in nonempty_lines]).strip()
                formula, mroute = _math_correct_once(math_model, joined, img_path, h_phase, h_lecture)
                if not formula:
                    corrected = ocr_text
                    route = "math_split_single_" + mroute
                else:
                    out_lines = list(lines)
                    first_idx = next((i for i, ln in enumerate(lines) if (ln or "").strip()), 0)
                    out_lines[first_idx] = formula
                    for i in range(first_idx + 1, len(out_lines)):
                        if (out_lines[i] or "").strip():
                            out_lines[i] = ""
                    corrected = "\n".join(out_lines)
                    route = "math_split_single_" + mroute
                    any_math = True

                rec_out["math_like"] = True
                rec_out["math_mixed"] = False
                rec_out["math_split_single"] = True
                rec_out["merge_realigned"] = False

            elif math_mixed:
                math_flags: List[bool] = []
                for ln in lines:
                    if not (ln or "").strip():
                        math_flags.append(False)
                    else:
                        math_flags.append(is_math_like(ln))

                runs = find_math_runs(math_flags)

                out_lines: List[str] = list(lines)

                for i in range(1, len(lines) - 1):
                    if math_flags[i]:
                        continue
                    if math_flags[i - 1] and math_flags[i + 1] and is_math_fragment_line(lines[i]):
                        math_flags[i] = True

                for (s, e) in runs:
                    run_lines = [normalize_ocr(out_lines[i]) for i in range(s, e + 1) if (out_lines[i] or "").strip()]
                    if not run_lines:
                        continue
                    any_math = True
                    joined = " ".join(run_lines).strip()
                    formula, mroute = _math_correct_once(math_model, joined, img_path, h_phase, h_lecture)
                    if not formula:
                        continue
                    first_nonempty = next((i for i in range(s, e + 1) if (out_lines[i] or "").strip()), s)
                    out_lines[first_nonempty] = formula
                    for i in range(first_nonempty + 1, e + 1):
                        if (out_lines[i] or "").strip():
                            out_lines[i] = ""

                corrected = "\n".join(out_lines)
                route = "math_mixed_runmerge_" + base_mode
                rec_out["math_like"] = bool(any_math)
                rec_out["math_mixed"] = True
                rec_out["math_split_single"] = False
                rec_out["merge_realigned"] = merge_realigned

            else:
                math_like = is_math_like(ocr_text)
                if math_like:
                    formula, mroute = _math_correct_once(math_model, ocr_text, img_path, h_phase, h_lecture)
                    if formula:
                        corrected = formula
                        route = mroute
                    else:
                        corrected = ocr_text
                        route = mroute
                    rec_out["math_like"] = True
                    rec_out["math_mixed"] = False
                    rec_out["math_split_single"] = False
                    rec_out["merge_realigned"] = False
                else:
                    if base_mode == "pass":
                        corrected = ocr_text
                        route = "pass"
                    elif base_mode == "text":
                        out = gemini_correct_text(correct_model, ocr_text, h_phase, h_lecture)
                        if should_fallback(ocr_text, out, h_phase, h_lecture):
                            corrected = ocr_text
                            route = "text_fallback"
                        else:
                            corrected = out
                            route = "text"
                    else:
                        if img_path is None:
                            out = gemini_correct_text(correct_model, ocr_text, h_phase, h_lecture)
                            if should_fallback(ocr_text, out, h_phase, h_lecture):
                                corrected = ocr_text
                                route = "text_fallback_no_image"
                            else:
                                corrected = out
                                route = "text_fallback_no_image"
                        else:
                            out = gemini_correct_with_image(correct_model, ocr_text, img_path, h_phase, h_lecture)
                            if should_fallback(ocr_text, out, h_phase, h_lecture):
                                corrected = ocr_text
                                route = "image_fallback"
                            else:
                                corrected = out
                                route = "image"

                    rec_out["math_like"] = False
                    rec_out["math_mixed"] = False
                    rec_out["math_split_single"] = False
                    rec_out["merge_realigned"] = False

            rec_out["t_sec"] = t if t >= 0 else rec_out.get("t_sec")
            rec_out["phase_id"] = phase_id
            rec_out["conf_used"] = conf
            rec_out["route"] = route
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
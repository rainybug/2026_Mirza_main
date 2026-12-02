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

CONF_HIGH = 0.90
CONF_MID = 0.71

W = 20.0
W_FWD = W / 2.0


# -----------------------------
# Utils: JSON/JSONL I/O
# -----------------------------
def load_json_or_jsonl_any(path: Path) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    txt = path.read_text(encoding="utf-8")
    s = txt.lstrip()

    # 1) Try standard JSON first (works for { ... } or [ ... ])
    if s.startswith("{") or s.startswith("["):
        try:
            return json.loads(txt)
        except json.JSONDecodeError:
            pass

    # 2) Parse as multiple JSON objects (supports JSONL and multiline objects)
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

    # PATCH#1: include "input_path" (your OCR schema)
    """
    for k in ("image", "image_path", "input_path", "path", "file", "filename", "id", "key", "name"):
        v = rec.get(k)
        if not v:
            continue
        if isinstance(v, (int, float)) and float(v) >= 0:
            return float(v)
        if isinstance(v, str):
            m = _T_FROM_STR_RE.search(v)
            if m:
                return float(m.group(1))

    return None
    """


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
    # PATCH#2: your OCR schema (rec_texts: list[str])
    v = rec.get("rec_texts")
    if isinstance(v, list) and v:
        parts = [str(x).strip() for x in v if str(x).strip()]
        if parts:
            return "\n".join(parts)

    # legacy/common keys
    for k in ("ocr_text", "text", "raw_text", "pred_text", "rec_text", "recognized_text"):
        vv = rec.get(k)
        if isinstance(vv, str) and vv.strip():
            return vv.strip()

    # generic list containers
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
    # PATCH#3: your OCR schema (rec_scores: list[float])
    v = rec.get("rec_scores")
    if isinstance(v, list) and v:
        vals: List[float] = []
        for x in v:
            fx = _safe_float(x)
            if fx is not None and 0.0 <= fx <= 1.0:
                vals.append(fx)
        if vals:
            return sum(vals) / len(vals)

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
                return sum(vals2) / len(vals2)
    return None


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
            print(p)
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
    ap.add_argument("--out-dir", type=Path, default=Path("../gemini_audiorag"))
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
    model = genai.GenerativeModel(args.model)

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

            t = extract_t_seconds(rec)
            print(t)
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
                out_records.append(rec_out)
                continue

            corrected = ocr_text
            raw_out: Optional[str] = None

            if mode == "pass":
                corrected = ocr_text
            elif mode == "text":
                raw_out = gemini_correct_text(model, ocr_text, h_phase, h_lecture)
            else:
                img_path = find_image(args.images_dir, video_id, t) if t >= 0 else None
                if img_path is None:
                    raw_out = gemini_correct_text(model, ocr_text, h_phase, h_lecture)
                    mode = "text_fallback_no_image"
                else:
                    raw_out = gemini_correct_with_image(model, ocr_text, img_path, h_phase, h_lecture)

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
            rec_out["gemini_corrected_text"] = corrected

            out_records.append(rec_out)

        out_path = out_path_for_infile(in_path, args.out_dir)
        out_obj: Union[Dict[str, Any], List[Dict[str, Any]]] = out_records if was_list else out_records[0]
        write_json_or_jsonl_any(out_obj, out_path)
        print(f"[OK] {in_path.name} -> {out_path}")

    print(f"Done. Processed {len(in_files)} file(s).")


if __name__ == "__main__":
    main()

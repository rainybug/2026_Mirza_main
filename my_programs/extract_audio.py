#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_mode.py

Extract plain text (.txt) from OCR/LLM result JSON/JSONL for BLEU evaluation.

Modes:
- pad_ocr      : PaddleOCR result (*_res.json / jsonl). Uses rec_texts (+ rec_scores if needed).
- gemini_audio : Gemini output (*_gemini_audiorag.json / jsonl). Prefers gemini_corrected_text.
- llama_audio  : LLaMA output (*_llama_audiorag.json / jsonl). Prefers llama_corrected_text (fallback keys supported).

Output:
- Writes one .txt per input file: "{video_id}_{t}_{mode}.txt" under --out-dir
  (video_id,t inferred from filename when possible, else uses stem)

Notes:
- Keeps line breaks as-is (multiline strings preserved).
- For list-root JSON, concatenates each record's extracted text with "\n".
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


# -----------------------------
# JSON / JSONL loader (robust)
# -----------------------------
def load_json_or_jsonl_any(path: Path) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    txt = path.read_text(encoding="utf-8")
    s = txt.lstrip()

    # 1) Try standard JSON first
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
        if not raw_line.strip():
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


def as_records(obj: Union[Dict[str, Any], List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], bool]:
    if isinstance(obj, dict):
        return [obj], False
    if isinstance(obj, list):
        return obj, True
    raise ValueError("Unsupported JSON root type.")


# -----------------------------
# Filename -> (vid, t) inference
# -----------------------------
_VID_T_RE = re.compile(r"(?P<vid>\d+)[_-](?P<t>\d+)(?!\d)")


def infer_vid_t_from_stem(stem: str) -> Tuple[Optional[str], Optional[str]]:
    m = _VID_T_RE.search(stem)
    if not m:
        return None, None
    return m.group("vid"), m.group("t")


def make_out_stem(in_path: Path, mode: str) -> str:
    vid, t = infer_vid_t_from_stem(in_path.stem)
    if vid and t:
        return f"{vid}_{t}_{mode}"
    return f"{in_path.stem}_{mode}"


# -----------------------------
# Text extractors (mode-aware)
# -----------------------------
def _join_lines(parts: List[str]) -> str:
    parts = [p for p in (p.strip("\n") for p in parts) if p is not None]
    return "\n".join([p for p in parts if p != ""]).rstrip()


def extract_pad_ocr_text(rec: Dict[str, Any]) -> str:
    # Primary: rec_texts (your PaddleOCR JSON format)
    if isinstance(rec.get("rec_texts"), list) and rec["rec_texts"]:
        return _join_lines([str(x) for x in rec["rec_texts"]])

    # Fallback keys (in case you have other OCR formats)
    for k in ("ocr_text", "text", "raw_text", "pred_text"):
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()

    # Fallback: lists of dicts with "text"
    for k in ("lines", "items", "tokens", "results"):
        v = rec.get(k)
        if isinstance(v, list) and v:
            parts: List[str] = []
            for it in v:
                if isinstance(it, dict) and isinstance(it.get("text"), str):
                    parts.append(it["text"])
                elif isinstance(it, str):
                    parts.append(it)
            if parts:
                return _join_lines(parts)

    return ""


def extract_gemini_audio_text(rec: Dict[str, Any]) -> str:
    # Prefer corrected output from your pipeline
    for k in ("gemini_corrected_text", "corrected_text", "revised_text"):
        v = rec.get(k)
        if isinstance(v, str) and v.strip() != "":
            return v.rstrip()

    # Fallback to original OCR text if corrected missing
    return extract_pad_ocr_text(rec)


def extract_llama_audio_text(rec: Dict[str, Any]) -> str:
    # Common keys for llama pipeline outputs (robust)
    for k in (
        "llama_corrected_text",
        "llama_revised_text",
        "llama_text",
        "corrected_text",
        "revised_text",
        "postcorrect_text",
    ):
        v = rec.get(k)
        if isinstance(v, str) and v.strip() != "":
            return v.rstrip()

    return extract_pad_ocr_text(rec)


def extract_text_by_mode(mode: str, obj: Union[Dict[str, Any], List[Dict[str, Any]]]) -> str:
    records, _ = as_records(obj)

    if mode == "pad_audio":
        texts = [extract_pad_ocr_text(r) for r in records]
    elif mode == "gemini_audio":
        texts = [extract_gemini_audio_text(r) for r in records]
    elif mode == "llama_audio":
        texts = [extract_llama_audio_text(r) for r in records]
    elif mode == "gemini_audio_math":
        texts = [extract_gemini_audio_text(r) for r in records]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # If a single dict contains multiline text, keep it as-is.
    # If list-root, concatenate each record with a newline boundary.
    out = "\n".join([t.rstrip() for t in texts if t is not None and t != ""]).rstrip()
    return out


# -----------------------------
# Defaults per mode
# -----------------------------
def default_in_dir_for_mode(mode: str) -> Path:
    if mode == "pad_audio":
        return Path("../pad_js_audio")
    if mode == "gemini_audio":
        return Path("../gemini_audiorag")
    if mode == "llama_audio":
        return Path("../llama_audiorag")
    if mode == "gemini_audio_math":
        return Path("../gemini_audiorag_math")
    return Path(".")


def default_pattern_for_mode(mode: str) -> str:
    if mode == "pad_audio":
        return "*_res.json*"
    if mode == "gemini_audio":
        return "*_gemini_audiorag.json*"
    if mode == "llama_audio":
        return "*_llama_audiorag.json*"
    if mode == "gemini_audio_math":
        return "*_gemini_audiorag.json*"
    return "*.json*"


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pad_audio", "gemini_audio", "llama_audio", "gemini_audio_math"])
    ap.add_argument("--in-dir", type=Path, default=None, help="Input directory (default depends on --mode)")
    ap.add_argument("--pattern", type=str, default=None, help="Glob pattern under --in-dir (default depends on --mode)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: ../results/{mode})")
    args = ap.parse_args()

    in_dir = args.in_dir if args.in_dir is not None else default_in_dir_for_mode(args.mode)
    pattern = args.pattern if args.pattern is not None else default_pattern_for_mode(args.mode)
    out_dir = args.out_dir if args.out_dir is not None else Path("../results") / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)

    in_files = sorted(in_dir.glob(pattern))
    if not in_files:
        raise SystemExit(f"No input files found: {in_dir} / pattern={pattern}")

    ok = 0
    for p in in_files:
        try:
            obj = load_json_or_jsonl_any(p)
            text = extract_text_by_mode(args.mode, obj)
            out_stem = make_out_stem(p, args.mode)
            out_path = out_dir / f"{out_stem}.txt"
            out_path.write_text(text + ("\n" if not text.endswith("\n") else ""), encoding="utf-8")
            ok += 1
        except Exception as e:
            print(f"[ERR] {p.name}: {e}")

    print(f"Done. mode={args.mode} inputs={len(in_files)} ok={ok} out_dir={out_dir}")


if __name__ == "__main__":
    main()
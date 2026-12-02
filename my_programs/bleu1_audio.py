#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
jp_batch_scorer_bleu1_v2.py

Policy (updated):
- WER: line-level tokens (each non-empty line is a token)
- BLEU-1 / CER: document-level (whole file text merged)

Usage:
    python jp_batch_scorer_bleu1_v2.py [pad_audio|gemini_audio|llama_audio|gemini_audio_math]
  (aliases: pad, gemini, llama)

Hyp dir: ../results/{mode}
    expected hyp filename: "{vid}_{t}_{mode}.txt"

Ref dir: ../results/answer_audio
    expected ref filename: "{vid}_{t}_answer.txt"

Output: ../results/scores_{mode}_bleu1.tsv

Metrics (per file):
- bleu1_doc : BLEU-1 (char) on whole document (smoothed) + brevity penalty
- cer_doc   : CER on whole document (char edit ops / ref chars)
- wer_line  : WER on line tokens (edit ops / ref lines)

Also prints both:
- Macro average (mean of per-file scores)
- Global "corpus" (concatenate all docs for BLEU/CER; sum ops for WER)
"""

from __future__ import annotations

import sys
import re
import math
import unicodedata
from pathlib import Path
from typing import List, Tuple, Sequence, Iterable
from collections import Counter


# =========================
# Normalization configs
# =========================
# For BLEU/CER (document-level):
DOC_NFKC = True
DOC_LOWER = False
DOC_STRIP_SPACES = True  # removes ALL whitespace including '\n' (stable against formatting)

# For line-level WER:
LINE_NFKC = True
LINE_LOWER = False
LINE_STRIP_SPACES = True  # removes spaces/tabs; keeps content stable per line
DROP_EMPTY_LINES = True


# ------------------------
# I/O
# ------------------------
def read_lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf-8").splitlines()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def normalize_text(s: str, nfkc: bool = True, lower: bool = False, strip_spaces: bool = False) -> str:
    if nfkc:
        s = unicodedata.normalize("NFKC", s)
    if lower:
        s = s.lower()
    if strip_spaces:
        # remove all unicode whitespace (space, tab, newline, etc.)
        s = "".join(ch for ch in s if not ch.isspace())
    return s


# ------------------------
# Tokenizers
# ------------------------
def char_tokens(s: str) -> List[str]:
    return list(s)


def line_tokens(lines: List[str]) -> List[str]:
    toks: List[str] = []
    for ln in lines:
        ln2 = normalize_text(ln, nfkc=LINE_NFKC, lower=LINE_LOWER, strip_spaces=LINE_STRIP_SPACES)
        if DROP_EMPTY_LINES and (ln2 == ""):
            continue
        toks.append(ln2)
    return toks


# ------------------------
# BLEU-1 (char-level)
# ------------------------
def ngrams(tokens: Sequence[str], n: int):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def modified_precision_1(hyp: Sequence[str], ref: Sequence[str]) -> float:
    hyp_1 = Counter(ngrams(hyp, 1))
    ref_1 = Counter(ngrams(ref, 1))
    num = sum(min(v, ref_1.get(k, 0)) for k, v in hyp_1.items())
    den = max(1, sum(hyp_1.values()))
    return num / den


def sentence_bleu1(hyp: Sequence[str], ref: Sequence[str], smooth: bool = True) -> float:
    if len(hyp) == 0:
        return 0.0
    p1 = modified_precision_1(hyp, ref)
    if p1 == 0.0 and smooth:
        p1 = 1.0 / (max(1, len(hyp)) + 1.0)

    ref_len = len(ref)
    hyp_len = len(hyp)
    if hyp_len == 0:
        bp = 0.0
    elif hyp_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1.0 - ref_len / max(1, hyp_len))
    return bp * p1


# ------------------------
# Edit distance ops for WER/CER
# ------------------------
def edit_ops(hyp: Sequence[str], ref: Sequence[str]) -> Tuple[int, int, int]:
    """
    Returns (S, I, D) counts on transforming ref -> hyp alignment.
    DP is O(n*m). Typically OK for short OCR docs/lines.
    """
    n, m = len(ref), len(hyp)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[None] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = "I"

    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            cand = [
                (dp[i - 1][j] + 1, "D"),
                (dp[i][j - 1] + 1, "I"),
                (dp[i - 1][j - 1] + cost, "S" if cost else "M"),
            ]
            dp[i][j], bt[i][j] = min(cand, key=lambda x: x[0])

    i, j = n, m
    s = ins = dele = 0
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == "M":
            i -= 1
            j -= 1
        elif op == "S":
            s += 1
            i -= 1
            j -= 1
        elif op == "I":
            ins += 1
            j -= 1
        elif op == "D":
            dele += 1
            i -= 1
        else:
            if i > 0:
                dele += 1
                i -= 1
            elif j > 0:
                ins += 1
                j -= 1
    return s, ins, dele


def rate_from_ops(hyp_tokens: Sequence[str], ref_tokens: Sequence[str]) -> Tuple[float, Tuple[int, int, int], int]:
    s, i, d = edit_ops(hyp_tokens, ref_tokens)
    N = max(1, len(ref_tokens))
    return (s + i + d) / N, (s, i, d), N


# ------------------------
# Scoring per file (updated policy)
# ------------------------
def score_pair(ref_path: Path, hyp_path: Path) -> dict:
    # raw
    ref_lines = read_lines(ref_path)
    hyp_lines = read_lines(hyp_path)

    # 1) WER: line-level tokens (no truncation!)
    ref_tok_line = line_tokens(ref_lines)
    hyp_tok_line = line_tokens(hyp_lines)
    wer_line, (S_l, I_l, D_l), N_l = rate_from_ops(hyp_tok_line, ref_tok_line)

    # 2) BLEU/CER: document-level (merge whole doc)
    ref_text = read_text(ref_path)
    hyp_text = read_text(hyp_path)

    ref_doc = normalize_text(ref_text, nfkc=DOC_NFKC, lower=DOC_LOWER, strip_spaces=DOC_STRIP_SPACES)
    hyp_doc = normalize_text(hyp_text, nfkc=DOC_NFKC, lower=DOC_LOWER, strip_spaces=DOC_STRIP_SPACES)

    ref_tok_char = char_tokens(ref_doc)
    hyp_tok_char = char_tokens(hyp_doc)

    bleu1_doc = sentence_bleu1(hyp_tok_char, ref_tok_char, smooth=True)

    cer_doc, (S_c, I_c, D_c), N_c = rate_from_ops(hyp_tok_char, ref_tok_char)

    return {
        "ref_lines": len(ref_lines),
        "hyp_lines": len(hyp_lines),
        "ref_line_tokens": len(ref_tok_line),
        "hyp_line_tokens": len(hyp_tok_line),
        "ref_chars": len(ref_tok_char),
        "hyp_chars": len(hyp_tok_char),
        "bleu1_doc": bleu1_doc,
        "wer_line": wer_line,
        "cer_doc": cer_doc,
        # keep ops for global aggregation
        "_ops_line": (S_l, I_l, D_l, N_l),
        "_ops_char": (S_c, I_c, D_c, N_c),
        "_doc_tokens": (hyp_tok_char, ref_tok_char),
    }


# ------------------------
# Batch runner
# ------------------------
def main() -> None:
    valid_modes = {"pad_audio", "gemini_audio", "llama_audio", "pad", "gemini", "llama", "gemini_audio_math"}
    if len(sys.argv) != 2 or sys.argv[1] not in valid_modes:
        print("Usage: python jp_batch_scorer_bleu1_v2.py [pad_audio|gemini_audio|llama_audio|gemini_audio_math]", file=sys.stderr)
        sys.exit(1)

    arg_mode = sys.argv[1]
    if arg_mode == "pad":
        mode = "pad_audio"
    elif arg_mode == "gemini":
        mode = "gemini_audio"
    elif arg_mode == "llama":
        mode = "llama_audio"
    elif arg_mode == "gemini_audio_math":
        mode = "gemini_audio_math"
    else:
        mode = arg_mode

    base = Path(__file__).resolve().parent
    hyp_dir = (base / f"../results/{mode}").resolve()
    ref_dir = (base / "../results/answer_audio").resolve()
    out_path = (base / f"../results/scores_{mode}_bleu1.tsv").resolve()

    if not hyp_dir.exists():
        print(f"[ERROR] hyp dir not found: {hyp_dir}", file=sys.stderr)
        sys.exit(1)
    if not ref_dir.exists():
        print(f"[ERROR] ref dir not found: {ref_dir}", file=sys.stderr)
        sys.exit(1)

    # Match: {vid}_{t}_{mode}.txt  <->  {vid}_{t}_answer.txt
    pat = re.compile(r"^(?P<vid>\d+)_(?P<t>\d+)_" + re.escape(mode) + r"\.txt$", re.IGNORECASE)

    pairs = []
    for hyp_file in sorted(hyp_dir.glob("*.txt")):
        m = pat.match(hyp_file.name)
        if not m:
            continue
        vid = m.group("vid")
        t = m.group("t")
        ref_file = ref_dir / f"{vid}_{t}_answer.txt"
        if ref_file.exists():
            pairs.append((vid, t, ref_file, hyp_file))
        else:
            print(f"[WARN] missing ref for {hyp_file.name} → expected {ref_file.name}", file=sys.stderr)

    if not pairs:
        print("[ERROR] No matched pairs found.", file=sys.stderr)
        sys.exit(1)

    pairs.sort(key=lambda x: (int(x[0]), int(x[1])))

    rows = []

    # Macro (mean of per-file scores)
    macro_sum = {"bleu1_doc": 0.0, "wer_line": 0.0, "cer_doc": 0.0}

    # Global corpus:
    # - BLEU/CER: concatenate all document char tokens
    hyp_all_chars: List[str] = []
    ref_all_chars: List[str] = []

    # - WER: sum ops on line tokens
    S_l = I_l = D_l = N_l = 0
    S_c = I_c = D_c = N_c = 0

    for vid, t, ref_path, hyp_path in pairs:
        m = score_pair(ref_path, hyp_path)
        rows.append((vid, t, hyp_path.name, m))

        macro_sum["bleu1_doc"] += m["bleu1_doc"]
        macro_sum["wer_line"] += m["wer_line"]
        macro_sum["cer_doc"] += m["cer_doc"]

        # global
        sl, il, dl, nl = m["_ops_line"]
        S_l += sl
        I_l += il
        D_l += dl
        N_l += nl

        sc, ic, dc, nc = m["_ops_char"]
        S_c += sc
        I_c += ic
        D_c += dc
        N_c += nc

        hyp_chars, ref_chars = m["_doc_tokens"]
        hyp_all_chars.extend(hyp_chars)
        ref_all_chars.extend(ref_chars)

    nfiles = len(rows)
    macro = {k: (macro_sum[k] / max(1, nfiles)) for k in macro_sum}

    # "Global corpus" scores
    bleu1_global = sentence_bleu1(hyp_all_chars, ref_all_chars, smooth=True)
    cer_global = (S_c + I_c + D_c) / max(1, N_c)
    wer_global = (S_l + I_l + D_l) / max(1, N_l)

    print(f"Mode: {mode} | Files: {nfiles}")

    print("\n[MACRO: mean of per-file scores]")
    print(f"Macro BLEU-1 (doc, char): {macro['bleu1_doc']:.6f}")
    print(f"Macro WER    (line):      {macro['wer_line']:.6f}")
    print(f"Macro CER    (doc, char): {macro['cer_doc']:.6f}")

    print("\n[GLOBAL: concatenated docs / summed ops]")
    print(f"Global BLEU-1 (doc, char): {bleu1_global:.6f}")
    print(f"Global WER    (line):      {wer_global:.6f}")
    print(f"Global CER    (doc, char): {cer_global:.6f}")

    header = (
        "video_id\tt\tfile\tref_lines\thyp_lines\t"
        "ref_line_tokens\thyp_line_tokens\tref_chars\thyp_chars\t"
        "bleu1_doc\twer_line\tcer_doc\n"
    )
    lines_out = [header]
    for vid, t, fname, m in rows:
        lines_out.append(
            f"{vid}\t{t}\t{fname}\t{m['ref_lines']}\t{m['hyp_lines']}\t"
            f"{m['ref_line_tokens']}\t{m['hyp_line_tokens']}\t{m['ref_chars']}\t{m['hyp_chars']}\t"
            f"{m['bleu1_doc']:.6f}\t{m['wer_line']:.6f}\t{m['cer_doc']:.6f}\n"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(lines_out), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
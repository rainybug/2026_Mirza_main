#!/usr/bin/env python3 
# -*- coding: utf-8 -*-
"""
jp_batch_scorer_bleu1.py
- Usage: python jp_batch_scorer_bleu1.py [gpt|ocr|pad|llama|gemini]
- Hyp dir: ../results/{mode}
- Ref dir: ../results/answer
- Match: result{N}_{mode}.txt  <-> answer{N}.txt
- Metrics: BLEU-1 (char, smoothed), WER (Japanese tokens via fugashi if available), CER
  * BLEU-1 = 유니그램 정밀도 기반 + brevity penalty (연속성 미평가)
"""

import sys
import re
import math
import unicodedata
from pathlib import Path
from typing import List, Tuple, Sequence, Iterable
from collections import Counter

# ------------------------
# Optional Japanese tokenizer (fugashi)
# ------------------------
_TAGGER = None
_TAGGER_ERR = None
try:
    from fugashi import Tagger  # MeCab wrapper
    _TAGGER = Tagger()  # uses unidic-lite if installed
except Exception as e:
    _TAGGER_ERR = e

def ja_word_tokens(s: str) -> List[str]:
    """Japanese word tokens via fugashi if available; otherwise whitespace split."""
    if _TAGGER is not None:
        return [m.surface for m in _TAGGER(s)]
    return s.split()

# ------------------------
# I/O & normalization
# ------------------------
def read_lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf-8").splitlines()

def normalize_text(s: str, nfkc: bool = True, lower: bool = False, strip_spaces: bool = False) -> str:
    if nfkc:
        s = unicodedata.normalize("NFKC", s)
    if lower:
        s = s.lower()
    if strip_spaces:
        s = "".join(ch for ch in s if not ch.isspace())
    return s

# ------------------------
# Tokenizers
# ------------------------
def char_tokens(s: str) -> List[str]:
    return list(s)

# ------------------------
# BLEU-1 (char-level)
# ------------------------
def ngrams(tokens: Sequence[str], n: int):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

def modified_precision_1(hyp: Sequence[str], ref: Sequence[str]) -> float:
    """Unigram modified precision."""
    hyp_1 = Counter(ngrams(hyp, 1))
    ref_1 = Counter(ngrams(ref, 1))
    num = sum(min(v, ref_1.get(k, 0)) for k, v in hyp_1.items())
    den = max(1, sum(hyp_1.values()))
    return num / den

def sentence_bleu1(hyp: Sequence[str], ref: Sequence[str], smooth: bool = True) -> float:
    """BLEU-1 with brevity penalty and optional add-one smoothing."""
    if len(hyp) == 0:
        return 0.0
    p1 = modified_precision_1(hyp, ref)
    if p1 == 0.0 and smooth:
        # add-one smoothing: 1 / (|hyp| + 1)
        p1 = 1.0 / (max(1, len(hyp)) + 1.0)

    # brevity penalty
    ref_len = len(ref)
    hyp_len = len(hyp)
    if hyp_len == 0:
        bp = 0.0
    elif hyp_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1.0 - ref_len / max(1, hyp_len))
    return bp * p1

def corpus_bleu1(hyps: Iterable[Sequence[str]], refs: Iterable[Sequence[str]], smooth: bool = True) -> float:
    """Corpus-level BLEU-1 by concatenating tokens across lines."""
    hyp_cat: List[str] = []
    ref_cat: List[str] = []
    for h, r in zip(hyps, refs):
        hyp_cat.extend(h)
        ref_cat.extend(r)
    return sentence_bleu1(hyp_cat, ref_cat, smooth=smooth)

# ------------------------
# Edit distance for WER/CER
# ------------------------
def edit_ops(hyp: Sequence[str], ref: Sequence[str]) -> Tuple[int, int, int]:
    """Return (subs, ins, dels) using dynamic programming."""
    n, m = len(ref), len(hyp)
    dp = [[0]*(m+1) for _ in range(n+1)]
    bt = [[None]*(m+1) for _ in range(n+1)]
    for i in range(1, n+1):
        dp[i][0] = i
        bt[i][0] = 'D'
    for j in range(1, m+1):
        dp[0][j] = j
        bt[0][j] = 'I'
    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = 0 if ref[i-1] == hyp[j-1] else 1
            cand = [
                (dp[i-1][j] + 1, 'D'),
                (dp[i][j-1] + 1, 'I'),
                (dp[i-1][j-1] + cost, 'S' if cost else 'M')
            ]
            dp[i][j], bt[i][j] = min(cand, key=lambda x: x[0])
    i, j = n, m
    s = ins = dele = 0
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == 'M':
            i -= 1; j -= 1
        elif op == 'S':
            s += 1; i -= 1; j -= 1
        elif op == 'I':
            ins += 1; j -= 1
        elif op == 'D':
            dele += 1; i -= 1
        else:
            if i > 0:
                dele += 1; i -= 1
            elif j > 0:
                ins += 1; j -= 1
    return s, ins, dele

def wer_from_tokens(hyp_tokens: Sequence[str], ref_tokens: Sequence[str]) -> Tuple[float, Tuple[int,int,int], int]:
    s, i, d = edit_ops(hyp_tokens, ref_tokens)
    N = max(1, len(ref_tokens))
    return (s + i + d) / N, (s, i, d), N

def corpus_wer(hyps: Iterable[Sequence[str]], refs: Iterable[Sequence[str]]) -> Tuple[float, Tuple[int,int,int], int]:
    S = I = D = N = 0
    for h, r in zip(hyps, refs):
        w, (s,i,d), n = wer_from_tokens(h, r)
        S += s; I += i; D += d; N += n
    return (S + I + D) / max(1, N), (S, I, D), N

# ------------------------
# Scoring per file
# ------------------------
def score_pair(ref_path: Path, hyp_path: Path):
    """Return metrics for (ref, hyp)."""
    # read
    ref_lines = read_lines(ref_path)
    hyp_lines = read_lines(hyp_path)
    n = min(len(ref_lines), len(hyp_lines))
    ref_lines = ref_lines[:n]
    hyp_lines = hyp_lines[:n]

    # normalize (NFKC; strip spaces to reduce spacing noise)
    ref_norm = [normalize_text(x, nfkc=True, lower=False, strip_spaces=True) for x in ref_lines]
    hyp_norm = [normalize_text(x, nfkc=True, lower=False, strip_spaces=True) for x in hyp_lines]

    # BLEU-1 (char)
    ref_tok_bleu = [char_tokens(x) for x in ref_norm]
    hyp_tok_bleu = [char_tokens(x) for x in hyp_norm]
    bleu1_per_line = [sentence_bleu1(h, r, smooth=True) for h, r in zip(hyp_tok_bleu, ref_tok_bleu)]
    bleu1_macro = sum(bleu1_per_line) / len(bleu1_per_line) if bleu1_per_line else 0.0
    bleu1_corpus = corpus_bleu1(hyp_tok_bleu, ref_tok_bleu, smooth=True)

    # WER (Japanese tokens)
    ref_tok_wer = [ja_word_tokens(x) for x in ref_norm]
    hyp_tok_wer = [ja_word_tokens(x) for x in hyp_norm]
    wer_vals = [wer_from_tokens(h, r)[0] for h, r in zip(hyp_tok_wer, ref_tok_wer)]
    wer_macro = sum(wer_vals) / len(wer_vals) if wer_vals else 0.0
    wer_corpus, (S,I,D), N = corpus_wer(hyp_tok_wer, ref_tok_wer)

    # CER
    ref_tok_cer = [char_tokens(x) for x in ref_norm]
    hyp_tok_cer = [char_tokens(x) for x in hyp_norm]
    S_c = I_c = D_c = N_c = 0
    for h, r in zip(hyp_tok_cer, ref_tok_cer):
        _, (s,i,d), n = wer_from_tokens(h, r)
        S_c += s; I_c += i; D_c += d; N_c += n
    cer_val = (S_c + I_c + D_c) / max(1, N_c)

    return {
        "lines": n,
        "bleu1_corpus": bleu1_corpus,
        "bleu1_macro": bleu1_macro,
        "wer_corpus": wer_corpus,
        "wer_macro": wer_macro,
        "cer": cer_val,
    }

# ------------------------
# Batch runner
# ------------------------
def main():
    # 사용 가능한 모드 (lla는 llama의 별칭으로 처리)
    valid_modes = {"gpt", "ocr", "pad", "llama","lla", "gemini"}

    if len(sys.argv) != 2 or sys.argv[1] not in valid_modes:
        print("Usage: python jp_batch_scorer_bleu1.py [gpt|ocr|pad|llama|gemini]", file=sys.stderr)
        sys.exit(1)

    arg_mode = sys.argv[1]
    # 별칭 매핑: "lla" -> "llama"
    if arg_mode == "lla":
        mode = "llama"
    else:
        mode = arg_mode

    base = Path(__file__).resolve().parent
    hyp_dir = (base / f"../results/{mode}").resolve()
    ref_dir = (base / "../results/answer").resolve()
    out_path = (base / f"../results/scores_{mode}_bleu1.tsv").resolve()

    if not hyp_dir.exists():
        print(f"[ERROR] hyp dir not found: {hyp_dir}", file=sys.stderr); sys.exit(1)
    if not ref_dir.exists():
        print(f"[ERROR] ref dir not found: {ref_dir}", file=sys.stderr); sys.exit(1)

    # 파일 매칭: result{N}_{mode}.txt -> answer{N}.txt
    pat = re.compile(r"result(\d+)_" + re.escape(mode) + r"\.txt$", re.IGNORECASE)
    pairs = []
    for hyp_file in sorted(hyp_dir.glob("*.txt")):
        m = pat.search(hyp_file.name)
        if not m:
            continue
        idx = m.group(1)
        ref_file = ref_dir / f"answer{idx}.txt"
        if ref_file.exists():
            pairs.append((idx, ref_file, hyp_file))
        else:
            print(f"[WARN] missing ref for {hyp_file.name} → expected {ref_file.name}", file=sys.stderr)

    if not pairs:
        print("[ERROR] No matched pairs found.", file=sys.stderr)
        sys.exit(1)
    pairs.sort(key=lambda x: int(x[0]))

    if _TAGGER is None:
        print("[WARN] fugashi(MeCab) not available → WER uses whitespace split (NOT recommended for JA).", file=sys.stderr)
        if _TAGGER_ERR:
            print(f"[WARN] import error: {_TAGGER_ERR}", file=sys.stderr)
        print("TIP: pip install fugashi unidic-lite", file=sys.stderr)

    # 채점
    rows = []
    agg = {"bleu1_corpus": 0.0, "bleu1_macro": 0.0, "wer_corpus": 0.0, "wer_macro": 0.0, "cer": 0.0}
    for idx, ref_path, hyp_path in pairs:
        m = score_pair(ref_path, hyp_path)
        rows.append((idx, hyp_path.name, m))
        for k in agg:
            agg[k] += m[k]

    nfiles = len(rows)
    for k in agg:
        agg[k] /= nfiles

    # 출력 요약
    print(f"Mode: {mode} | Files: {nfiles}")
    print(f"Avg Corpus BLEU-1 (char): {agg['bleu1_corpus']:.4f}")
    print(f"Avg  Macro BLEU-1 (char): {agg['bleu1_macro']:.4f}")
    print(f"Avg Corpus    WER (JA):  {agg['wer_corpus']:.4f}")
    print(f"Avg  Macro    WER (JA):  {agg['wer_macro']:.4f}")
    print(f"Avg CER (char-level):    {agg['cer']:.4f}")

    # TSV 저장
    header = "index\tfile\tlines\tbleu1_corpus\tbleu1_macro\twer_corpus\twer_macro\tcer\n"
    lines = [header]
    for idx, fname, m in rows:
        lines.append(
            f"{idx}\t{fname}\t{m['lines']}\t{m['bleu1_corpus']:.6f}\t{m['bleu1_macro']:.6f}\t"
            f"{m['wer_corpus']:.6f}\t{m['wer_macro']:.6f}\t{m['cer']:.6f}\n"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(lines), encoding="utf-8")
    print(f"\nSaved: {out_path}")

if __name__ == "__main__":
    main()

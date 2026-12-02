# -*- coding: utf-8 -*-
from __future__ import annotations  # Py3.9 이하 타입힌트 안전장치

import os
import json
import re
import unicodedata
import argparse
import time
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import difflib

import requests
from pptx import Presentation
import google.generativeai as genai

_MATH_OPS = r"[+\-−‐-–—*/×÷^＿_{}\[\]]"  # 자주 나오는 변형 포함

# =========================
# 0) CONFIG (llama 파이프라인과 동등한 정책)
# =========================
PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")

# llama 파이프라인의 관행: high-conf >= 0.90에서 seed 매칭 텍스트만 위키 시드로 채택
CONF_HIGH = float(os.getenv("CONF_HIGH", "0.90"))
# 후보정은 low-conf에만 적용 (원래 파이프라인)
CONF_LOW = float(os.getenv("CONF_LOW", "0.90"))

WIKI_SEARCH_LIMIT = int(os.getenv("WIKI_SEARCH_LIMIT", "8"))      # 위키 시드 최대
WIKI_EXTRACT_CHARS = int(os.getenv("WIKI_EXTRACT_CHARS", "700"))  # 위키 본문 자르기
KB_TOTAL_CHARS = int(os.getenv("KB_TOTAL_CHARS", "2500"))         # 지식베이스 프롬프트 상한

GEN_CONFIG = {
    "temperature": 0.15,
    "top_p": 0.35,
    "top_k": 15,
    "max_output_tokens": 512,
}

BASE = Path(__file__).resolve().parent
PPT_DIR = (BASE / "../ppt").resolve()
PAD_JS_DIR = (BASE / "../pad_js").resolve()
RAG_DIR = (BASE / "../geminirag").resolve()

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY 환경변수가 설정되어 있지 않습니다.")
genai.configure(api_key=API_KEY)

# ---- 후보정 시스템 프롬프트(원래 llama 정책을 그대로 강제) ----
CORRECTION_SYSTEM_PROMPT = (
    "あなたは講義資料のOCR候補修正アシスタントです。\n"
    "提供された知識は『正しい綴りの確認』にのみ使用してください。\n\n"
    "【補正の鉄則】\n"
    "1. OCR原文の『長さと構造』を厳守（語順や改行構造を勝手に整えない）。\n"
    "2. 知識ベースの文章をそのまま出力しない（コピー禁止）。\n"
    "3. 文章が途切れている場合は補完しない（途切れたまま）。\n"
    "4. 確証がない場合は原文をそのまま返す。\n"
    "5. 出力は原則1行（対象テキストのみ）。余計な説明は禁止。"
)

# ---- 위키 요약 시스템 프롬프트(지식베이스 생성용) ----
WIKI_SUMMARY_SYSTEM_PROMPT = (
    "あなたは講義資料の補助知識を作るアシスタントです。\n"
    "与えられたWikipedia抜粋を、OCRの綴り確認に役立つ『短い用語メモ』に要約してください。\n"
    "・長文禁止（2〜4行程度）\n"
    "・定義の要点と、誤認しやすい綴り（漢字/カナ/英字）だけ\n"
    "・講義外の発展説明は禁止\n"
)

# 모델 준비
seed_model = genai.GenerativeModel(model_name=PRIMARY_MODEL, generation_config=GEN_CONFIG)
wiki_sum_model = genai.GenerativeModel(
    model_name=PRIMARY_MODEL,
    system_instruction=WIKI_SUMMARY_SYSTEM_PROMPT,
    generation_config=GEN_CONFIG
)
correct_model = genai.GenerativeModel(
    model_name=PRIMARY_MODEL,
    system_instruction=CORRECTION_SYSTEM_PROMPT,
    generation_config=GEN_CONFIG
)

# =========================
# 1) helpers
# =========================

_WIKI_UA = "ocr-rag-pipeline/llama-policy-gemini/1.0"

def gemini_generate_with_retry(model_obj, prompt: str, *, max_retries: int = 5) -> str:
    delay = 0.8
    last_err = None
    for _ in range(max_retries):
        try:
            res = model_obj.generate_content(prompt)
            return (res.text or "").strip()
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if any(k in msg for k in ["429", "rate", "quota", "503", "timeout", "temporar"]):
                time.sleep(delay)
                delay = min(delay * 2, 8.0)
                continue
            raise
    print(f"[WARN] Gemini failed after retries: {last_err}")
    return ""

def expand_range(rng: str) -> List[str]:
    sep = ":" if ":" in rng else "-"
    parts = rng.split(sep, 1)
    if len(parts) < 2:
        return [rng]
    left, right = parts[0].strip(), parts[1].strip()
    m1 = re.match(r"^(.*?)(\d+)$", left)
    m2 = re.match(r"^(.*?)(\d+)$", right)
    if not (m1 and m2) or m1.group(1) != m2.group(1):
        return [left, right]
    prefix, n1, n2 = m1.group(1), int(m1.group(2)), int(m2.group(2))
    if n1 > n2:
        n1, n2 = n2, n1
    return [f"{prefix}{i}" for i in range(n1, n2 + 1)]

def find_paddle_json(base: str) -> Optional[Path]:
    if not PAD_JS_DIR.exists():
        return None
    candidates = [base]
    m = re.match(r"^(.*?)(\d)$", base)
    if m:
        candidates.append(f"{m.group(1)}0{m.group(2)}")
    for b in candidates:
        for suffix in ["", "_gt", "_pad", "_res"]:
            p = PAD_JS_DIR / f"{b}{suffix}.json"
            if p.exists():
                return p
    return None

def extract_text_from_ppts(ppt_dir: Path) -> str:
    all_text: List[str] = []
    if not ppt_dir.exists():
        return ""
    for p in ppt_dir.glob("*.pptx"):
        try:
            prs = Presentation(p)
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text:
                        all_text.append(shape.text)
        except Exception:
            continue
    return "\n".join(all_text)

def normalize_for_match(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", "", s)
    s = s.lower()
    return s

def get_seed_keywords_from_ppt(context_text: str) -> List[str]:
    """
    llama 파이프라인의 'seed terms' 추출 단계와 동일.
    """
    if not context_text.strip():
        return []
    prompt = (
        "次の講義テキストから重要キーワード（Wikipediaで調べる語）を5〜10個抽出してください。\n"
        "出力はキーワードのみ。カンマ区切り。説明文は禁止。\n\n"
        f"{context_text[:3500]}"
    )
    raw = gemini_generate_with_retry(seed_model, prompt)
    parts = [p.strip() for p in re.split(r"[,\n、]+", raw) if p.strip()]
    out: List[str] = []
    seen = set()
    for p in parts:
        if 2 <= len(p) <= 50 and p not in seen:
            out.append(p)
            seen.add(p)
        if len(out) >= 12:
            break
    return out

def match_seed(ocr_text: str, seeds: List[str]) -> bool:
    """
    llama 파이프라인의 핵심: high-conf 텍스트 중 seed와 일치/부분일치만 채택.
    """
    a = normalize_for_match(ocr_text)
    if not a:
        return False
    for kw in seeds:
        k = normalize_for_match(kw)
        if not k:
            continue
        # 부분일치(서로 포함) 허용
        if k in a or a in k:
            return True
    return False

def select_wiki_seeds_from_paddle(records: List[Dict[str, Any]], seeds: List[str]) -> List[str]:
    """
    llama 파이프라인: PaddleOCR high-conf 텍스트에서 seed 매칭되는 것만 Wikipedia 시드로 확정.
    """
    picked: List[str] = []
    seen = set()

    for rec in records:
        texts = rec.get("rec_texts") or []
        scores = rec.get("rec_scores") or []
        for i, t in enumerate(texts):
            if not t or not str(t).strip():
                continue
            sc = float(scores[i]) if i < len(scores) else 0.0
            if sc >= CONF_HIGH and match_seed(str(t), seeds):
                key = str(t).strip()
                if key not in seen:
                    picked.append(key)
                    seen.add(key)

    return picked

def search_wikipedia_extract(query: str) -> str:
    try:
        r = requests.get(
            "https://ja.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": 1,
                "format": "json",
            },
            headers={"User-Agent": _WIKI_UA},
            timeout=8,
        ).json()

        hits = (((r or {}).get("query") or {}).get("search") or [])
        if not hits:
            return ""

        title = hits[0].get("title")
        if not title:
            return ""

        r2 = requests.get(
            "https://ja.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "extracts",
                "exintro": True,
                "explaintext": True,
                "titles": title,
                "format": "json",
            },
            headers={"User-Agent": _WIKI_UA},
            timeout=8,
        ).json()

        pages = (((r2 or {}).get("query") or {}).get("pages") or {})
        if not pages:
            return ""

        page = pages[next(iter(pages))]
        return (page or {}).get("extract", "") or ""
    except Exception:
        return ""

def summarize_wiki_for_kb(term: str, extract: str) -> str:
    if not extract.strip():
        return ""
    prompt = f"【用語】{term}\n【Wikipedia抜粋】\n{extract[:WIKI_EXTRACT_CHARS]}\n\n【短い用語メモ】"
    return gemini_generate_with_retry(wiki_sum_model, prompt)

def build_kb(wiki_seeds: List[str], debug: bool = False) -> str:
    """
    위키 시드(=Paddle high-conf 기반)로 KB 구성.
    """
    knowledge_chunks: List[str] = []
    total = 0
    for term in wiki_seeds[:WIKI_SEARCH_LIMIT]:
        ext = search_wikipedia_extract(term)
        if not ext:
            continue
        memo = summarize_wiki_for_kb(term, ext)
        if memo:
            chunk = f"【{term}】\n{memo.strip()}"
            if total + len(chunk) + 2 > KB_TOTAL_CHARS:
                break
            knowledge_chunks.append(chunk)
            total += len(chunk) + 2

        time.sleep(0.15)

    kb = "\n\n".join(knowledge_chunks)
    if debug:
        print(f"[DEBUG] KB terms used={len(knowledge_chunks)}, chars={len(kb)}")
    return kb

#-----------------math library------------------#

def normalize_ocr(text: str) -> str:
    # 전각/호환문자 등을 ASCII쪽으로 최대한 정규화
    t = unicodedata.normalize("NFKC", text or "")
    # 그래도 남는 dash류 통합
    t = t.replace("−", "-").replace("‐", "-").replace("-", "-").replace("–", "-").replace("—", "-")
    return t

def is_math_like(text: str) -> bool:
    t = normalize_ocr(text).strip()
    if not t:
        return False

    if re.search(_MATH_OPS, t):
        return True

    # 문자+숫자 붙음 (x5, a2 등)
    if re.search(r"[A-Za-z]\d+", t):
        return True

    # 영문/숫자/기호 비율이 높은 짧은 문자열은 수식으로 간주 -> 영문은 제외
    if len(t) <= 40:
        mathy = sum(1 for ch in t if re.match(r"[0-9=+\-*/^_(){}\[\]\\]", ch))
        if mathy / max(1, len(t)) > 0.55:
            return True

    return False

MATH_CORRECTION_SYSTEM_PROMPT = (
    "あなたは講義資料のOCR補正アシスタントです。\n"
    "【数式のときの特別ルール】\n"
    "・対象が数式の場合、出力は必ず LaTeX の数式として $...$ で囲んで1行で返す。\n"
    "・数式の中でスペース（「 」「　」）は使用禁止。（例：$w - 1$ (不正解)   $w-1$ (正解））"
    "説明文、前置き、箇条書きは禁止。数式のみ。\n"
    "・文字の追加による“意味の補完”は禁止（ただし、OCRの誤読修正・体裁整形は可）。\n"
    "・掛け算は必要に応じて隣接/\\,で表現してよい。\n"
    "・次の整形を優先してよい:\n"
    "  - 文字+数字の連結 (x5) は x_{5} のように下付きへ。\n"
    "  - ベクトル/太字が自然な単文字は \\mathbf{w}, \\mathbf{x} のように太字へ。\n"
    "  - そのほかは、元の構造を保ったまま最小限の修正。\n"
)

math_model = genai.GenerativeModel(
    model_name=PRIMARY_MODEL,
    system_instruction=MATH_CORRECTION_SYSTEM_PROMPT,
    generation_config=GEN_CONFIG
)

def postprocess_math_latex(ocr_text: str, raw_reply: str) -> str:
    """
    LaTeX($...$) 형태면 유사도 비교를 느슨하게 하고,
    '수식 한 줄'만 뽑아 채택.
    """
    if not raw_reply:
        return ocr_text

    lines = [ln.strip() for ln in raw_reply.splitlines() if ln.strip()]
    # $...$ 라인이 있으면 그걸 최우선
    for ln in lines:
        if ln.startswith("$") and ln.endswith("$") and len(ln) >= 3:
            return ln

    # 혹시 \(...\) 로 준 경우도 $...$로 래핑
    for ln in lines:
        if ln.startswith(r"\(") and ln.endswith(r"\)"):
            inner = ln[2:-2].strip()
            if inner:
                return f"${inner}$"

    # 그 외: 원문 유지 (수식 변환 규칙을 안 지킨 응답)
    return ocr_text

def postprocess_llama_policy(ocr_text: str, raw_reply: str) -> str:
    """
    llama 파이프라인의 방침에 맞게:
    - 설명/메타 제거
    - '대상 텍스트 1줄'만 뽑기
    - 길이/구조 크게 변하면 원문 유지
    """
    if not raw_reply:
        return ocr_text
    raw = raw_reply.strip()

    # 메타 줄 제거(원문으로 즉시 되돌리지 않음!)
    meta_patterns = [
        "特に修正すべき箇所が見当たりません",
        "このままの状態で出力させていただきます",
        "修正すべき点はありません",
        "そのまま出力します",
        "修正結果は次のとおりです",
        "を修正すると以下になります",
        "以下になります",
        "修正しました",
        "回答",
        "理由",
    ]

    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    cleaned: List[str] = []
    for ln in lines:
        if any(pat in ln for pat in meta_patterns):
            continue
        cleaned.append(ln)

    if not cleaned:
        return ocr_text

    # 후보 중 원문과 가장 유사한 1줄 선택
    best = None
    best_sim = -1.0
    for ln in cleaned:
        tmp = ln.lstrip("#*-・> 　").strip().strip("『』「」\"'（）()")
        if not tmp:
            continue
        # 지나치게 긴 답은 배제(“추가 설명” 차단)
        if len(tmp) > max(20, int(len(ocr_text) * 2.2)):
            continue
        sim = difflib.SequenceMatcher(None, ocr_text, tmp).ratio()
        if sim > best_sim:
            best_sim = sim
            best = tmp

    if not best:
        return ocr_text

    # 너무 동떨어지면 원문 유지(하지만 짧은 텍스트는 sim이 낮게 나올 수 있어 완화)
    if len(ocr_text) <= 12:
        if best_sim < 0.15:
            return ocr_text
    else:
        if best_sim < 0.25:
            return ocr_text

    return best

def should_force_correct(text: str) -> bool:
    """
    (선택) score가 높아도 깨진 문자열/이상 패턴이면 후보정 대상으로 삼고 싶을 때 사용.
    llama 파이프라인에는 없었지만, 실전에서 고신뢰 오탐이 많아 안전하게 옵션으로 둠.
    """
    if not text:
        return False
    t = text.strip()
    if len(t) <= 1:
        return False
    # 깨진 문자/연속 기호/이상 공백 등
    if re.search(r"[�□■]", t):
        return True
    if re.search(r"[A-Za-z]{5,}\d{2,}", t):  # 이상한 영숫자 덩어리
        return True
    if re.search(r"_{2,}|={3,}|\*{3,}", t):
        return True
    if re.search(r"\s{3,}", t):
        return True
    return False

# =========================
# 1.5) EDIT-DISTANCE "수정 게이트"
# =========================
# 목적: 과교정(불필요한 재작성) 방지 -> WER/CER 악화 방지
GATE_MAX_EDIT_RATIO_TEXT = float(os.getenv("GATE_MAX_EDIT_RATIO_TEXT", "0.28"))
GATE_MIN_KEEP_SIM_TEXT   = float(os.getenv("GATE_MIN_KEEP_SIM_TEXT", "0.25"))

# 수식은 LaTeX로 크게 변하는 게 정상이라 text보다 관대하게, 그래도 폭주 방지용 상한을 둠
GATE_MAX_EDIT_RATIO_MATH = float(os.getenv("GATE_MAX_EDIT_RATIO_MATH", "0.80"))
GATE_MIN_KEEP_SIM_MATH   = float(os.getenv("GATE_MIN_KEEP_SIM_MATH", "0.08"))


def _levenshtein_distance(a: str, b: str) -> int:
    """빠르고 단순한 DP (len(a)*len(b) 비용)"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    # 짧은 쪽을 columns로
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]


def _edit_ratio(a: str, b: str) -> float:
    denom = max(1, max(len(a), len(b)))
    return _levenshtein_distance(a, b) / denom


def apply_edit_gate(
    ocr_text: str,
    revised: str,
    *,
    is_math: bool,
) -> Tuple[str, bool, Dict[str, float]]:
    """
    수정 게이트:
    - revised가 너무 많이 바뀌었으면 원문 유지
    - 유사도가 너무 낮아도 원문 유지
    반환: (최종텍스트, keep_revised?, 진단지표)
    """
    o = ocr_text or ""
    r = revised or ""

    # 공백만 다르거나 빈 문자열이면 원문 유지
    if not r.strip():
        return o, False, {"sim": 0.0, "edit_ratio": 1.0}

    sim = difflib.SequenceMatcher(None, o, r).ratio()
    er  = _edit_ratio(o, r)

    if is_math:
        # 수식: LaTeX 래핑/하첨자화로 편집비율이 커질 수 있으니 관대하게
        if er > GATE_MAX_EDIT_RATIO_MATH or sim < GATE_MIN_KEEP_SIM_MATH:
            return o, False, {"sim": sim, "edit_ratio": er}
        return r, True, {"sim": sim, "edit_ratio": er}

    # 텍스트: 과교정 방지용으로 더 엄격
    # 아주 짧은 문자열은 sim이 흔들리므로 edit_ratio 중심으로 판단
    if len(o.strip()) <= 8:
        if er > (GATE_MAX_EDIT_RATIO_TEXT * 1.25):
            return o, False, {"sim": sim, "edit_ratio": er}
        return r, True, {"sim": sim, "edit_ratio": er}

    if er > GATE_MAX_EDIT_RATIO_TEXT or sim < GATE_MIN_KEEP_SIM_TEXT:
        return o, False, {"sim": sim, "edit_ratio": er}
    return r, True, {"sim": sim, "edit_ratio": er}


# =========================
# 2) main
# =========================
def main():
    global GATE_MAX_EDIT_RATIO_TEXT, GATE_MIN_KEEP_SIM_TEXT, GATE_MAX_EDIT_RATIO_MATH, GATE_MIN_KEEP_SIM_MATH
    
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("-n", "--name")
    ap.add_argument("-l", "--list")
    ap.add_argument("-r", "--range")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--force_heuristic", action="store_true")  # 고신뢰 오탐도 일부 보정
    # 게이트 파라미터는 env로도 가능하지만 CLI로도 편하게 조절
    ap.add_argument("--gate_text_edit", type=float, default=GATE_MAX_EDIT_RATIO_TEXT)
    ap.add_argument("--gate_text_sim", type=float, default=GATE_MIN_KEEP_SIM_TEXT)
    ap.add_argument("--gate_math_edit", type=float, default=GATE_MAX_EDIT_RATIO_MATH)
    ap.add_argument("--gate_math_sim", type=float, default=GATE_MIN_KEEP_SIM_MATH)
    args, _ = ap.parse_known_args()

    # CLI 값이 들어오면 전역 게이트 설정 업데이트
    GATE_MAX_EDIT_RATIO_TEXT = float(args.gate_text_edit)
    GATE_MIN_KEEP_SIM_TEXT   = float(args.gate_text_sim)
    GATE_MAX_EDIT_RATIO_MATH = float(args.gate_math_edit)
    GATE_MIN_KEEP_SIM_MATH   = float(args.gate_math_sim)

    # parse_names()가 별도 argparse를 쓰면 충돌할 수 있어 간단히 재구현
    bases: List[str] = []
    if args.range:
        bases.extend(expand_range(args.range))
    if args.list:
        bases.extend([os.path.splitext(os.path.basename(s.strip()))[0]
                      for s in args.list.split(",") if s.strip()])
    if args.name:
        bases.append(os.path.splitext(os.path.basename(args.name.strip()))[0])
    if not bases:
        s = input("입력: ").strip()
        bases = expand_range(s) if (":" in s or "-" in s) else [os.path.splitext(os.path.basename(s))[0]]
    bases = sorted(list(set(bases)))

    raw_ppt_text = extract_text_from_ppts(PPT_DIR)
    lecture_prior = raw_ppt_text[:1200]  # 강의 컨텍스트 프리어

    # 1) seed keywords (LLM)
    seed_keywords = get_seed_keywords_from_ppt(raw_ppt_text)
    if args.debug:
        print(f"[DEBUG] seed_keywords({len(seed_keywords)}): {seed_keywords}")

    RAG_DIR.mkdir(parents=True, exist_ok=True)

    for base in bases:
        json_path = find_paddle_json(base)
        if not json_path:
            print(f"[WARN] paddle json not found: {base}")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        records = data if isinstance(data, list) else [data]

        # 2) llama 파이프라인 핵심: high-conf 중 seed 매칭 텍스트만 wiki 시드로 채택
        wiki_seeds = select_wiki_seeds_from_paddle(records, seed_keywords)
        if args.debug:
            print(f"[DEBUG] wiki_seeds_from_paddle({len(wiki_seeds)}): {wiki_seeds[:20]}")

        # 3) wiki -> 요약 -> KB
        kb_text = build_kb(wiki_seeds, debug=args.debug)

        # 통계
        total_cnt = 0
        low_cnt = 0
        forced_cnt = 0
        changed_cnt = 0
        empty_reply_cnt = 0

        # 게이트 통계 (신규)
        gated_reject_cnt = 0
        gated_accept_cnt = 0

        rag_items: List[Dict[str, Any]] = []

        for rec_idx, rec in enumerate(records):
            texts = rec.get("rec_texts") or []
            scores = rec.get("rec_scores") or []
            boxes = rec.get("rec_boxes") or rec.get("rec_polys") or rec.get("dt_polys") or []

            for i, ocr_text in enumerate(texts):
                total_cnt += 1
                ocr_text = (ocr_text or "")
                score = float(scores[i]) if i < len(scores) else 0.0

                math_like = is_math_like(ocr_text)

                do_correct = False
                use_math = False

                if score < CONF_LOW and ocr_text.strip():
                    do_correct = True
                    low_cnt += 1
                if math_like and ocr_text.strip():
                    do_correct = True
                    use_math = True
                elif args.force_heuristic and should_force_correct(ocr_text):
                    do_correct = True
                    forced_cnt += 1

                revised = ocr_text
                gate_info: Dict[str, float] = {}

                if do_correct:
                    if use_math:
                        prompt = (
                            f"【講義コンテキスト】\n{lecture_prior}\n\n"
                            f"【知識（綴り確認用）】\n{kb_text}\n\n"
                            f"【対象（数式）】\n{ocr_text}\n\n"
                            "※出力は必ず $...$ で囲んだLaTeX数式のみ（1行）。説明禁止。"
                        )
                        raw_reply = gemini_generate_with_retry(math_model, prompt)
                        if not raw_reply.strip():
                            empty_reply_cnt += 1
                        candidate = postprocess_math_latex(ocr_text, raw_reply)

                        # ---- 수정 게이트 적용 ----
                        final_text, accepted, gate_info = apply_edit_gate(ocr_text, candidate, is_math=True)
                        if accepted:
                            revised = final_text
                            gated_accept_cnt += 1
                        else:
                            revised = ocr_text
                            gated_reject_cnt += 1

                    else:
                        prompt = (
                            f"【講義コンテキスト】\n{lecture_prior}\n\n"
                            f"【知識（綴り確認用）】\n{kb_text}\n\n"
                            f"【対象】\n{ocr_text}\n\n"
                            "※出力は『対象』の修正版のみ（1行）。説明は禁止。"
                        )
                        raw_reply = gemini_generate_with_retry(correct_model, prompt)
                        if not raw_reply.strip():
                            empty_reply_cnt += 1
                        candidate = postprocess_llama_policy(ocr_text, raw_reply)

                        # ---- 수정 게이트 적용 ----
                        final_text, accepted, gate_info = apply_edit_gate(ocr_text, candidate, is_math=False)
                        if accepted:
                            revised = final_text
                            gated_accept_cnt += 1
                        else:
                            revised = ocr_text
                            gated_reject_cnt += 1

                if revised != ocr_text:
                    changed_cnt += 1

                rag_items.append({
                    "id": f"{base}_{rec_idx}_{i}",
                    "bbox": boxes[i] if i < len(boxes) else None,
                    "ocr_text": ocr_text,
                    "revised_text": revised,
                    "confidence": score,
                    "math_like": bool(math_like),
                    # 게이트 진단(디버깅/분석용)
                    "gate": gate_info if gate_info else None,
                })

                time.sleep(0.15)  # rate limit 완화

        out_path = RAG_DIR / f"{base}_geminirag.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "meta": {
                    "model": PRIMARY_MODEL,
                    "conf_high_for_wiki_seed": CONF_HIGH,
                    "conf_low_for_correction": CONF_LOW,
                    "wiki_search_limit": WIKI_SEARCH_LIMIT,
                    "kb_total_chars": KB_TOTAL_CHARS,
                    "force_heuristic": bool(args.force_heuristic),
                    "seed_keywords": seed_keywords,
                    "wiki_seeds": wiki_seeds[:WIKI_SEARCH_LIMIT],
                    "edit_gate": {
                        "text_max_edit_ratio": GATE_MAX_EDIT_RATIO_TEXT,
                        "text_min_keep_sim": GATE_MIN_KEEP_SIM_TEXT,
                        "math_max_edit_ratio": GATE_MAX_EDIT_RATIO_MATH,
                        "math_min_keep_sim": GATE_MIN_KEEP_SIM_MATH,
                    }
                },
                "stats": {
                    "total": total_cnt,
                    "low_conf_corrected_candidates": low_cnt,
                    "forced_candidates": forced_cnt,
                    "changed": changed_cnt,
                    "empty_gemini_reply": empty_reply_cnt,
                    "gate_accept": gated_accept_cnt,
                    "gate_reject": gated_reject_cnt,
                },
                "items": rag_items
            }, f, indent=2, ensure_ascii=False)

        print(f"✅ {base} 완료 -> {out_path}")
        print(
            f"   [STAT] total={total_cnt}, low={low_cnt}, forced={forced_cnt}, "
            f"changed={changed_cnt}, empty_reply={empty_reply_cnt}, "
            f"gate_accept={gated_accept_cnt}, gate_reject={gated_reject_cnt}"
        )

if __name__ == "__main__":
    main()

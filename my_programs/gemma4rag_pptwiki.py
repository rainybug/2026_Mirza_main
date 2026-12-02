# -*- coding: utf-8 -*-
from __future__ import annotations  # (안전장치) Py3.9 이하에서 타입힌트 평가 방지

import os
import json
import re
import argparse
import time
from pathlib import Path
import difflib
from typing import Optional, List

import requests
from pptx import Presentation
import google.generativeai as genai

# ========= 0) 설정 =========
PRIMARY_MODEL = "gemini-2.5-flash"
CONF_THRESH = 0.90
WIKI_SEARCH_LIMIT = 5

GEN_CONFIG = {
    "temperature": 0.15,
    "top_p": 0.3,
    "top_k": 15,
    "max_output_tokens": 1024,
}

BASE = Path(__file__).resolve().parent
PPT_DIR = (BASE / "../ppt").resolve()
PAD_JS_DIR = (BASE / "../pad_js").resolve()
RAG_DIR = (BASE / "../rag").resolve()

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY 환경변수가 설정되어 있지 않습니다.")
genai.configure(api_key=API_KEY)

CORRECTION_SYSTEM_PROMPT = (
    "あなたは講義資料のOCR補正アシスタントです。提供された知識は『正しい綴りを確認するためだけ』に使用してください。\n\n"
    "【補正の鉄則】\n"
    "1. OCR原文の『長さと構造』を厳守してください。定義文や解説の追加は厳禁です。\n"
    "2. 知識ベースの文章をそのまま出力しないでください。不自然な誤字（例：てるい）のみを差し替えてください。\n"
    "3. 文章が途切れている場合は、補完せず途切れたまま出力してください。\n"
    "4. 修正不要、または確証がない場合は元の文字列をそのまま出力してください。"
)

# seed 추출용 (시스템프롬프트는 굳이 필요 없어서 기본 모델)
model = genai.GenerativeModel(
    model_name=PRIMARY_MODEL,
    generation_config=GEN_CONFIG,
)

# 보정용 (system_instruction 적용)
correct_model = genai.GenerativeModel(
    model_name=PRIMARY_MODEL,
    system_instruction=CORRECTION_SYSTEM_PROMPT,
    generation_config=GEN_CONFIG,
)

# ========= 1) 유틸리티 함수 =========

def gemini_generate_with_retry(model_obj, prompt: str, *, max_retries: int = 5) -> str:
    """
    공용 서버에서 429/503 같은 일시 오류가 자주 나므로 재시도 로직을 둠.
    """
    delay = 0.8
    last_err = None
    for attempt in range(max_retries):
        try:
            res = model_obj.generate_content(prompt)
            return (res.text or "").strip()
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            # 대충이라도 rate limit / temporary 계열만 재시도
            if ("429" in msg) or ("rate" in msg) or ("quota" in msg) or ("503" in msg) or ("timeout" in msg):
                time.sleep(delay)
                delay = min(delay * 2, 8.0)
                continue
            # 그 외는 즉시 실패
            raise
    # 다 재시도 실패
    print(f"[WARN] Gemini failed after retries: {last_err}")
    return ""

def postprocess_gemini_output(ocr_text: str, raw_reply: str) -> str:
    if not raw_reply:
        return ocr_text
    raw = raw_reply.strip()

    meta_patterns = [
        "特に修正すべき箇所が見当たりません",
        "このままの状態で出力させていただきます",
        "修正すべき点はありません",
        "そのまま出力します",
        "修正結果は次のとおりです",
        "を修正すると以下になります",
    ]

    # ✅ 1) 줄 단위로 쪼갠 뒤, 메타 문구가 들어간 줄만 제거
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    cleaned = []
    for ln in lines:
        if any(pat in ln for pat in meta_patterns):
            continue
        cleaned.append(ln)

    # 메타 줄만 있었으면 원문 반환
    if not cleaned:
        return ocr_text

    # ✅ 2) 후보 줄들 중에서 원문과 "너무" 길이 차이 나는 건 제외하고 가장 유사한 줄 선택
    best_line = None
    best_sim = -1.0
    for ln in cleaned:
        tmp = ln.lstrip("#*-・> 　").strip().strip("『』「」\"'（）()")
        if not tmp:
            continue
        if len(tmp) > max(20, int(len(ocr_text) * 3.0)):  # 짧은 텍스트 보호
            continue

        sim = difflib.SequenceMatcher(None, ocr_text, tmp).ratio()
        if sim > best_sim:
            best_sim = sim
            best_line = tmp

    if not best_line:
        return ocr_text

    # ✅ 3) 너무 동떨어진 결과만 컷
    if best_sim < 0.2:   # 짧은 텍스트에서 0.3은 너무 빡빡한 경우가 많음
        return ocr_text

    return best_line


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

def parse_names() -> List[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--name")
    ap.add_argument("-l", "--list")
    ap.add_argument("-r", "--range")
    args = ap.parse_args()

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

    return sorted(list(set(bases)))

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

def get_seed_keywords(context_text: str) -> List[str]:
    if not context_text.strip():
        return []

    prompt = (
        "次の講義テキストから、Wikipediaで調べるのに適した重要キーワードを5〜10個抽出してください。\n"
        "出力はキーワードのみをカンマ区切りで。説明文は禁止。\n\n"
        f"{context_text[:3000]}"
    )
    raw = gemini_generate_with_retry(model, prompt)
    # , / 、 / 改行 などを全部許す
    parts = [p.strip() for p in re.split(r"[,\n、]+", raw) if p.strip()]
    # 短すぎ/長すぎ除外(雑に)
    parts = [p for p in parts if 2 <= len(p) <= 40]
    # dedup + 상한
    out: List[str] = []
    seen = set()
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
        if len(out) >= 10:
            break
    return out

_WIKI_UA = "ocr-rag-pipeline/1.0 (contact: local)"

def search_wikipedia(query: str) -> str:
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

# ========= 3) 실행 로직 =========

def main():
    bases = parse_names()

    raw_ppt_text = extract_text_from_ppts(PPT_DIR)
    lecture_prior = raw_ppt_text[:1000]  # 프롬프트 길이 관리

    seeds = get_seed_keywords(raw_ppt_text)

    knowledge_list: List[str] = []
    for kw in seeds[:WIKI_SEARCH_LIMIT]:
        wiki_text = search_wikipedia(kw)
        if wiki_text:
            knowledge_list.append(f"【{kw}】: {wiki_text[:500]}")
    combined_knowledge = "\n".join(knowledge_list)

    RAG_DIR.mkdir(parents=True, exist_ok=True)

    for base in bases:
        json_path = find_paddle_json(base)
        if not json_path:
            print(f"[WARN] paddle json not found for: {base}")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        records = data if isinstance(data, list) else [data]

        rag_items = []
        for rec_idx, rec in enumerate(records):
            texts = rec.get("rec_texts") or []
            scores = rec.get("rec_scores") or []
            boxes = rec.get("rec_boxes") or rec.get("rec_polys") or rec.get("dt_polys") or []

            for i, ocr_text in enumerate(texts):
                ocr_text = ocr_text or ""
                score = float(scores[i]) if i < len(scores) else 0.0

                revised = ocr_text
                if score < CONF_THRESH and ocr_text.strip():
                    prompt = (
                        f"【講義コンテキスト】\n{lecture_prior}\n\n"
                        f"【知識】\n{combined_knowledge}\n\n"
                        f"【対象】\n{ocr_text}"
                    )
                    raw_reply = gemini_generate_with_retry(correct_model, prompt)
                    if not raw_reply:
                        print("[WARN] empty gemini reply")
                    revised = postprocess_gemini_output(ocr_text, raw_reply)

                rag_items.append({
                    "id": f"{base}_{rec_idx}_{i}",
                    "bbox": boxes[i] if i < len(boxes) else None,
                    "ocr_text": ocr_text,
                    "revised_text": revised,
                    "confidence": score,
                })

                # 너무 빡빡하면 429 빈발
                time.sleep(0.2)

        out_path = RAG_DIR / f"{base}_geminirag_pptwiki.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"items": rag_items}, f, indent=2, ensure_ascii=False)

        print(f"✅ {base} 완료 -> {out_path}")

if __name__ == "__main__":
    main()

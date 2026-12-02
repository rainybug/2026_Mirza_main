# -*- coding: utf-8 -*-
import os
import json
import re
import argparse
from pathlib import Path

import requests
from bs4 import BeautifulSoup
import google.generativeai as genai

# ========= 0) 설정 =========

# 모델 설정: 'gemini-1.5-flash' 혹은 'gemma-2-9b-it' 사용 가능
PRIMARY_MODEL = "gemini-2.5-flash" 
CONF_THRESH = 0.90
WIKI_MAX_CHARS = 8000
WIKI_SUMMARY_TARGET = 2000

BASE = Path(__file__).resolve().parent
PAD_JS_DIR = (BASE / "../pad_js").resolve()
RAG_DIR = (BASE / "../rag").resolve()
WIKI_URL = "https://ja.wikipedia.org/wiki/パターン認識"

# API 키 설정
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

# 시스템 명령(System Instruction) 정의
SYSTEM_INSTRUCTION = (
    "あなたは日本語のOCR補正アシスタントです。"
    "与えられたOCRテキストとメタ情報を元に、誤認識と思われる箇所のみを修正してください。"
    "根拠のない内容追加は行わないでください。\n\n"
    "【出力仕様】\n"
    "- 修正された語句・文のみを1行で出力すること。\n"
    "- 説明や前置き、タグ、記号(例: *, 「修正:」など)は一切付けないこと。\n"
    "- 変更が不要な場合は元のOCR文字列をそのまま出力すること。"
)

# 모델 초기화 (최신 방식: system_instruction 직접 주입)
model = genai.GenerativeModel(
    model_name=PRIMARY_MODEL,
    system_instruction=SYSTEM_INSTRUCTION
)

# 생성 설정
gen_config = {
    "temperature": 0.2,
    "top_p": 0.95,
    "max_output_tokens": 1024,
}

# ========= 1) 유틸리티 함수 (이전과 동일) =========

def _common_prefix_and_nums(a, b):
    m1 = re.match(r"^(.*?)(\d+)$", a)
    m2 = re.match(r"^(.*?)(\d+)$", b)
    if not (m1 and m2) or m1.group(1) != m2.group(1):
        raise ValueError("범위 지정은 같은 접두어여야 합니다. 예: test1:test20")
    prefix = m1.group(1)
    n1, n2 = int(m1.group(2)), int(m2.group(2))
    width = max(len(m1.group(2)), len(m2.group(2)))
    if n1 > n2: n1, n2 = n2, n1
    return prefix, n1, n2, width

def expand_range(rng: str):
    sep = ":" if ":" in rng else "-"
    left, right = rng.split(sep, 1)
    prefix, n1, n2, width = _common_prefix_and_nums(left.strip(), right.strip())
    return [f"{prefix}{str(i).zfill(width)}" for i in range(n1, n2 + 1)]

def parse_names():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--name",  help="단일 베이스명")
    ap.add_argument("-l", "--list",  help="쉼표 리스트")
    ap.add_argument("-r", "--range", help="범위")
    args = ap.parse_args()
    bases = []
    if args.range: bases.extend(expand_range(args.range))
    if args.list: bases.extend([os.path.splitext(os.path.basename(s.strip()))[0] for s in args.list.split(",") if s.strip()])
    if args.name: bases.append(os.path.splitext(os.path.basename(args.name.strip()))[0])
    if not bases:
        s = input("베이스명 또는 범위 입력: ").strip()
        if ":" in s or "-" in s: bases = expand_range(s)
        else: bases = [os.path.splitext(os.path.basename(s))[0]]
    def _key(b):
        m = re.match(r"^(.*?)(\d+)$", b)
        return (m.group(1), int(m.group(2))) if m else (b, 0)
    return sorted(set(bases), key=_key)

# ========= 2) 데이터 로드 (이전과 동일) =========

def find_paddle_json(base: str) -> Path | None:
    if not PAD_JS_DIR.exists(): return None
    for suffix in ["", "_gt", "_pad", "_res"]:
        p = PAD_JS_DIR / f"{base}{suffix}.json"
        if p.exists(): return p
    return None

def load_paddle_records(p: Path) -> list[dict]:
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]

# ========= 3) Wikipedia & 요약 (최신 SDK 반영) =========

def fetch_wiki_text(url: str, max_chars: int = 6000) -> str:
    headers = {"User-Agent": "RAG-Helper/1.0"}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    content = soup.select_one("#mw-content-text")
    text = content.get_text(separator="\n") if content else soup.get_text("\n")
    return re.sub(r"\n{2,}", "\n\n", text).strip()[:max_chars]

def summarize_if_long(text: str, target_len: int = 2000) -> str:
    if len(text) <= target_len:
        return text
    prompt = (
        f"以下のWikipedia本文を重要点中心に**日本語のMarkdown**で要約してください。\n"
        f"専門用語・式は保持し、箇条書き主体でまとめてください。\n\n[本文]\n{text}"
    )
    # 최신 호출 방식
    response = model.generate_content(prompt, generation_config=gen_config)
    return response.text.strip()

# 위키 캐싱
try:
    wiki_full = fetch_wiki_text(WIKI_URL, max_chars=WIKI_MAX_CHARS)
    WIKI_CONTEXT = summarize_if_long(wiki_full, target_len=WIKI_SUMMARY_TARGET)
except Exception as e:
    print(f"[warn] Wikipedia取得失敗: {e}")
    WIKI_CONTEXT = ""

# ========= 4) 보정 함수 (최신 SDK 반영) =========

def gemini_correct_text(ocr_text: str, score: float | None, bbox: list | None, wiki_context: str) -> str:
    user_prompt = f"""
[Wikipedia概要]
{wiki_context}

[OCR文字列]
{ocr_text}

[メタ情報]
信頼度: {f'{score:.3f}' if score is not None else 'N/A'}
BBOX: {bbox if bbox else 'N/A'}
"""
    # 최신 호출 방식: 명시적으로 content 구조를 전달할 수도 있으나 간단한 텍스트는 바로 전달 가능
    response = model.generate_content(
        user_prompt,
        generation_config=gen_config
    )
    return response.text.strip()

# ========= 5) 실행 로직 =========

def process_one_base(base_name: str):
    json_path = find_paddle_json(base_name)
    if not json_path:
        print(f"⚠️ JSON 없음: {base_name}")
        return

    records = load_paddle_records(json_path)
    rag_items = []

    for rec_idx, rec in enumerate(records):
        texts = rec.get("rec_texts") or []
        scores = rec.get("rec_scores") or []
        boxes = rec.get("rec_boxes") or rec.get("rec_polys") or rec.get("dt_polys") or []

        for i, text in enumerate(texts):
            ocr_text = (text or "").strip()
            if not ocr_text: continue

            score = float(scores[i]) if i < len(scores) else None
            bbox = boxes[i] if i < len(boxes) else None

            if score is not None and score >= CONF_THRESH:
                revised_text = ocr_text
            else:
                try:
                    revised_text = gemini_correct_text(ocr_text, score, bbox, WIKI_CONTEXT)
                except Exception as e:
                    print(f"[warn] {base_name} 보정 실패: {e}")
                    revised_text = ocr_text

            rag_items.append({
                "id": f"{base_name}_{rec_idx}_{i}",
                "bbox": bbox,
                "ocr_text": ocr_text,
                "revised_text": revised_text,
                "confidence": score,
                "type": "text"
            })

    out_path = RAG_DIR / f"{base_name}_geminirag_human.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"items": rag_items}, f, indent=2, ensure_ascii=False)
    print(f"✅ {base_name} 처리 완료 -> {out_path.name}")

def main():
    bases = parse_names()
    print(f"🚀 총 {len(bases)}개 파일 처리를 시작합니다.")
    for b in bases:
        process_one_base(b)
    print("✨ 모든 작업이 완료되었습니다.")

if __name__ == "__main__":
    main()
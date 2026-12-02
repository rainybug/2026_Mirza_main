# -*- coding: utf-8 -*-
"""
paddle_gpt_postcorrection.py

- paddleOCR의 JSON 결과에서
    rec_texts, rec_scores, rec_boxes(또는 rec_polys/dt_polys)
  를 읽어와서,
- Wikipedia 요약(Markdown) 컨텍스트와 함께 GPT에 전달해
  '텍스트+지식만으로' 보정하는 스크립트.

입력:  ../pad_js/*.json   (paddleOCR save_to_json 결과라고 가정)
출력:  ../gptrag/{base}_gptrag.json
CLI:
  python paddle_gpt_postcorrection.py -n test19
  python paddle_gpt_postcorrection.py -r test1:test20
  python paddle_gpt_postcorrection.py -l test1,test3,test5
"""

import os
import json
import re
import argparse
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from openai import OpenAI


# ========= 0) 설정 =========

PRIMARY_MODEL = "gpt-4o"       # 텍스트-only 사용
CONF_THRESH = 0.90             # rec_scores(0~1) 기준 신뢰도 임계
WIKI_MAX_CHARS = 8000
WIKI_SUMMARY_TARGET = 2000

BASE = Path(__file__).resolve().parent

# paddleOCR JSON 디렉토리 (필요하면 경로만 바꾸면 됨)
PAD_JS_DIR = (BASE / "../pad_js").resolve()

# 결과 JSON 디렉토리
RAG_DIR = (BASE / "../gptrag").resolve()

# 예시: 패턴認識 위키 (적당히 바꿔서 사용 가능)
WIKI_URL = "https://ja.wikipedia.org/wiki/パターン認識"

# OPENAI_API_KEY는 환경변수로 설정되어 있다고 가정
client = OpenAI()


# ========= 1) 베이스명 파서 (이전 스크립트 재사용 스타일) =========

def _common_prefix_and_nums(a, b):
    m1 = re.match(r"^(.*?)(\d+)$", a)
    m2 = re.match(r"^(.*?)(\d+)$", b)
    if not (m1 and m2) or m1.group(1) != m2.group(1):
        raise ValueError("범위 지정은 같은 접두어여야 합니다. 예: test1:test20")
    prefix = m1.group(1)
    n1, n2 = int(m1.group(2)), int(m2.group(2))
    width = max(len(m1.group(2)), len(m2.group(2)))
    if n1 > n2:
        n1, n2 = n2, n1
    return prefix, n1, n2, width


def expand_range(rng: str):
    """'test1:test20' 또는 'test1-test20' → ['test1', 'test2', ..., 'test20']"""
    sep = ":" if ":" in rng else "-"
    left, right = rng.split(sep, 1)
    prefix, n1, n2, width = _common_prefix_and_nums(left.strip(), right.strip())
    return [f"{prefix}{i}" for i in range(n1, n2 + 1)]


def parse_names():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--name",  help="단일 베이스명 (예: test7)")
    ap.add_argument("-l", "--list",  help="쉼표 리스트 (예: test1,test5,test12)")
    ap.add_argument("-r", "--range", help="범위 (예: test1:test20 또는 test1-test20)")
    args = ap.parse_args()

    bases = []
    if args.range:
        bases.extend(expand_range(args.range))
    if args.list:
        bases.extend([
            os.path.splitext(os.path.basename(s.strip()))[0]
            for s in args.list.split(",") if s.strip()
        ])
    if args.name:
        bases.append(os.path.splitext(os.path.basename(args.name.strip()))[0])

    if not bases:
        s = input("베이스명(예: test3) 또는 범위(예: test1:test20) 입력: ").strip()
        if ":" in s or "-" in s:
            bases = expand_range(s)
        else:
            bases = [os.path.splitext(os.path.basename(s))[0]]

    # 중복 제거 & 숫자 정렬
    def _key(b):
        m = re.match(r"^(.*?)(\d+)$", b)
        return (m.group(1), int(m.group(2))) if m else (b, 0)
    bases = sorted(set(bases), key=_key)
    return bases


# ========= 2) paddleOCR JSON 찾기 / 파싱 =========

def find_paddle_json(base: str) -> Path | None:
    """
    ../pad_js 아래에서 'base'에 해당하는 paddleOCR JSON을 찾는다.

    우선순위:
      1) base.json
      2) base_gt.json
      3) 그 외에는 stem이 base로 시작하되,
         base 뒤가 숫자가 아닌 경우만 허용 (test1 vs test10 구분)
    """
    if not PAD_JS_DIR.exists():
        return None

    # 1) 가장 엄격한 매칭: 정확한 파일명
    exact_candidates = [
        PAD_JS_DIR / f"{base}.json",
        PAD_JS_DIR / f"{base}_gt.json",
        PAD_JS_DIR / f"{base}_pad.json",
        PAD_JS_DIR / f"{base}_paddle.json",
    ]
    for p in exact_candidates:
        if p.exists():
            return p

    # 2) fallback: base로 시작하지만, base 뒤에 바로 숫자가 오는 이름은 제외
    #   (예: base='test1' → 'test10.json' 은 제외)
    loose_candidates = []
    for p in PAD_JS_DIR.glob(f"{base}*.json"):
        stem = p.stem  # 'test1', 'test1_gt', 'test10_gt' 등
        if stem == base:
            loose_candidates.append(p)
        elif stem.startswith(base):
            # base 다음 글자가 존재하고 숫자가 아니면 허용
            ch = stem[len(base):len(base)+1]
            if ch and not ch[0].isdigit():
                loose_candidates.append(p)

    if not loose_candidates:
        return None

    # 이름 짧은 순, 사전순으로 안정적으로 하나 선택
    loose_candidates = sorted(loose_candidates, key=lambda p: (len(p.stem), p.stem))
    return loose_candidates[0]


def load_paddle_records(p: Path) -> list[dict]:
    """
    paddleOCR JSON 로드.
    예시 구조:
      [
        {
          "input_path": "...test19.jpg",
          "rec_texts": [...],
          "rec_scores": [...],
          "rec_boxes": [[x1,y1,x2,y2], ...],
          ...
        }
      ]
    또는 dict 하나일 수도 있어 dict -> list로 감싸서 통일.
    """
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    elif isinstance(data, dict):
        return [data]
    else:
        raise ValueError(f"예상치 못한 JSON 구조: {type(data)} in {p}")


# ========= 3) Wikipedia 텍스트 가져오기 & 요약 =========

def fetch_wiki_text(url: str, max_chars: int = 6000) -> str:
    headers = {"User-Agent": "RAG-Helper/1.0"}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(r.text, "html.parser")
    content = soup.select_one("#mw-content-text")
    text = content.get_text(separator="\n") if content else soup.get_text("\n")
    text = re.sub(r"\n{2,}", "\n\n", text).strip()
    return text[:max_chars]


def summarize_if_long(text: str, target_len: int = 2000) -> str:
    if len(text) <= target_len:
        return text
    prompt = (
        "以下のWikipedia本文を重要点中心に**日本語のMarkdown**で要約してください。"
        "専門用語・式は保持し、冗長さを減らして箇条書き主体でまとめてください。\n\n"
        "[本文]\n" + text
    )
    r = client.chat.completions.create(
        model=PRIMARY_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return r.choices[0].message.content.strip()


# 스크립트 시작 시 1회만 Wiki 요약을 만들어 캐싱
try:
    wiki_full = fetch_wiki_text(WIKI_URL, max_chars=WIKI_MAX_CHARS)
    WIKI_CONTEXT = summarize_if_long(wiki_full, target_len=WIKI_SUMMARY_TARGET)
except Exception as e:
    print(f"[warn] Wikipedia取得失敗: {e}")
    WIKI_CONTEXT = ""


# ========= 4) GPT 보정 함수 (이미지 X, 텍스트+메타만) =========

def gpt_correct_text(ocr_text: str,
                     score: float | None,
                     bbox: list[int] | list[float] | None,
                     wiki_context: str) -> str:
    """
    - OCR 텍스트, 신뢰도, bbox, Wikipedia 요약만 가지고 보정.
    - 출력: '수정된 텍스트 한 줄' (또는 수정 불필요 시 원문 그대로)
    """

    meta_lines = []
    if score is not None:
        meta_lines.append(f"信頼度スコア (0~1): {score:.3f}")
    if bbox is not None:
        meta_lines.append(f"バウンディングボックス [x1,y1,x2,y2 or poly]: {bbox}")
    meta_str = "\n".join(meta_lines)

    user_content = (
        "次のOCR結果について、誤認識と思われる箇所のみを修正してください。\n"
        "コンテキストとして、講義に関連するWikipediaの概要も与えます。\n\n"
        "[OCR文字列]\n"
        f"{ocr_text}\n\n"
    )
    if meta_str:
        user_content += "[メタ情報]\n" + meta_str + "\n\n"
    if wiki_context:
        user_content += "[Wikipedia概要 (参考用)]\n" + wiki_context + "\n"

    messages = [
        {
            "role": "system",
            "content": (
                "あなたは日本語のOCR補正アシスタントです。"
                "与えられたOCRテキストとメタ情報(Wikipedia概要など)のみを元に、"
                "必要な範囲で誤認識を自然な日本語・英語・記号に修正してください。\n"
                "ただし、根拠のない内容追加は行わないでください。\n\n"
                "【出力仕様】\n"
                "- 修正された語句・文のみを1行で出力すること。\n"
                "- 説明や前置き、タグ、記号(例: *, 「修正:」など)は一切付けないこと。\n"
                "- 変更が不要な場合は元のOCR文字列をそのまま出力すること。\n"
            ),
        },
        {
            "role": "user",
            "content": user_content,
        },
    ]

    r = client.chat.completions.create(
        model=PRIMARY_MODEL,
        messages=messages,
        temperature=0.2,
    )
    return r.choices[0].message.content.strip()


# ========= 5) 베이스 하나 처리 =========

def process_one_base(base_name: str):
    """
    - ../pad_js/ 에서 base로 시작하는 paddleOCR JSON을 찾고,
    - 각 rec_texts/rec_scores/rec_boxes를 GPT 보정,
    - ../gptrag/{base}_gptrag.json 으로 저장.
    """
    json_path = find_paddle_json(base_name)
    if json_path is None:
        print(f"⚠️ paddleOCR JSON 없음: {PAD_JS_DIR}/{base_name}*.json")
        return

    records = load_paddle_records(json_path)

    rag_items = []
    for rec_idx, rec in enumerate(records):
        texts = rec.get("rec_texts") or []
        scores = rec.get("rec_scores") or []
        # bbox 후보: rec_boxes > rec_polys > dt_polys
        boxes = rec.get("rec_boxes") or rec.get("rec_polys") or rec.get("dt_polys") or []

        for i, text in enumerate(texts):
            ocr_text = (text or "").strip()
            if not ocr_text:
                continue

            score = None
            if i < len(scores):
                try:
                    score = float(scores[i])
                except Exception:
                    score = None

            bbox = None
            if i < len(boxes):
                bbox = boxes[i]

            # 신뢰도 기반: THRESH 이상이면 그대로 사용, 아니면 GPT 보정
            if score is not None and score >= CONF_THRESH:
                revised_text = ocr_text
            else:
                try:
                    revised_text = gpt_correct_text(
                        ocr_text=ocr_text,
                        score=score,
                        bbox=bbox,
                        wiki_context=WIKI_CONTEXT,
                    )
                except Exception as e:
                    print(f"[warn] GPT補正失敗 ({base_name} idx={rec_idx}-{i}) → OCR保持: {e}")
                    revised_text = ocr_text

            # id는 base/page/line 조합으로 부여 (필요하면 형식 바꿔도 ok)
            item_id = f"{base_name}_{rec_idx}_{i}"

            rag_items.append({
                "id": item_id,
                "bbox": bbox,
                "ocr_text": ocr_text,
                "revised_text": revised_text,
                "confidence": score,
                "type": "text",
                "role": "sentence",
            })

    # 결과 저장
    out_path = (RAG_DIR / f"{base_name}_gptrag.json").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"items": rag_items}, f, indent=2, ensure_ascii=False)

    print(f"✅ {base_name}: {len(rag_items)}개 라인 보정 → {out_path.name}")


# ========= 6) main =========

def main():
    bases = parse_names()
    print(f"총 {len(bases)}개 베이스 처리: {', '.join(bases)}")

    for b in bases:
        process_one_base(b)

    print("\n✅ 전체 처리 완료")


if __name__ == "__main__":
    main()

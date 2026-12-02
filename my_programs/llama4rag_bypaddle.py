# -*- coding: utf-8 -*-
"""
paddle_llama_postcorrection.py

- paddleOCR의 JSON 결과(rec_texts, rec_scores, rec_boxes/rec_polys/dt_polys)를 읽어서
- Wikipedia 요약(Markdown) + OCR 메타정보를 컨텍스트로,
- Ollama의 로컬 LLM (llama4-scout 우선, 실패 시 fallback 모델)에게
  "텍스트만으로" post-OCR 보정을 요청하는 스크립트.

입력 JSON:  ../pad_js/{base}*.json   (paddleOCR save_to_json 결과)
출력 JSON:  ../rag/{base}_gptrag.json

CLI 예시:
  python paddle_llama_postcorrection.py -n test19
  python paddle_llama_postcorrection.py -r test1:test20
  python paddle_llama_postcorrection.py -l test1,test3,test5
"""

import os
import json
import re
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests
from bs4 import BeautifulSoup


# ========= 0) 설정 =========

# Ollama 모델 우선순위
MODEL_PRIMARY = "llama4:scout"
MODEL_FALLBACK = "llama3.2:latest"   # 없으면 "llama3" 등 네가 가진 모델 이름으로 바꿔도 됨

OLLAMA_URL = "http://localhost:11434/api/chat"  # 기본 Ollama HTTP 엔드포인트

CONF_THRESH = 0.90              # rec_scores(0~1) 기준 신뢰도 임계
WIKI_MAX_CHARS = 8000
WIKI_SUMMARY_TARGET = 2000

BASE = Path(__file__).resolve().parent

PAD_JS_DIR = (BASE / "../pad_js").resolve()   # paddleOCR JSON 디렉토리
RAG_DIR    = (BASE / "../rag").resolve()      # 보정 결과 JSON 디렉토리

# 예: 패턴認識 관련 위키 (필요에 따라 교체 가능)
WIKI_URLS = [
    "https://ja.wikipedia.org/wiki/パターン認識",
    "https://ja.wikipedia.org/wiki/機械学習",
    "https://ja.wikipedia.org/wiki/ニューラルネットワーク",
    # 필요하면 계속 추가
]


# ========= 1) 베이스명 파서 =========

def _common_prefix_and_nums(a: str, b: str):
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


def expand_range(rng: str) -> List[str]:
    """'test1:test20' 또는 'test1-test20' → ['test1', 'test2', ..., 'test20']"""
    sep = ":" if ":" in rng else "-"
    left, right = rng.split(sep, 1)
    prefix, n1, n2, width = _common_prefix_and_nums(left.strip(), right.strip())
    return [f"{prefix}{i}" for i in range(n1, n2 + 1)]


def parse_names() -> List[str]:
    ap = argparse.ArgumentParser(description="paddleOCR + Ollama post-OCR 보정")
    ap.add_argument("-n", "--name",  help="단일 베이스명 (예: test7)")
    ap.add_argument("-l", "--list",  help="쉼표 리스트 (예: test1,test5,test12)")
    ap.add_argument("-r", "--range", help="범위 (예: test1:test20 또는 test1-test20)")
    args = ap.parse_args()

    bases: List[str] = []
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
    def _key(b: str):
        m = re.match(r"^(.*?)(\d+)$", b)
        return (m.group(1), int(m.group(2))) if m else (b, 0)

    bases = sorted(set(bases), key=_key)
    return bases


# ========= 2) paddleOCR JSON 찾기 / 파싱 =========

def find_paddle_json(base: str) -> Optional[Path]:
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

    # 1) 정확 매칭 우선
    exact_candidates = [
        PAD_JS_DIR / f"{base}.json",
        PAD_JS_DIR / f"{base}_gt.json",
        PAD_JS_DIR / f"{base}_pad.json",
        PAD_JS_DIR / f"{base}_paddle.json",
        PAD_JS_DIR / f"{base}_res.json"
    ]
    for p in exact_candidates:
        if p.exists():
            return p

    # 2) 느슨한 prefix 매칭 (test1 vs test10 구분)
    loose_candidates: List[Path] = []
    for p in PAD_JS_DIR.glob(f"{base}*.json"):
        stem = p.stem  # 'test1', 'test1_gt', 'test10_gt' 등
        if stem == base:
            loose_candidates.append(p)
        elif stem.startswith(base):
            ch = stem[len(base):len(base)+1]  # base 바로 다음 글자
            if ch and not ch[0].isdigit():
                loose_candidates.append(p)

    if not loose_candidates:
        return None

    loose_candidates = sorted(loose_candidates, key=lambda p: (len(p.stem), p.stem))
    return loose_candidates[0]


def load_paddle_records(p: Path) -> List[Dict[str, Any]]:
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


# ========= 3) Wikipedia 텍스트 가져오기 & 요약 (Ollama로 요약) =========

def fetch_wiki_title_and_text(url: str, max_chars: int = 6000) -> tuple[str, str]:
    """
    지정 URL에서 Wikipedia 제목과 본문 텍스트를 가져온다.
    제목은 h1#firstHeading → <title> 순으로 시도.
    """
    print(f"[info] Wikipedia 페이지 가져오는 중: {url}")
    headers = {"User-Agent": "RAG-Helper/1.0"}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    # 제목 추출
    title_el = soup.select_one("#firstHeading")
    if title_el is not None:
        title = title_el.get_text(strip=True)
    else:
        title_tag = soup.find("title")
        raw_title = title_tag.get_text(strip=True) if title_tag else url
        # 「 - Wikipedia」 꼬리 제거
        title = re.sub(r"\s*-\s*Wikipedia.*$", "", raw_title)

    # 본문 텍스트 추출
    content = soup.select_one("#mw-content-text")
    text = content.get_text(separator="\n") if content else soup.get_text("\n")
    text = re.sub(r"\n{2,}", "\n\n", text).strip()
    if len(text) > max_chars:
        print(f"[info] 本文が {len(text)} 文字 → {max_chars} 文字に切り詰めます。")
    return title, text[:max_chars]


def ollama_chat(
    model: str,
    system_prompt: str,
    user_content: str,
    url: str = OLLAMA_URL,
) -> str:
    """
    Ollama /api/chat 호출. stream=False로 한 번에 응답 받기.
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_content},
        ],
        "stream": False,
    }
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    # Ollama /api/chat 응답 형식: {"message":{"role":"assistant","content":"..."} ...}
    return data["message"]["content"]


def ollama_chat_with_fallback(
    system_prompt: str,
    user_content: str,
    primary: str = MODEL_PRIMARY,
    fallback: str = MODEL_FALLBACK,
) -> str:
    """
    1차: primary 모델로 시도
    에러 시: fallback 모델로 한 번 더 시도
    둘 다 실패하면 예외 전파
    """
    last_err = None
    for model in (primary, fallback):
        if not model:
            continue
        try:
            return ollama_chat(model=model, system_prompt=system_prompt, user_content=user_content)
        except Exception as e:
            print(f"[warn] Ollama 모델 '{model}' 호출 실패: {e}")
            last_err = e
    raise RuntimeError(f"Ollama 호출 실패 (primary={primary}, fallback={fallback}): {last_err}")


def summarize_if_long_with_ollama(text: str, target_len: int = 2000) -> str:
    """
    텍스트가 target_len보다 길면 Ollama로 요약, 아니면 그대로 사용.
    """
    if len(text) <= target_len:
        return text

    system_prompt = (
        "あなたは日本語のチューターです。"
        "以下のWikipedia本文を重要点中心に**日本語のMarkdown**で要約してください。"
        "専門用語は保持しつつ、冗長さを減らして箇条書き主体でまとめてください。"
        "ただし、見出し語(ページタイトル)だけを機械的に繰り返さないでください。"
    )
    user_content = "[本文]\n" + text

    summary = ollama_chat_with_fallback(
        system_prompt=system_prompt,
        user_content=user_content,
    )
    return summary.strip()

def build_wiki_summaries(urls: list[str]) -> list[dict]:
    """
    여러 Wikipedia URL을 받아서:
    [
      {"title": ..., "url": ..., "summary": ...},
      ...
    ]
    형태의 리스트를 만든다.
    """
    results: list[dict] = []
    for url in urls:
        try:
            title, full = fetch_wiki_title_and_text(url, max_chars=WIKI_MAX_CHARS)
            summary = summarize_if_long_with_ollama(full, target_len=WIKI_SUMMARY_TARGET)
            results.append({
                "title": title,
                "url": url,
                "summary": summary,
            })
        except Exception as e:
            print(f"[warn] Wikipedia取得/要約失敗: {url} → {e}")
    return results

def format_wiki_contexts_for_prompt(wiki_summaries: list[dict]) -> str:
    """
    LLM 프롬프트용 Wiki 컨텍스트 문자열 생성.
    각 항목을 번호+제목 형태로 구분해서 붙인다.
    """
    if not wiki_summaries:
        return ""

    parts = []
    for idx, ws in enumerate(wiki_summaries, start=1):
        title = ws.get("title") or "(タイトル不明)"
        url   = ws.get("url") or ""
        summ  = (ws.get("summary") or "").strip()

        header = f"{title}"
        if url:
            header += f"（{url}）"
        block = header + "\n" + summ
        parts.append(block)

    return "\n\n".join(parts)

# 🔹 스크립트 로드 시 한 번만 Wiki 요약 전체를 만들어 둔다.
WIKI_SUMMARIES = build_wiki_summaries(WIKI_URLS)


# 스크립트 시작 시 1회만 Wiki 요약을 만들어 캐싱
try:
    wiki_full = fetch_wiki_text(WIKI_URLS, max_chars=WIKI_MAX_CHARS)
    WIKI_CONTEXT = summarize_if_long_with_ollama(wiki_full, target_len=WIKI_SUMMARY_TARGET)
except Exception as e:
    print(f"[warn] Wikipedia取得 or 要約失敗: {e}")
    WIKI_CONTEXT = ""


# ========= 4) LLM 보정 함수 (텍스트+메타만, 이미지 X) =========

def llama_correct_text(
    ocr_text: str,
    score: Optional[float],
    bbox: Any,
    wiki_summaries: list[dict],
) -> str:
    """
    - OCR 텍스트, 신뢰도, bbox, 여러 Wikipedia 요약만 가지고 보정.
    - 출력: '수정된 텍스트 한 줄' (또는 수정 불필요 시 원문 그대로)
    """

    meta_lines = []
    if score is not None:
        meta_lines.append(f"信頼度スコア (0~1): {score:.3f}")
    if bbox is not None:
        meta_lines.append(f"バウンディングボックス情報: {bbox}")
    meta_str = "\n".join(meta_lines)

    user_content = (
        "次のOCR結果について、明らかな誤認識と思われる箇所のみを修正してください。\n"
        "講義に関連する複数のWikipedia項目の概要を、語彙や表現のヒントとして与えます。\n"
        "ただし、これらのWikipedia項目は「候補の集合」であり、どれか1つの表題語に必ず合わせる必要はありません。\n\n"
        "[OCR文字列]\n"
        f"{ocr_text}\n\n"
    )
    if meta_str:
        user_content += "[メタ情報]\n" + meta_str + "\n\n"

    wiki_block = format_wiki_contexts_for_prompt(wiki_summaries)
    if wiki_block:
        user_content += (
            "[Wikipedia概要リスト (参考用)]\n"
            "以下には、この授業で扱われうる主題や関連概念の概要が列挙されています。\n"
            "各項目は互いに同じ重みの参考情報であり、必ずしもこのOCR行の「正解」を直接示すものではありません。\n\n"
            + wiki_block + "\n"
        )

    system_prompt = (
        "あなたは日本語のOCR補正アシスタントです。"
        "与えられたOCRテキストとメタ情報、および複数のWikipedia概要を、"
        "あくまで『参考辞書』として利用し、明らかな誤認識のみを修正してください。\n\n"
        "【重要な方針】\n"
        "- 複数のWikipedia項目（主題とその下位概念など）は、互いに同じ重みで扱ってください。\n"
        "- どれか1つの表題語（例:「パターン認識」）に機械的に置き換えないでください。\n"
        "- OCR文字列が既に自然で意味の通る場合は、できるだけそのまま維持してください。\n"
        "- 根拠なく語を追加・削除したり、文脈を大きく書き換えないでください。\n"
        "- 目的は「読みやすく正しい文字認識」に近づけることであり、内容そのものを創作することではありません。\n\n"
        "【出力仕様】\n"
        "- 修正された語句・文のみを1行で出力してください。\n"
        "- 説明や前置き、コメント、ラベル、記号(例: *, 「修正:」など)は一切付けないでください。\n"
        "- 変更が不要な場合は元のOCR文字列をそのまま1行で出力してください。\n"
    )

    reply = ollama_chat_with_fallback(
        system_prompt=system_prompt,
        user_content=user_content,
    )
    return reply.strip()


# ========= 5) 베이스 하나 처리 =========

def process_one_base(base_name: str):
    """
    - ../pad_js/ 에서 base로 대응되는 paddleOCR JSON을 찾고,
    - 각 rec_texts/rec_scores/rec_boxes를 LLM으로 보정한 뒤,
    - ../rag/{base}_gptrag.json 으로 저장.
    """
    json_path = find_paddle_json(base_name)
    if json_path is None:
        print(f"⚠️ paddleOCR JSON 없음: {PAD_JS_DIR}/{base_name}*.json")
        return

    print(f"▶ {base_name}: {json_path.name} 사용")

    records = load_paddle_records(json_path)
    rag_items: List[Dict[str, Any]] = []

    for rec_idx, rec in enumerate(records):
        texts  = rec.get("rec_texts")  or []
        scores = rec.get("rec_scores") or []
        boxes  = rec.get("rec_boxes") or rec.get("rec_polys") or rec.get("dt_polys") or []

        for i, text in enumerate(texts):
            ocr_text = (text or "").strip()
            if not ocr_text:
                continue

            score: Optional[float] = None
            if i < len(scores):
                try:
                    score = float(scores[i])
                except Exception:
                    score = None

            bbox = boxes[i] if i < len(boxes) else None

            # 신뢰도 높으면 그대로 사용, 낮으면 LLM 보정 시도
            if score is not None and score >= CONF_THRESH:
                revised_text = ocr_text
            else:
                try:
                    revised_text = llama_correct_text(
                    ocr_text=ocr_text,
                    score=score,
                    bbox=bbox,
                    wiki_summaries=WIKI_SUMMARIES,
                    )
                except Exception as e:
                    print(f"[warn] LLM補正 실패 ({base_name} idx={rec_idx}-{i}) → OCR 유지: {e}")
                    revised_text = ocr_text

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

    out_path = (RAG_DIR / f"{base_name}_llamarag.json").resolve()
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

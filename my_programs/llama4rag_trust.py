# -*- coding: utf-8 -*-
"""
paddle_llama_postcorrection.py  (lecture-level anchors version)

- 여러 베이스(test1:test20 등)를 한 번에 지정하면,
  1) 전체 베이스의 PaddleOCR 결과를 모두 모아서 앵커(고신뢰 텍스트)를 추출
  2) 이 앵커들로 Wikipedia 요약 리스트를 한 번만 생성
  3) 생성된 wiki_summaries_global을 모든 베이스의 저신뢰 OCR 보정에 공통으로 사용

입력:
  - PaddleOCR JSON: ../pad_js/{base}.json     (예: test1 → ../pad_js/test1.json)
출력:
  - RAG JSON:       ../llamarag/{base}_llamarag.json
"""

from __future__ import annotations

import os
import re
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Iterable, Set

import requests
from bs4 import BeautifulSoup
import urllib.parse

# ========== 0) 기본 설정 ==========

OLLAMA_URL = "http://localhost:11434/api/chat"

MODEL_PRIMARY  = "llama4:scout"
MODEL_FALLBACK = "llama3.2:latest"   # 필요시 다른 이름으로 교체

CONF_THRESH_CORRECT   = 0.90  # 이 이상이면 교정 없이 사용
ANCHOR_CONF_THRESH    = 0.90  # 이 이상 텍스트를 앵커 후보로 사용
WIKI_MAX_CHARS        = 8000
WIKI_SUMMARY_TARGET   = 2000
MAX_WIKI_PAGES_PER_IMAGE = 5  # ★ 이제는 "강의 전체" 기준 상한으로 봐도 됨

BASE      = Path(__file__).resolve().parent
PAD_JS_DIR = (BASE / "../pad_js").resolve()
RAG_DIR    = (BASE / "../llamarag").resolve()

COMMON_STOPWORDS: Set[str] = {
    "目標", "今日の目標",
    "問題", "例", "練習", "演習",
    "まとめ", "注意",
    "今日", "明日",
    "ポイント", "宿題",
    "定義", "性質",
}

# 제목 → 위키 요약 캐시
WIKI_CACHE: Dict[str, Optional[Dict[str, str]]] = {}


# ========== 1) Ollama 유틸 ==========

def ollama_chat(
    model: str,
    system_prompt: str,
    user_content: str,
    url: str = OLLAMA_URL,
) -> str:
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
    return data["message"]["content"]


def ollama_chat_with_fallback(system_prompt: str, user_content: str) -> str:
    last_err: Optional[Exception] = None
    for model in (MODEL_PRIMARY, MODEL_FALLBACK):
        if not model:
            continue
        try:
            print(f"[info] Ollama 모델 '{model}'로 호출 중...")
            return ollama_chat(model=model, system_prompt=system_prompt, user_content=user_content)
        except Exception as e:
            print(f"[warn] 모델 '{model}' 호출 실패: {e}")
            last_err = e
    raise RuntimeError(
        f"Ollama 호출 실패 (primary={MODEL_PRIMARY}, fallback={MODEL_FALLBACK}): {last_err}"
    )


# ========== 2) PaddleOCR JSON 로딩 ==========

def load_paddle_items(json_path: Path) -> List[Dict[str, Any]]:
    """
    PaddleOCR JSON 예:
    [
      {
        "rec_texts": [...],
        "rec_scores": [...],
        "rec_boxes": [...]
      }
    ]
    를 가정하고 line 단위 items를 구성.
    """
    if not json_path.exists():
        raise FileNotFoundError(f"OCR JSON 없음: {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        if not data:
            return []
        d0 = data[0]
    elif isinstance(data, dict):
        d0 = data
    else:
        raise ValueError(f"지원하지 않는 JSON 구조: {type(data)}")

    texts  = d0.get("rec_texts", []) or []
    scores = d0.get("rec_scores", []) or []
    boxes  = d0.get("rec_boxes") or d0.get("rec_polys") or []

    items: List[Dict[str, Any]] = []
    n = min(len(texts), len(scores), len(boxes))
    for i in range(n):
        items.append({
            "id": i,
            "text": texts[i],
            "score": float(scores[i]),
            "bbox": boxes[i],
        })
    return items


# ========== 3) Anchor 텍스트 → Wikipedia 제목 후보 추출 ==========

def has_kanji_or_katakana(s: str) -> bool:
    for ch in s:
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF:     # Kanji
            return True
        if 0x30A0 <= code <= 0x30FF:     # Katakana
            return True
    return False


def normalize_title_token(token: str) -> str:
    token = token.strip()
    token = token.strip("（）()[]「」『』【】＜＞<>")
    return token.strip()


def is_valid_wiki_title(token: str) -> bool:
    token = normalize_title_token(token)
    if len(token) < 2 or len(token) > 15:
        return False
    if token in COMMON_STOPWORDS:
        return False
    if not has_kanji_or_katakana(token):
        return False
    return True


def extract_wiki_title_candidates(anchors: Iterable[str]) -> List[str]:
    """
    강의 전체의 high-conf 텍스트들에서 Wikipedia 표제어 후보 추출.
    """
    candidates: Set[str] = set()
    delim_pattern = r"[、，,・\s　]+"  # 쉼표, 공백, ・ 등

    for text in anchors:
        if not text:
            continue
        raw = text.strip()
        if not raw:
            continue

        tokens = re.split(delim_pattern, raw)
        for t in tokens:
            t_norm = normalize_title_token(t)
            if not t_norm:
                continue
            if is_valid_wiki_title(t_norm):
                candidates.add(t_norm)

        if 2 <= len(raw) <= 15 and is_valid_wiki_title(raw):
            candidates.add(raw)

    return sorted(candidates, key=lambda s: (-len(s), s))


# ========== 4) Wikipedia fetch + 요약 + 캐시 ==========

def fetch_wiki_title_and_text(url: str, max_chars: int = 6000) -> tuple[str, str, str]:
    print(f"[info] Wikipedia ページ取得中: {url}")
    headers = {"User-Agent": "RAG-Helper/1.0"}
    r = requests.get(url, headers=headers, timeout=20)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    final_url = r.url

    if "/wiki/" not in final_url:
        raise RuntimeError(f"検索ページ/その他のページの可能性: {final_url}")

    soup = BeautifulSoup(r.text, "html.parser")

    title_el = soup.select_one("#firstHeading")
    if title_el is not None:
        title = title_el.get_text(strip=True)
    else:
        title_tag = soup.find("title")
        raw_title = title_tag.get_text(strip=True) if title_tag else final_url
        title = re.sub(r"\s*-\s*Wikipedia.*$", "", raw_title)

    content = soup.select_one("#mw-content-text")
    text = content.get_text(separator="\n") if content else soup.get_text("\n")
    text = re.sub(r"\n{2,}", "\n\n", text).strip()
    if len(text) > max_chars:
        print(f"[info] 本文 {len(text)} 文字 → {max_chars} 文字に切り詰めます。")
    return title, final_url, text[:max_chars]


def summarize_if_long_with_ollama(text: str, target_len: int = 2000) -> str:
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


def get_wiki_summary_for_title(title: str) -> Optional[Dict[str, str]]:
    """
    제목 문자열 → 캐시 확인 → /wiki/<title> 시도 → 요약 or None
    """
    global WIKI_CACHE
    if title in WIKI_CACHE:
        return WIKI_CACHE[title]

    base_url = "https://ja.wikipedia.org/wiki/"
    url = base_url + urllib.parse.quote(title)

    try:
        disp_title, final_url, full_text = fetch_wiki_title_and_text(
            url, max_chars=WIKI_MAX_CHARS
        )
        summary = summarize_if_long_with_ollama(full_text, target_len=WIKI_SUMMARY_TARGET)
        info = {
            "title": disp_title,
            "url": final_url,
            "summary": summary,
        }
        WIKI_CACHE[title] = info
        return info
    except Exception as e:
        print(f"[warn] Wiki取得失敗 ({title}): {e}")
        WIKI_CACHE[title] = None
        return None


def build_dynamic_wiki_summaries_from_all_items(
    all_items: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    """
    ★ 변경: 이제 '강의 전체'의 items를 받아,
       공통 Wikipedia 요약 리스트를 만든다.
    """
    anchors = [it["text"] for it in all_items if it.get("score", 0.0) >= ANCHOR_CONF_THRESH]
    if not anchors:
        print("[info] 高信頼OCRテキスト(アンカー)がありません。Wikiコンテキストなし로 진행합니다.")
        return []

    candidates = extract_wiki_title_candidates(anchors)
    print(f"[info] 강의 전체에서 추출한 Wikipedia 제목 후보: {candidates}")

    wiki_summaries: List[Dict[str, str]] = []
    for title in candidates:
        if len(wiki_summaries) >= MAX_WIKI_PAGES_PER_IMAGE:
            break
        info = get_wiki_summary_for_title(title)
        if info is not None:
            wiki_summaries.append(info)

    print(f"[info] 강의 전체에 사용할 Wiki 페이지 수: {len(wiki_summaries)}")
    return wiki_summaries


def format_wiki_contexts_for_prompt(wiki_summaries: List[Dict[str, str]]) -> str:
    if not wiki_summaries:
        return ""

    parts: List[str] = []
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


# ========== 5) LLaMA 보정 ==========

def llama_correct_text(
    ocr_text: str,
    score: Optional[float],
    bbox: Any,
    wiki_summaries: List[Dict[str, str]],
) -> str:
    meta_lines = []
    if score is not None:
        meta_lines.append(f"信頼度スコア (0~1): {score:.3f}")
    if bbox is not None:
        meta_lines.append(f"バウンディングボックス情報: {bbox}")
    meta_str = "\n".join(meta_lines)

    user_content = (
        "次のOCR結果について、明らかな誤認識と思われる箇所のみを修正してください。\n"
        "講義全体で扱われている主題・関連概念のWikipedia概要を、語彙や表現のヒントとして与えます。\n"
        "ただし、これらのWikipedia項目は『候補の集合』であり、どれか1つの表題語に合わせる必要はありません。\n\n"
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
            "各項目は互いに同じ重みの参考情報であり、必ずしもこのOCR行の『正解』を直接示すものではありません。\n\n"
            + wiki_block + "\n"
        )

    system_prompt = (
        "あなたは日本語のOCR補正アシスタントです。"
        "与えられたOCRテキストとメタ情報、および講義全体から抽出した複数のWikipedia概要を、"
        "あくまで『参考辞書』として利用し、明らかな誤認識のみを修正してください。\n\n"
        "【重要な方針】\n"
        "- 複数のWikipedia項目（主題とその下位概念など）は、互いに同じ重みで扱ってください。\n"
        "- どれか1つの表題語（例:「パターン認識」）に機械的に置き換えないでください。\n"
        "- OCR文字列が既に自然で意味の通る場合は、できるだけそのまま維持してください。\n"
        "- 根拠なく語を追加・削除したり、文脈を大きく書き換えないでください。\n"
        "- 目的は『読みやすく正しい文字認識』に近づけることであり、内容そのものを創作することではありません。\n\n"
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


# ========== 6) 베이스명 파싱 (단일/범위/복수) ==========

def _common_prefix_and_nums(a: str, b: str):
    m1 = re.match(r"^(.*?)(\d+)$", a)
    m2 = re.match(r"^(.*?)(\d+)$", b)
    if not (m1 and m2) or m1.group(1) != m2.group(1):
        raise ValueError("범위 지정은 같은 접두어여야 합니다. 예: test1:test20")
    prefix = m1.group(1)
    n1, n2 = int(m1.group(2)), int(m2.group(2))
    if n1 > n2:
        n1, n2 = n2, n1
    return prefix, n1, n2


def expand_range(rng: str) -> List[str]:
    sep = ":" if ":" in rng else "-"
    left, right = rng.split(sep, 1)
    prefix, n1, n2 = _common_prefix_and_nums(left.strip(), right.strip())
    return [f"{prefix}{i}" for i in range(n1, n2 + 1)]


def parse_names() -> List[str]:
    ap = argparse.ArgumentParser(
        description="PaddleOCR JSON + LLaMA(ollama) 기반 후처리 (lecture-level anchors)."
    )
    ap.add_argument("-n", "--name",  help="단일 베이스명 (예: test7)")
    ap.add_argument("-l", "--list",  help="쉼표 리스트 (예: test1,test5,test12)")
    ap.add_argument("-r", "--range", help="범위 (예: test1:test20 또는 test1-test20)")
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
        s = input("베이스명(예: test3) 또는 범위(예: test1:test20) 입력: ").strip()
        if ":" in s or "-" in s:
            bases = expand_range(s)
        else:
            bases = [os.path.splitext(os.path.basename(s))[0]]

    def _key(b: str):
        m = re.match(r"^(.*?)(\d+)$", b)
        return (m.group(1), int(m.group(2))) if m else (b, 0)

    bases = sorted(set(bases), key=_key)
    return bases


# ========== 7) 한 베이스 처리 (Wiki 컨텍스트는 외부에서 주입) ==========

def process_one_base(
    base_name: str,
    items: List[Dict[str, Any]],
    wiki_summaries_global: List[Dict[str, str]],
) -> None:
    """
    한 베이스명 + 미리 읽어둔 items + 공통 Wiki 컨텍스트로 보정 수행.
    """
    if not items:
        print(f"⚠️ {base_name}: OCR 항목이 비어 있음 → 스킵")
        return

    output_json_path = RAG_DIR / f"{base_name}_llamarag.json"

    rag_items: List[Dict[str, Any]] = []
    for it in items:
        idx   = it["id"]
        text  = (it.get("text") or "").strip()
        score = float(it.get("score", 0.0))
        bbox  = it.get("bbox")

        if not text:
            continue

        if score >= CONF_THRESH_CORRECT:
            revised = text
        else:
            try:
                revised = llama_correct_text(
                    ocr_text=text,
                    score=score,
                    bbox=bbox,
                    wiki_summaries=wiki_summaries_global,
                )
            except Exception as e:
                print(f"[warn] LLaMA補正失敗 ({base_name} idx={idx}) → OCR保持: {e}")
                revised = text

        rag_items.append({
            "id": idx,
            "bbox": bbox,
            "ocr_text": text,
            "revised_text": revised,
            "confidence": score,
            "type": "textline",
            "role": "sentence",
        })

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump({"items": rag_items}, f, indent=2, ensure_ascii=False)

    print(f"✅ {base_name}: {len(rag_items)} 行 → {output_json_path}")


# ========== 8) main: 강의 전체 앵커 → 공통 Wiki 컨텍스트 생성 후, 각 베이스 보정 ==========

def main():
    bases = parse_names()
    print(f"[info] 총 {len(bases)}개 베이스 처리 예정: {', '.join(bases)}")

    # 1) 모든 베이스의 OCR items를 먼저 읽어온다.
    base_to_items: Dict[str, List[Dict[str, Any]]] = {}
    all_items: List[Dict[str, Any]] = []

    for b in bases:
        input_json_path = PAD_JS_DIR / f"{b}_res.json"
        if not input_json_path.exists():
            print(f"⚠️ {b}: OCR JSON 없음 → 스킵 ({input_json_path})")
            base_to_items[b] = []
            continue

        try:
            items = load_paddle_items(input_json_path)
            base_to_items[b] = items
            all_items.extend(items)
            print(f"[info] {b}: {len(items)} 行 로드 완료")
        except Exception as e:
            print(f"❌ {b}: OCR JSON 로드 실패 → 스킵: {e}")
            base_to_items[b] = []

    if not all_items:
        print("❌ 유효한 OCR 항목이 하나도 없습니다. 종료합니다.")
        return

    # 2) 강의 전체(all_items)에서 앵커 추출 → 공통 Wiki 요약 리스트 생성
    wiki_summaries_global = build_dynamic_wiki_summaries_from_all_items(all_items)

    # 3) 각 베이스마다 동일한 Wiki 컨텍스트를 사용해 보정 수행
    for b in bases:
        items = base_to_items.get(b, [])
        process_one_base(b, items, wiki_summaries_global)

    print("\n✅ 모든 베이스 처리 완료")


if __name__ == "__main__":
    main()

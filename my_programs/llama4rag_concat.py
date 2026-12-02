# -*- coding: utf-8 -*-
"""
ppt_paddle_llama_postcorrection.py

파이프라인 요약
---------------
1. 수업자료 PPTX 여러 개(../ppt/ 아래)를 읽어 전체 텍스트 추출
2. 추출 텍스트를 LLaMA(ollama)로 보내, "이 강의 묶음의 핵심 키워드(seed terms)"를 5〜10개 뽑는다
3. PaddleOCR JSON(../pad_js/{base}.json)의 high-conf 텍스트(>= 0.9) 중,
   이 seed와 일치/부분일치하는 것만 골라 Wikipedia 검색 시드로 확정
4. Wikipedia에서 각 시드에 대한 페이지를 가져와 요약 (LLaMA 사용)
   ※ 이때 직접 URL 접근 대신 위키 검색 API를 우선 사용하며,
     복합 seed는 부분 용어로 fallback 검색한다.
5. 위키 요약을 "지식 priors"로 삼아, 모든 베이스의 저신뢰(0.9 미만) OCR 텍스트를 LLaMA로 교정
   (위키를 하나도 못 찾은 경우에는 PPT 기반 컨텍스트만으로 교정)
6. 결과를 ../llamarag/{base}_llamarag.json 로 저장

추가 변경 (2025-xx-xx)
---------------------
- 저신뢰 OCR 라인마다 LLaMA를 1회 호출하던 구조를,
  여러 라인을 묶어서 배치로 한 번에 교정하는 구조로 변경.
  → 호출 수 대폭 감소.

필요 라이브러리
---------------
pip install python-pptx requests beautifulsoup4

전제
----
- Ollama 서버가 로컬에서 실행 중 (기본: http://localhost:11434)
- 모델: llama4:scout 우선, 안 되면 llama3.2 등 fallback
- PaddleOCR 결과 JSON은 ../pad_js/{base}.json 형식 (rec_texts/rec_scores/rec_boxes 사용)
"""

from __future__ import annotations

import os
import re
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Iterable, Set, Tuple
import difflib

import requests
from bs4 import BeautifulSoup
from pptx import Presentation   # python-pptx

# ========== 0) 기본 설정 ==========

OLLAMA_URL = "http://localhost:11434/api/chat"

MODEL_PRIMARY  = "llama4:scout"
MODEL_FALLBACK = "llama3.2:latest"      # 필요 시 다른 모델 이름으로 교체

CONF_THRESH_CORRECT   = 0.90     # 이 이상이면 교정 없이 사용
ANCHOR_CONF_THRESH    = 0.90     # 이 이상 텍스트를 앵커 후보로 사용
WIKI_MAX_CHARS        = 8000
WIKI_SUMMARY_TARGET   = 2000
MAX_WIKI_PAGES_GLOBAL = 6        # 강의 전체에서 사용할 위키 페이지 상한
MAX_PPT_CHARS         = 8000     # PPT에서 추출한 텍스트 길이 제한 (파일당)

BATCH_SIZE            = 20       # 저신뢰 OCR 라인 배치 크기 (상황 보고 조정)

BASE         = Path(__file__).resolve().parent
PPT_DIR      = (BASE / "../ppt").resolve()
PAD_JS_DIR   = (BASE / "../pad_js").resolve()
LLAMARAG_DIR = (BASE / "../llamarag").resolve()

# 지나치게 일반적인 단어 / 수업 구조 단어는 여기서 제외
COMMON_STOPWORDS: Set[str] = {
    "目標", "今日の目標",
    "問題", "例", "練習", "演習",
    "まとめ", "注意",
    "今日", "明日",
    "ポイント", "宿題",
    "定義", "性質",
    "更新",    # 너무 일반적
    "更新式",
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
            print(f"[info] Ollama 모델 '{model}' 호출 중...")
            return ollama_chat(model=model, system_prompt=system_prompt, user_content=user_content)
        except Exception as e:
            print(f"[warn] 모델 '{model}' 호출 실패: {e}")
            last_err = e
    raise RuntimeError(
        f"Ollama 호출 실패 (primary={MODEL_PRIMARY}, fallback={MODEL_FALLBACK}): {last_err}"
    )


# ========== 2) PPTX에서 텍스트/시드 추출 ==========

def extract_text_from_pptx(ppt_path: Path) -> str:
    """
    PPTX 파일에서 모든 슬라이드 텍스트를 추출해 하나의 문자열로 반환
    """
    prs = Presentation(str(ppt_path))
    chunks: List[str] = []

    for slide_idx, slide in enumerate(prs.slides, start=1):
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                txt = shape.text.strip()
                if txt:
                    chunks.append(txt)

    full_text = "\n\n".join(chunks)
    if len(full_text) > MAX_PPT_CHARS:
        print(f"[info] PPT({ppt_path.name}) 텍스트 {len(full_text)}자 → {MAX_PPT_CHARS}자로 절단")
        full_text = full_text[:MAX_PPT_CHARS]
    return full_text


def extract_seed_terms_from_ppt_text(ppt_text: str, max_terms: int = 10) -> List[str]:
    """
    PPT 전체 텍스트를 기반으로, LLaMA에게 '강의 핵심 키워드'를 추출시키는 함수.
    출력 형식은 '한 줄에 하나의 키워드'를 기대한다.
    """
    if not ppt_text.strip():
        print("[warn] PPT 텍스트가 비어 있음 → seed term 없음")
        return []

    system_prompt = (
        "あなたは大学講義の概要を整理するアシスタントです。\n"
        "以下の講義用スライド（PowerPoint）から抽出したテキストを読み、"
        "この講義で扱われる重要な専門用語・技術用語・数学的概念を日本語で5〜10個抽出してください。\n"
        "【条件】\n"
        "- 一般的な言葉（例: 更新, 問題, 例, 目標, まとめ など）は除外してください。\n"
        "- できるだけ学術的なキーワードや固有名詞（例: パターン認識, ベイズ識別, 線形識別関数）を優先してください。\n"
        "- 出力は1行1語で、番号や記号(「1.」「・」など)を付けず、キーワードだけを書いてください。\n"
    )
    user_content = "[講義スライドから抽出したテキスト]\n" + ppt_text

    raw = ollama_chat_with_fallback(system_prompt=system_prompt, user_content=user_content)
    lines = [ln.strip() for ln in raw.splitlines()]
    terms: List[str] = []

    for ln in lines:
        if not ln:
            continue
        # 앞에 붙은 번호/기호 제거
        ln = re.sub(r"^[0-9０-９]+\s*[.\-:：)]\s*", "", ln)
        ln = ln.lstrip("・•-※*●　 ").strip()
        if ln and ln not in terms:
            terms.append(ln)

    if len(terms) > max_terms:
        terms = terms[:max_terms]

    print(f"[info] PPT 기반 seed terms: {terms}")
    return terms


# ========== 3) PaddleOCR JSON 로딩 ==========

def load_paddle_items(json_path: Path) -> List[Dict[str, Any]]:
    """
    PaddleOCR JSON 예:
    [
      {
        "rec_texts": [...],
        "rec_scores": [...],
        "rec_boxes": [...],
        ...
      }
    ]
    를 가정하고 line 단위 items를 구성.
    """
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


# ========== 4) seed_terms + OCR → Wikipedia 검색 시드 ==========

def normalize_title_token(token: str) -> str:
    token = token.strip()
    token = token.strip("（）()[]「」『』【】＜＞<>")
    return token.strip()


def has_kanji_or_katakana(s: str) -> bool:
    for ch in s:
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF:     # Kanji
            return True
        if 0x30A0 <= code <= 0x30FF:     # Katakana
            return True
    return False


def is_valid_wiki_title(token: str) -> bool:
    token = normalize_title_token(token)
    if len(token) < 2 or len(token) > 20:
        return False
    if token in COMMON_STOPWORDS:
        return False
    if not has_kanji_or_katakana(token):
        return False
    return True


def build_wiki_titles_from_seed_and_ocr(
    seed_terms: List[str],
    all_items: List[Dict[str, Any]],
) -> List[str]:
    """
    1) PPT에서 뽑은 seed_terms를 기반으로
    2) high-conf OCR 텍스트(>= ANCHOR_CONF_THRESH) 중 seed와 부분 일치하는 경우만
       Wikipedia 검색 시드로 확정
    """
    if not seed_terms:
        print("[warn] seed_terms가 비어 있음 → 위키 시드 없음")
        return []

    high_conf_texts = [
        (it["text"] or "").strip()
        for it in all_items
        if float(it.get("score", 0.0)) >= ANCHOR_CONF_THRESH
    ]

    titles: Set[str] = set()
    for seed in seed_terms:
        s_norm = normalize_title_token(seed)
        if not is_valid_wiki_title(s_norm):
            continue

        # high-conf OCR 텍스트 중 이 seed를 포함하는 것이 있는지만 체크
        for txt in high_conf_texts:
            if s_norm and s_norm in txt:
                titles.add(s_norm)
                break

    # 혹시 아무것도 안 잡히면, seed_terms 중 유효한 것 일부라도 fallback으로 사용
    if not titles:
        print("[info] OCR와 매칭되는 seed가 없어 seed_terms 일부를 fallback으로 사용합니다.")
        for seed in seed_terms:
            s_norm = normalize_title_token(seed)
            if is_valid_wiki_title(s_norm):
                titles.add(s_norm)
                if len(titles) >= MAX_WIKI_PAGES_GLOBAL:
                    break

    titles_list = sorted(titles, key=lambda s: (-len(s), s))
    print(f"[info] 최종 Wikipedia 검색 시드: {titles_list}")
    return titles_list


# ========== 5) Wikipedia 검색 + fetch + 요약 + 캐시 ==========

def wiki_search_title(query: str) -> Optional[str]:
    """
    MediaWiki API를 사용해 ja.wikipedia.org에서 query로 검색하고,
    가장 상단 검색 결과의 제목을 반환.
    결과가 없으면 None.
    """
    query = query.strip()
    if not query:
        return None

    api_url = "https://ja.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "utf8": 1,
    }

    headers = {
        "User-Agent": "RAG-Helper/1.0 (example@example.com)"
    }

    try:
        r = requests.get(api_url, params=params, headers=headers, timeout=10)
        r.raise_for_status()
        data = r.json()
        hits = data.get("query", {}).get("search", [])
        if not hits:
            return None
        title = hits[0].get("title")
        return title
    except Exception as e:
        print(f"[warn] wiki_search_title 失敗 (query='{query}'): {e}")
        return None


def split_title_into_subterms(title: str) -> List[str]:
    """
    'パターン認識と機械学習' 같은 긴 seed를
    ['パターン認識', '機械学習'] 형태의 서브 용어들로 쪼갠다.
    조사/접속사/구두점을 기준으로 분리한 뒤, is_valid_wiki_title로 필터링.
    """
    t = normalize_title_token(title)
    if not t:
        return []

    parts = re.split(r"(?:と|や|および|及び)|[・･/／,，、\s]+", t)
    subterms: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if is_valid_wiki_title(p) and p not in subterms:
            subterms.append(p)
    return subterms


def fetch_wiki_title_and_text(url: str, max_chars: int = 6000) -> Tuple[str, str, str]:
    print(f"[info] Wikipedia 페이지 GET: {url}")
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

    if len(text) < 400:
        raise RuntimeError(f"本文が短すぎます ({len(text)}文字): {final_url}")

    if len(text) > max_chars:
        print(f"[info] 本文 {len(text)}字 → {max_chars}字にトリム")
    return title, final_url, text[:max_chars]


def summarize_if_long_with_ollama(text: str, target_len: int = 2000) -> str:
    if len(text) <= target_len:
        return text

    system_prompt = (
        "あなたは日本語のチューターです。"
        "以下のWikipedia本文を重要点中心に**日本語のMarkdown**で要約してください。"
        "専門用語は保持しつつ、冗長さを減らして箇条書き主体でまとめてください。"
        "ただし、見出し語だけを機械的に繰り返さないでください。"
    )
    user_content = "[本文]\n" + text

    summary = ollama_chat_with_fallback(
        system_prompt=system_prompt,
        user_content=user_content,
    )
    return summary.strip()


def get_wiki_summary_for_title(title: str) -> Optional[Dict[str, str]]:
    """
    제목 문자열 → 캐시 확인 → 위키 검색 API로 canonical title 결정 →
    /wiki/<canonical title> 페이지 fetch → 요약 or None

    - 먼저 전체 title로 검색
    - 실패 시 split_title_into_subterms(title)로 얻은 서브 용어들로 다시 검색
    """
    global WIKI_CACHE
    if title in WIKI_CACHE:
        return WIKI_CACHE[title]

    base_url = "https://ja.wikipedia.org/wiki/"
    import urllib.parse

    search_candidates: List[str] = [title]
    subterms = split_title_into_subterms(title)
    search_candidates.extend(subterms)

    tried: Set[str] = set()

    for q in search_candidates:
        q_norm = q.strip()
        if not q_norm or q_norm in tried:
            continue
        tried.add(q_norm)

        print(f"[info] Wiki search candidate: '{q_norm}'")
        canonical = wiki_search_title(q_norm)
        if not canonical:
            print(f"[info]  '{q_norm}' に対する検索結果なし")
            continue

        try:
            url = base_url + urllib.parse.quote(canonical)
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
            print(f"[warn] Wiki取得失敗 (canonical='{canonical}' from '{q_norm}'): {e}")
            continue

    print(f"[info] タイトル '{title}' に対して有効なWikipediaページを取得できませんでした。")
    WIKI_CACHE[title] = None
    return None


def build_wiki_summaries_from_titles(titles: List[str]) -> List[Dict[str, str]]:
    wiki_summaries: List[Dict[str, str]] = []
    for title in titles:
        if len(wiki_summaries) >= MAX_WIKI_PAGES_GLOBAL:
            break
        info = get_wiki_summary_for_title(title)
        if info is not None:
            wiki_summaries.append(info)
    print(f"[info] 최종 위키 요약 개수: {len(wiki_summaries)}")
    if not wiki_summaries:
        print("[info] Wiki 요약이 하나도 없어, 이번 교정은 PPT 컨텍스트만으로 수행됩니다.")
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


# ========== 6) LLaMA를 사용한 OCR 교정 ==========

# --- (참고용) 단일 행 교정 함수: 현재 파이프라인에서는 사용하지 않지만 남겨둠 ---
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
        "次は日本語で行われる授業中の黒板のOCR結果です。\n"
        "このOCR結果について、明らかな誤認識と思われる箇所のみを修正してください。\n"
        "ただし、それらは『候補の集合』であり、どれか1つの表題語に機械的に合わせる必要はありません。\n\n"
        "[OCR文字列]\n"
        f"{ocr_text}\n\n"
    )
    if meta_str:
        user_content += "[メタ情報]\n" + meta_str + "\n\n"

    wiki_block = format_wiki_contexts_for_prompt(wiki_summaries)
    if wiki_block:
        user_content += (
            "(参考用)\n"
            "以下には、この授業で扱われうる主題や関連概念の概要が列挙されています。\n"
            "各項目は互いに同じ重みの参考情報であり、必ずしもこのOCR行の『正解』を直接示すものではありません。\n\n"
            + wiki_block + "\n"
        )

    system_prompt = (
        "あなたは日本語のOCR補正を行う『関数』です。\n"
        "入力として与えられたOCR文字列を、必要な場合のみ最小限の修正を加えて返します。\n"
        "あなたはチャットボットではありません。説明やコメントは一切出力してはいけません。\n"
        "\n"
        "【目的】\n"
        "- 入力されたOCR文字列の明らかな誤認識だけを修正し、自然な文字列にする。\n"
        "- 語の追加・削除・言い換えは、講義文脈や日本語として不自然な場合のみ必要最低限に行う。\n"
        "\n"
        "【禁止事項】\n"
        "- 「特に修正すべき箇所が見当たりません」「このままの状態で出力します」など、\n"
        "  修正不要であることを説明する文章を出力すること。\n"
        "- 「〜を修正すると以下になります」「修正結果は次のとおりです」など、\n"
        "  解説や案内文を出力すること。\n"
        "- 箇条書き、見出し、Markdown記号(#, -, *)、括弧内コメントを出力すること。\n"
        "\n"
        "【補正時のルール】\n"
        "- 数式だと判断される文は、latex形式に修正すること。\n"
        "- 1つの文としてまとまらない複数の単語の間は、改行を入れること。この行いによって文の数が変動しても、大丈夫です。"
        "- 講義概要Markdownに存在しない単語は、任意で修正を行わないでください。"
        "【出力仕様（厳守）】\n"
        "- 出力は**1行のみ**とし、その1行が「最終的なテキスト」であること。\n"
        "- 改行文字(\\n)を含めてはいけません。必ず1行で完結させてください。\n"
        "- 説明・前置き・コメント・ラベルは一切付けず、テキスト本体だけ를返してください。\n"
        "- 修正が不要な場合は、入力のOCR文字列をそのまま1行で返してください。\n"
    )

    raw_reply = ollama_chat_with_fallback(
        system_prompt=system_prompt,
        user_content=user_content,
    )
    raw_reply = raw_reply.strip()

    final_text = postprocess_llama_output(ocr_text, raw_reply)
    return final_text


def postprocess_llama_output(ocr_text: str, raw_reply: str) -> str:
    """
    LLaMA가 반환한 raw_reply에서 최종 텍스트만 뽑아내는 후처리 (단일 행용).

    - 여러 줄이 섞여 있으면, 각 줄 중에서 원래 OCR 문자열과
      가장 비슷한 줄만 선택.
    - 선택된 줄이 OCR과 너무 동떨어져 있으면,
      "설명만 있고 정답이 없는" 패턴으로 보고, 원본 OCR을 그대로 사용.
    - 전형적인 '설명문' 패턴(修正すべき箇所が見当たりません 等)을 포함하면 원본으로 롤백.
    """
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
    for pat in meta_patterns:
        if pat in raw:
            return ocr_text

    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return ocr_text

    best_line = None
    best_sim = -1.0

    for ln in lines:
        tmp = ln.lstrip("#*-・> 　")
        if not tmp:
            continue
        sim = difflib.SequenceMatcher(None, ocr_text, tmp).ratio()
        if sim > best_sim:
            best_sim = sim
            best_line = tmp

    if best_line is None:
        return ocr_text

    if best_sim < 0.3:
        return ocr_text

    return best_line


# --- NEW: 여러 라인을 배치로 교정하는 함수 ---

def llama_correct_batch(
    items: List[Dict[str, Any]],
    wiki_summaries: List[Dict[str, str]],
) -> Dict[int, str]:
    """
    items: [{'id': int, 'text': str, 'score': float, 'bbox': ...}, ...]
    반환: {id: revised_text}

    - 입력 각 행을 'ID=<id>: <OCR문>' 형식으로 나열
    - 출력은 'ID=<id>\\t<교정후텍스트>' 형식 (ID별 1행)
    """
    # 사용자 프롬프트용 OCR 리스트 포맷팅
    ocr_lines = []
    for it in items:
        idx = it["id"]
        txt = (it.get("text") or "").strip()
        if not txt:
            continue
        ocr_lines.append(f"ID={idx}: {txt}")
    if not ocr_lines:
        return {}

    ocr_block = "\n".join(ocr_lines)
    wiki_block = format_wiki_contexts_for_prompt(wiki_summaries)

    user_content = (
        "次は、日本語の授業中の黒板から得られた複数行のOCR結果です。\n"
        "各行の明らかな誤認識だけを、必要最小限の範囲で修正してください。\n"
        "\n"
        "[OCR行リスト]\n"
        f"{ocr_block}\n\n"
    )
    if wiki_block:
        user_content += (
            "[参考用Wikipedia概要]\n"
            "以下は、この授業で扱われる主題や関連概念の概要です。\n"
            "各項目は等しく参考情報であり、どれか1つの表題語に機械的に合わせる必要はありません。\n\n"
            f"{wiki_block}\n"
        )

    system_prompt = (
        "あなたは日本語のOCR補正を行う『関数』です。\n"
        "入力として与えられた複数行のOCR文字列を、必要な場合のみ最小限の修正を加えて返します。\n"
        "あなたはチャットボットではありません。説明やコメントは一切出力してはいけません。\n"
        "\n"
        "【入力形式】\n"
        "- 入力は「ID=<数字>: <OCR文字列>」という形式の複数行です。\n"
        "\n"
        "【出力仕様（厳守）】\n"
        "- 入力に含まれる各IDについて、**1行ずつ**結果を出力してください。\n"
        "- 各行の形式は必ず「ID=<数字>\\t<修正後テキスト>」としてください。\n"
        "- 行頭や行末に余計な空白を入れないでください。\n"
        "- 先頭のID順は変更しても構いませんが、各IDはちょうど1回だけ出力してください。\n"
        "- 追加の説明・コメント・ラベル・箇条書き・Markdown記号(#, -, *)を出力してはいけません。\n"
        "- 修正が不要な場合は、そのIDに対して元のOCR文字列と同じテキストを出力してください。\n"
        "- 各テキストは改行(\\n)を含まない1行の文字列としてください。\n"
    )

    raw_reply = ollama_chat_with_fallback(
        system_prompt=system_prompt,
        user_content=user_content,
    ).strip()

    mapping: Dict[int, str] = {}
    for line in raw_reply.splitlines():
        line = line.strip()
        if not line:
            continue

        m = re.match(r"ID\s*=\s*(\d+)\s*\t(.*)", line)
        if not m:
            # 포맷을 어긴 줄은 무시 (필요시 디버깅용 로깅 가능)
            continue
        idx = int(m.group(1))
        txt = m.group(2).strip()
        # 양쪽에 붙은 일본어 따옴표/괄호/일반 따옴표 제거
        txt = txt.strip("『』「」\"'（）()")

        mapping[idx] = txt

    return mapping


# ========== 7) 베이스명 파싱 (단일/범위/복수) + PPT 복수개 ==========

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


def parse_names():
    ap = argparse.ArgumentParser(
        description="PPT + PaddleOCR + LLaMA(ollama) 기반 후처리 (lecture-level RAG)."
    )
    ap.add_argument(
        "-p", "--ppt", nargs="+",
        help=(
            "수업 PPT 파일 이름 또는 경로 (예: media5postmax.pptx). "
            "생략하면 ../ppt 폴더 아래의 모든 .pptx 파일을 자동으로 사용."
        )
    )
    ap.add_argument("-n", "--name",  help="단일 베이스명 (예: test7)")
    ap.add_argument("-l", "--list",  help="쉼표 리스트 (예: test1,test5,test12)")
    ap.add_argument("-r", "--range", help="범위 (예: test1:test20 또는 test1-test20)")
    args = ap.parse_args()

    # ---------- 베이스 이름 처리 ----------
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

    def _key(b: str):
        m = re.match(r"^(.*?)(\d+)$", b)
        return (m.group(1), int(m.group(2))) if m else (b, 0)

    bases = sorted(set(bases), key=_key)

    # ---------- PPT 경로 처리 (복수 + 자동 전체 읽기) ----------
    ppt_paths: List[Path] = []

    if args.ppt:
        for ppt_arg in args.ppt:
            ppt_path = Path(ppt_arg)
            if not ppt_path.is_absolute():
                candidate1 = PPT_DIR / ppt_arg
                candidate2 = BASE / ppt_arg
                if candidate1.exists():
                    ppt_path = candidate1
                elif candidate2.exists():
                    ppt_path = candidate2
            ppt_path = ppt_path.resolve()
            if not ppt_path.exists():
                raise FileNotFoundError(f"PPT 파일을 찾을 수 없습니다: {ppt_path}")
            ppt_paths.append(ppt_path)
    else:
        if not PPT_DIR.exists():
            raise FileNotFoundError(f"ppt 디렉토리가 없습니다: {PPT_DIR}")
        found = sorted(PPT_DIR.glob("*.pptx"))
        if not found:
            raise FileNotFoundError(f"../ppt 아래에서 .pptx 파일을 하나도 찾지 못했습니다: {PPT_DIR}")
        ppt_paths = [p.resolve() for p in found]

    return ppt_paths, bases


# ========== 8) 한 베이스 처리 (Wiki 컨텍스트는 공통) ==========

def process_one_base(
    base_name: str,
    items: List[Dict[str, Any]],
    wiki_summaries_global: List[Dict[str, str]],
) -> None:
    if not items:
        print(f"⚠️ {base_name}: OCR 항목이 비어 있음 → 스킵")
        return

    output_json_path = LLAMARAG_DIR / f"{base_name}_llamarag.json"

    # 1) high / low 분리
    high_conf_items: List[Dict[str, Any]] = []
    low_conf_items: List[Dict[str, Any]] = []
    for it in items:
        score = float(it.get("score", 0.0))
        if score >= CONF_THRESH_CORRECT:
            high_conf_items.append(it)
        else:
            low_conf_items.append(it)

    # 2) low_conf_items 를 배치 단위로 LLaMA에 보내기
    revised_map: Dict[int, str] = {}
    if low_conf_items:
        for i in range(0, len(low_conf_items), BATCH_SIZE):
            batch = low_conf_items[i:i+BATCH_SIZE]
            try:
                batch_map = llama_correct_batch(batch, wiki_summaries_global)
                revised_map.update(batch_map)
            except Exception as e:
                print(f"[warn] LLaMA 배치補正失敗 ({base_name} batch {i}): {e}")
                # 이 배치는 실패 → 이 배치의 라인들은 아래에서 원본을 그대로 사용

    # 3) 최종 결과 조립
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
            revised = revised_map.get(idx, text)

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

    print(f"✅ {base_name}: {len(rag_items)} 행 → {output_json_path}")


# ========== 9) main: PPT 여러 개 → seed → 위키 → OCR 교정 ==========

def main():
    ppt_paths, bases = parse_names()
    print(f"[info] PPT 파일들:")
    for p in ppt_paths:
        print(f"   - {p}")
    print(f"[info] 총 {len(bases)}개 베이스 처리 예정: {', '.join(bases)}")

    # 1) PPT 여러 개에서 텍스트 추출 + 결합 → seed terms 생성
    combined_ppt_texts: List[str] = []
    for ppt_path in ppt_paths:
        txt = extract_text_from_pptx(ppt_path)
        print(f"[info] PPT '{ppt_path.name}' 텍스트 길이: {len(txt)}")
        if txt.strip():
            combined_ppt_texts.append(f"# {ppt_path.name}\n\n{txt}")

    ppt_text = "\n\n---\n\n".join(combined_ppt_texts)
    print(f"[info] 결합된 PPT 텍스트 총 길이: {len(ppt_text)}")

    seed_terms = extract_seed_terms_from_ppt_text(ppt_text)
    if not seed_terms:
        print("[warn] seed_terms 없음 → 위키 기반 RAG 없이 진행될 수 있습니다.")

    # 2) 모든 베이스의 OCR items 로드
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
            print(f"[info] {b}: {len(items)} 행 로드 완료")
        except Exception as e:
            print(f"❌ {b}: OCR JSON 로드 실패 → 스킵: {e}")
            base_to_items[b] = []

    if not all_items:
        print("❌ 유효한 OCR 항목이 하나도 없습니다. 종료합니다.")
        return

    # 3) seed_terms + OCR 전체에서 Wikipedia 검색 시드 생성
    wiki_titles = build_wiki_titles_from_seed_and_ocr(seed_terms, all_items)

    # 4) 시드를 바탕으로 Wikipedia 요약(지식 priors) 생성
    wiki_summaries_global = build_wiki_summaries_from_titles(wiki_titles)

    # 5) 각 베이스별로 동일한 Wiki 컨텍스트를 이용해 교정 수행
    for b in bases:
        items = base_to_items.get(b, [])
        process_one_base(b, items, wiki_summaries_global)

    print("\n✅ 모든 베이스 처리 완료")


if __name__ == "__main__":
    main()
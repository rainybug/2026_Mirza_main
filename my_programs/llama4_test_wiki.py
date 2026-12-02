# -*- coding: utf-8 -*-
"""
test_wiki_summary_ollama.py

- 복수의 Wikipedia 페이지를 가져와서
- Ollama(llama4-scout 우선, 안 되면 fallback)로 Markdown 요약을 생성하고
- 우리가 post-OCR 보정에서 쓰는 것과 동일한 형식의
  "Wiki 컨텍스트 블록"을 만들고 출력 + 저장하는 테스트용 스크립트.

사용 예:
  # 기본 URL 리스트(WIKI_URLS) 사용
  python test_wiki_summary_ollama.py

  # URL 하나만 지정해서 테스트
  python test_wiki_summary_ollama.py --url https://ja.wikipedia.org/wiki/パターン認識

  # 여러 URL을 쉼표 구분으로 지정
  python test_wiki_summary_ollama.py --urls https://ja.wikipedia.org/wiki/パターン認識,https://ja.wikipedia.org/wiki/機械学習
"""

import argparse
import re
from pathlib import Path
from typing import Optional, List, Dict

import requests
from bs4 import BeautifulSoup


# ===== 설정 =====

# Ollama HTTP 엔드포인트
OLLAMA_URL = "http://localhost:11434/api/chat"

# 모델 우선순위
MODEL_PRIMARY = "llama3.2:latest"
MODEL_FALLBACK = "llama3"   # 없으면 llama3 등으로 바꿔도 됨

# 기본 Wikipedia URL 리스트 (옵션으로 안 주면 이걸 사용)
WIKI_URLS_DEFAULT: List[str] = [
    "https://ja.wikipedia.org/wiki/パターン認識",
    "https://ja.wikipedia.org/wiki/機械学習",
    "https://ja.wikipedia.org/wiki/ニューラルネットワーク",
]

WIKI_MAX_CHARS = 8000
WIKI_SUMMARY_TARGET = 2000


# ===== Ollama 유틸 =====

def ollama_chat(
    model: str,
    system_prompt: str,
    user_content: str,
    url: str = OLLAMA_URL,
) -> str:
    """
    Ollama /api/chat 호출 (stream=False).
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
    return data["message"]["content"]


def ollama_chat_with_fallback(system_prompt: str, user_content: str) -> str:
    """
    llama4-scout → 실패 시 fallback 모델 순서로 시도.
    """
    last_err: Optional[Exception] = None
    for model in (MODEL_PRIMARY, MODEL_FALLBACK):
        if not model:
            continue
        try:
            print(f"[info] Ollama 모델 '{model}'로 요약 시도 중...")
            return ollama_chat(model=model, system_prompt=system_prompt, user_content=user_content)
        except Exception as e:
            print(f"[warn] 모델 '{model}' 호출 실패: {e}")
            last_err = e
    raise RuntimeError(f"Ollama 호출 실패 (primary={MODEL_PRIMARY}, fallback={MODEL_FALLBACK}): {last_err}")


# ===== Wikipedia 텍스트 가져오기 & 요약 (복수 URL) =====

def fetch_wiki_title_and_text(url: str, max_chars: int = 6000) -> (str, str):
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


def summarize_if_long_with_ollama(text: str, target_len: int = 2000) -> str:
    """
    텍스트가 target_len보다 길면 Ollama로 요약, 아니면 그대로 사용.
    """
    if len(text) <= target_len:
        print(f"[info] テキスト長 {len(text)} 文字 → 要約せずにそのまま使用します。")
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


def build_wiki_summaries(urls: List[str]) -> List[Dict]:
    """
    여러 Wikipedia URL을 받아서:
    [
      {"title": ..., "url": ..., "summary": ...},
      ...
    ]
    형태의 리스트를 만든다.
    """
    results: List[Dict] = []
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


def format_wiki_contexts_for_prompt(wiki_summaries: List[Dict]) -> str:
    """
    LLM 프롬프트용 Wiki 컨텍스트 문자열 생성.
    각 항목을 번호+제목 형태로 구분해서 붙인다.
    (post-OCR 보정 코드에서 그대로 재사용 가능한 형식)
    """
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


# ===== main =====

def main():
    ap = argparse.ArgumentParser(description="Wikipedia → Ollama Markdown 요약(복수URL) 테스트")
    ap.add_argument(
        "--url",
        help="단일 Wikipedia URL. 여러 개 지정하면 누적 (--url A --url B ...).",
        action="append",
    )
    ap.add_argument(
        "--urls",
        help="쉼표 구분 Wikipedia URL 리스트 (예: URL1,URL2,URL3)",
    )
    args = ap.parse_args()

    # URL 목록 구성
    urls: List[str] = []
    if args.url:
        urls.extend(args.url)
    if args.urls:
        urls.extend(
            [u.strip() for u in args.urls.split(",") if u.strip()]
        )

    if not urls:
        urls = WIKI_URLS_DEFAULT
        print(f"[info] 인자가 없으므로 기본 URL 리스트 사용: {urls}")
    else:
        print(f"[info] CLI에서 지정된 URL 리스트 사용: {urls}")

    # Wikipedia 요약 생성
    wiki_summaries = build_wiki_summaries(urls)
    combined_md = format_wiki_contexts_for_prompt(wiki_summaries)

    print("\n========== [결합된 Wiki Markdown 컨텍스트] ==========\n")
    print(combined_md)
    print("\n===================================================\n")

    # 실행 파일 기준 ../results/sum/wiki_summary_test.md 에 저장
    base_dir = Path(__file__).resolve().parent
    out_path = (base_dir / "../results/sum/wiki_summary_test.md").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(combined_md, encoding="utf-8")
    print(f"[info] 요약 결과를 '{out_path}'에 저장했습니다.")


if __name__ == "__main__":
    main()

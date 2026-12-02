# -*- coding: utf-8 -*-
"""
ppt_paddle_llama_postcorrection.py

파이프라인 요약 (Wiki 없음 버전)
-------------------------------
1. ../ppt 아래의 모든 PPTX(또는 -p로 지정한 PPTX들)를 읽어 텍스트 추출
2. 추출된 텍스트 전체를 LLaMA(ollama)에 보내, 일본어 Markdown 요약(강의 요약 컨텍스트) 생성
3. PaddleOCR JSON(../pad_js/{base}.json)을 읽어 각 텍스트 라인/박스와 신뢰도(score)를 확보
4. 신뢰도가 충분히 높은 라인(score>=0.90)은 그대로 사용
5. 신뢰도가 낮은 라인만 강의 요약 Markdown을 "지식 priors"로 넘겨 LLaMA로 교정
6. 결과를 ../llamarag/{base}_llamarag.json 으로 저장

전제
----
- Ollama 서버가 로컬에서 실행 중 (기본: http://localhost:11434)
- 모델: llama4-scout 우선, 안 되면 llama3.1 등 fallback
- PaddleOCR 결과 JSON은 ../pad_js/{base}.json 형식 (rec_texts/rec_scores/rec_boxes 사용)
- 수업 PPT는 ../ppt/*.pptx 에 존재한다고 가정 (또는 -p로 개별 지정 가능)

필요 라이브러리
---------------
pip install python-pptx requests
"""

from __future__ import annotations

import os
import re
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import difflib

import requests
from pptx import Presentation  # python-pptx

# ========= 0) 기본 설정 =========

OLLAMA_URL = "http://localhost:11434/api/chat"

MODEL_PRIMARY  = "llama4:scout"
MODEL_FALLBACK = "llama3.2:latest"

CONF_THRESH_CORRECT        = 0.90     # 이 이상이면 교정 없이 사용
MAX_PPT_CHARS_PER_FILE     = 8000     # PPT 하나에서 추출할 텍스트 상한
MAX_LECTURE_TEXT_FOR_SUM   = 16000    # 전체 텍스트가 이보다 길면 요약
LECTURE_SUMMARY_TARGET_LEN = 3000     # 최종 강의 요약 길이 목표(문자 수 기준)

BASE        = Path(__file__).resolve().parent
PPT_DIR     = (BASE / "../ppt").resolve()
PAD_JS_DIR  = (BASE / "../pad_js").resolve()
LLAMARAG_DIR = (BASE / "../llamarag").resolve()


# ========= 1) Ollama 유틸 =========

def ollama_chat(
    model: str,
    system_prompt: str,
    user_content: str,
    url: str = OLLAMA_URL,
) -> str:
    """
    Ollama chat API simple wrapper.
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_content},
        ],
        "stream": False,
    }
    resp = requests.post(url, json=payload, timeout=180)
    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"]


def ollama_chat_with_fallback(system_prompt: str, user_content: str) -> str:
    """
    MODEL_PRIMARY가 실패하면 MODEL_FALLBACK로 재시도.
    """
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


# ========= 2) PPTX 텍스트 추출 & 강의 요약 =========

def extract_text_from_pptx(ppt_path: Path) -> str:
    """
    PPTX 파일에서 모든 슬라이드 텍스트를 추출해 하나의 문자열로 반환.
    각 파일당 텍스트 길이는 MAX_PPT_CHARS_PER_FILE로 제한.
    """
    prs = Presentation(str(ppt_path))
    chunks: List[str] = []

    for slide_idx, slide in enumerate(prs.slides, start=1):
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                txt = shape.text.strip()
                if txt:
                    chunks.append(f"[スライド{slide_idx}]\n{txt}")

    full_text = "\n\n".join(chunks)
    if len(full_text) > MAX_PPT_CHARS_PER_FILE:
        print(f"[info] PPT({ppt_path.name}) 텍스트 {len(full_text)}자 → {MAX_PPT_CHARS_PER_FILE}자로 절단")
        full_text = full_text[:MAX_PPT_CHARS_PER_FILE]
    return full_text


def summarize_lecture_text_with_ollama(raw_text: str, target_len: int) -> str:
    """
    PPT 여러 개에서 모은 원본 텍스트(raw_text)를
    일본어 Markdown 강의 요약으로 압축.
    """
    system_prompt = (
        "あなたは日本語教育のサポートを行う講義要約アシスタントです。\n"
        "以下の講義用スライドから抽出したテキストを読み、"
        "重要な概念・定義・式・例を中心に、日本語のMarkdown形式で簡潔にまとめてください。\n"
        "\n"
        "【出力要件】\n"
        "- 日本語のMarkdownで出力すること（見出し・箇条書きを適度に使用）。\n"
        "- 数式や記号は可能な範囲で保持すること。\n"
        "- 冗長な文章や重複は削り、外国人学習者が内容を把握しやすいように整理すること。\n"
        "- 字数の目安はおおよそ"
        f"{target_len}文字前後だが、多少の増減は許容される。\n"
    )
    user_content = "[講義スライドから抽出したテキスト]\n" + raw_text

    summary = ollama_chat_with_fallback(system_prompt=system_prompt, user_content=user_content)
    return summary.strip()


def build_lecture_context_markdown(ppt_paths: List[Path]) -> str:
    """
    여러 PPTX 파일에서 텍스트를 추출해 하나의 '강의 요약 Markdown'을 생성.
    1) 각 PPT 텍스트 추출 → 결합
    2) 너무 길면 summarize_lecture_text_with_ollama()로 요약
    3) 길지 않으면 원문을 그대로 사용(단, 여전히 Markdown 포맷은 아니지만
       요약 프롬프트를 거치지 않고 raw context로 넘길 수 있음)
    """
    combined_chunks: List[str] = []
    for ppt_path in ppt_paths:
        txt = extract_text_from_pptx(ppt_path)
        print(f"[info] PPT '{ppt_path.name}' 텍스트 길이: {len(txt)}")
        if txt.strip():
            combined_chunks.append(f"# {ppt_path.name}\n\n{txt}")

    if not combined_chunks:
        print("[warn] PPT에서 텍스트를 하나도 추출하지 못했습니다. 강의 컨텍스트 없이 진행합니다.")
        return ""

    combined = "\n\n---\n\n".join(combined_chunks)
    print(f"[info] 결합된 PPT 텍스트 총 길이: {len(combined)}")

    if len(combined) > MAX_LECTURE_TEXT_FOR_SUM:
        print(f"[info] 결합 텍스트가 길어서 요약 수행 → target ~{LECTURE_SUMMARY_TARGET_LEN}자")
        summary_md = summarize_lecture_text_with_ollama(
            raw_text=combined,
            target_len=LECTURE_SUMMARY_TARGET_LEN,
        )
        print(f"[info] 강의 요약 Markdown 길이: {len(summary_md)}")
        return summary_md
    else:
        # 길지 않다면 요약하지 않고 원문 텍스트를 그대로 컨텍스트로 사용
        print("[info] 결합 텍스트가 충분히 짧으므로, 요약 없이 원문 텍스트를 컨텍스트로 사용합니다.")
        return combined


# ========= 3) PaddleOCR JSON 로딩 =========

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


# ========= 4) LLaMA를 사용한 OCR 교정 =========

def llama_correct_text_with_lecture_context(
    ocr_text: str,
    score: Optional[float],
    bbox: Any,
    lecture_context_md: str,
) -> str:
    """
    강의 요약 Markdown(lecture_context_md)을 priors로 사용해,
    OCR 결과(ocr_text)를 교정.
    """
    meta_lines = []
    if score is not None:
        meta_lines.append(f"信頼度スコア (0~1): {score:.3f}")
    if bbox is not None:
        meta_lines.append(f"バウンディングボックス情報: {bbox}")
    meta_str = "\n".join(meta_lines)

    user_content = (
        "次のOCR結果について、明らかな誤認識と思われる箇所のみを修正してください。\n"
        "以下の[講義概要Markdown]は、この授業全体の内容を要約したものです。\n"
        "この文脈を参考にしつつ、文字の誤認識・用語のゆがみなどを自然な形に整えてください。\n\n"
        "[OCR文字列]\n"
        f"{ocr_text}\n\n"
    )
    if meta_str:
        user_content += "[メタ情報]\n" + meta_str + "\n\n"

    if lecture_context_md.strip():
        user_content += (
            "[講義概要Markdown（参考用）]\n"
            "以下は、スライドや板書などから抽出した講義の内容を要約したものです。\n"
            "用語の候補や数式表現の参考として利用してください。\n\n"
            + lecture_context_md + "\n"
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
    "- 説明・前置き・コメント・ラベルは一切付けず、テキスト本体だけを返してください。\n"
    "- 修正が不要な場合は、入力のOCR文字列をそのまま1行で返してください。\n"
    )

    raw_reply = ollama_chat_with_fallback(
        system_prompt=system_prompt,
        user_content=user_content,
    )
    raw_reply = raw_reply.strip()

    # 🔹 여기서 후처리로 정답 텍스트만 추출
    final_text = postprocess_llama_output(ocr_text, raw_reply)
    return final_text

def postprocess_llama_output(ocr_text: str, raw_reply: str) -> str:
    """
    LLaMA가 반환한 raw_reply에서 최종 텍스트만 뽑아내는 후처리.

    - 여러 줄이 섞여 있으면, 각 줄 중에서 원래 OCR 문자열과
      가장 비슷한 줄만 선택.
    - 선택된 줄이 OCR과 너무 동떨어져 있으면,
      "설명만 있고 정답이 없는" 패턴으로 보고, 원본 OCR을 그대로 사용.
    - 전형적인 '설명문' 패턴(修正すべき箇所が見当たりません 等)을 포함하면 원본으로 롤백.
    """

    if not raw_reply:
        return ocr_text

    raw = raw_reply.strip()

    # 1) 자주 나오는 메타 문구가 포함되어 있으면 → 수정 포기, 원본 유지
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
            # 이런 경우는 그냥 "수정하지 않는다"로 간주
            return ocr_text

    # 2) 여러 줄이 섞여 있을 수 있으므로, 줄 단위로 분리
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return ocr_text

    # 3) 각 줄과 원본 OCR 사이의 유사도(SequenceMatcher) 측정
    best_line = None
    best_sim = -1.0

    for ln in lines:
        # Markdown 헤더/불릿 등은 우선 살짝 제거
        tmp = ln.lstrip("#*-・> 　")
        if not tmp:
            continue
        # 문자 수준 유사도 (0~1)
        sim = difflib.SequenceMatcher(None, ocr_text, tmp).ratio()
        if sim > best_sim:
            best_sim = sim
            best_line = tmp

    if best_line is None:
        return ocr_text

    # 4) 유사도가 너무 낮으면, 이건 '설명만 있는 답변'일 가능성이 높음 → 원본 유지
    #    (임계값은 경험적으로 0.3~0.5 사이에서 조정 가능)
    if best_sim < 0.3:
        # 로그 찍어보면 튜닝에 도움 됨
        # print(f"[debug] best_sim={best_sim:.3f} too low, fallback to OCR")
        return ocr_text

    return best_line


# ========= 5) 베이스명 파싱 (단일/범위/복수) + PPT 자동 검색 =========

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
        description="PPT + PaddleOCR + LLaMA(ollama) 기반 후처리 (강의요약 RAG, Wiki 없음)."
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

    # --- 베이스 처리 ---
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

    # --- PPT 경로 처리 ---
    ppt_paths: List[Path] = []
    if args.ppt:
        # 유저 지정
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
        # -p 생략: ../ppt 아래 모든 pptx 사용
        if not PPT_DIR.exists():
            raise FileNotFoundError(f"ppt 디렉토리가 없습니다: {PPT_DIR}")
        found = sorted(PPT_DIR.glob("*.pptx"))
        if not found:
            raise FileNotFoundError(f"../ppt 아래에서 .pptx 파일을 하나도 찾지 못했습니다: {PPT_DIR}")
        ppt_paths = [p.resolve() for p in found]

    return ppt_paths, bases


# ========= 6) 한 베이스 처리 =========

def process_one_base(
    base_name: str,
    lecture_context_md: str,
) -> None:
    input_json_path  = PAD_JS_DIR / f"{base_name}_res.json"
    output_json_path = LLAMARAG_DIR / f"{base_name}_llamarag.json"

    if not input_json_path.exists():
        print(f"⚠️ {base_name}: OCR JSON 없음 → 스킵 ({input_json_path})")
        return

    try:
        items = load_paddle_items(input_json_path)
    except Exception as e:
        print(f"❌ {base_name}: OCR JSON 로드 실패 → 스킵: {e}")
        return

    if not items:
        print(f"⚠️ {base_name}: OCR 항목이 비어 있음 → 스킵")
        return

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
                revised = llama_correct_text_with_lecture_context(
                    ocr_text=text,
                    score=score,
                    bbox=bbox,
                    lecture_context_md=lecture_context_md,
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

    print(f"✅ {base_name}: {len(rag_items)} 행 → {output_json_path}")


# ========= 7) main =========

def main():
    ppt_paths, bases = parse_names()
    print(f"[info] PPT 파일들:")
    for p in ppt_paths:
        print(f"   - {p}")
    print(f"[info] 총 {len(bases)}개 베이스 처리 예정: {', '.join(bases)}")

    # 1) PPT → 강의 요약 Markdown(lecture_context_md)
    lecture_context_md = build_lecture_context_markdown(ppt_paths)
    if lecture_context_md:
        print("[info] 강의 컨텍스트(요약/원문) 준비 완료")
    else:
        print("[warn] 강의 컨텍스트가 비어 있음 → 완전한 RAG 없이 OCR 교정 시도")

    # 2) 각 베이스별로 동일한 강의 컨텍스트를 이용해 교정 수행
    for b in bases:
        process_one_base(b, lecture_context_md)

    print("\n✅ 모든 베이스 처리 완료")


if __name__ == "__main__":
    main()

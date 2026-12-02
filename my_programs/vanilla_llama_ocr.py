# vanilla_llama_ocr.py
# -*- coding: utf-8 -*-
"""
Vanilla LLaMA Vision OCR (Ollama /api/chat 버전)

- 입력: ../test_image/{base}.jpg / .png / .jpeg (기본 경로)
- 출력: ../llama_ocr/{base}_llama_ocr.json

JSON 포맷 (예):
{
  "image_path": "...",
  "model": "llava:latest",
  "items": [
    { "id": 0, "text": "パターン認識と学習", "bbox": null, "confidence": null },
    { "id": 1, "text": "目標",               "bbox": null, "confidence": null }
  ]
}

※ bbox/신뢰도는 vanilla OCR baseline이라 일단 사용하지 않음.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests
import cv2
import numpy as np

# ===== 0) 기본 설정 =====

BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = (BASE_DIR / "../test_image").resolve()
OUT_DIR = (BASE_DIR / "../llama_ocr").resolve()

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"

MODEL_PRIMARY = "llama3.2-vision"       # vision 지원 모델
MODEL_FALLBACK = "llava:latest"   # 설치되어 있다면 사용, 없으면 무시


# ===== 1) 유틸 =====

def safe_imread(path: Path) -> Optional[np.ndarray]:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def image_to_base64_jpeg(img_bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("이미지 인코딩 실패")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def strip_code_fences(s: str) -> str:
    """
    LLaMA가 ```json ... ``` 으로 감싸줄 경우를 대비해서,
    코드펜스 제거 후 안의 내용만 반환.
    """
    s = s.strip()
    # ```json ... ``` 패턴
    fence_match = re.search(r"```(?:json)?\s*(.+?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    # 그냥 { ... } 만 있는 경우: 앞뒤 잡소리 제거용
    brace_match = re.search(r"(\{.*\})", s, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(1).strip()
    return s


# ===== 2) Ollama vision (/api/chat) 호출 =====

def llama_vision_ocr_json(image_b64_url: str) -> Dict[str, Any]:
    """
    Ollama /api/chat 로 비전 모델을 호출하여,
    특정 JSON 포맷으로 OCR 결과를 받아온다.

    기대하는 LLM 출력 형태:

    {
      "items": [
        { "id": 0, "text": "...." },
        { "id": 1, "text": "...." }
      ]
    }
    """
    system_prompt = (
        "あなたは日本語のOCRエンジンです。\n"
        "与えられた画像（黒板やスライドなど）の中の文字を読み取り、"
        "行ごとにテキストを抽出してください。\n\n"
        "【重要な制約】\n"
        "- 出力は必ず **JSON 1オブジェクト** のみ。\n"
        "- 形式は次のようにしてください:\n"
        "  {\n"
        "    \"items\": [\n"
        "      {\"id\": 0, \"text\": \"1行目のテキスト\"},\n"
        "      {\"id\": 1, \"text\": \"2行目のテキスト\"}\n"
        "    ]\n"
        "  }\n"
        "- 各 id は 0 から始まる連番にしてください。\n"
        "- 各 text は **その行の文字列だけ** を含め、説明文などは絶対に書かないでください。\n"
        "- JSON以外の文章やコメント、Markdown記法（```など）は出力してはいけません。\n"
    )

    user_prompt = (
        "この画像に写っているテキストを、行ごとに抽出してください。\n"
        "空行は無視して構いませんが、文章として意味がある単位ごとに分割し、idを振ってください。\n"
        "必ず前述のJSONフォーマットだけを返してください。"
    )

    # 🔴 여기가 핵심 수정: content 를 '문자열'로, 이미지는 마크다운으로 포함
    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_prompt + "\n\n画像: ![image](" + image_b64_url + ")",
        },
    ]

    last_err: Optional[Exception] = None

    for model in (MODEL_PRIMARY, MODEL_FALLBACK):
        if not model:
            continue

        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
        }

        print(f"[info]  Ollama vision 모델 '{model}' 에 OCR 요청 중...")
        try:
            resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=240)
            if resp.status_code != 200:
                print("[debug] status:", resp.status_code)
                print("[debug] body:", resp.text[:500])
                resp.raise_for_status()

            data = resp.json()
            content = data.get("message", {}).get("content", "")
            content = strip_code_fences(content)

            try:
                obj = json.loads(content)
            except json.JSONDecodeError as je:
                print("[debug] LLaMA 응답(JSON 아님):", content[:300])
                raise RuntimeError(f"JSON 파싱 실패: {je}") from je

            if not isinstance(obj, dict) or "items" not in obj:
                raise RuntimeError(f"예상과 다른 JSON 구조: {obj!r}")

            return obj

        except Exception as e:
            print(f"[warn]  모델 '{model}' 호출/파싱 실패: {e}")
            last_err = e

    raise RuntimeError(f"Ollama vision OCR 실패: {last_err}")



# ===== 3) 베이스명 처리 (단일/범위/복수) =====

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


def parse_bases() -> List[str]:
    ap = argparse.ArgumentParser(
        description="Vanilla LLaMA Vision OCR (이미지 → JSON)."
    )
    ap.add_argument("-n", "--name", help="단일 베이스명 (예: test7)")
    ap.add_argument("-l", "--list", help="쉼표 리스트 (예: test1,test5,test12)")
    ap.add_argument("-r", "--range", help="범위 (예: test1:test20 또는 test1-test20)")
    args = ap.parse_args()

    bases: List[str] = []

    if args.range:
        bases.extend(expand_range(args.range))
    if args.list:
        bases.extend([
            Path(s.strip()).stem
            for s in args.list.split(",") if s.strip()
        ])
    if args.name:
        bases.append(Path(args.name.strip()).stem)

    if not bases:
        s = input("베이스명(예: test3) 또는 범위(예: test1:test20) 입력: ").strip()
        if ":" in s or "-" in s:
            bases = expand_range(s)
        else:
            bases = [Path(s).stem]

    # 중복 제거 + 숫자 기준 정렬
    def _key(b: str):
        m = re.match(r"^(.*?)(\d+)$", b)
        return (m.group(1), int(m.group(2))) if m else (b, 0)

    bases = sorted(set(bases), key=_key)
    return bases


def find_image_path(base: str) -> Optional[Path]:
    """
    ../test_image/{base}.(jpg|png|jpeg)를 우선 탐색.
    """
    for ext in (".jpg", ".jpeg", ".png"):
        p = IMG_DIR / f"{base}{ext}"
        if p.exists():
            return p
    return None


# ===== 4) 한 베이스 처리 =====

def process_one_base(base: str) -> None:
    img_path = find_image_path(base)
    if img_path is None:
        print(f"⚠️ {base}: 이미지 파일을 찾지 못했습니다 (../test_image/{base}.jpg|png|jpeg)")
        return

    img = safe_imread(img_path)
    if img is None:
        print(f"❌ {base}: 이미지 로드 실패: {img_path}")
        return

    h, w = img.shape[:2]
    print(f"\n=== [베이스: {base}] ===")
    print(f"[info] 이미지 로드 완료: {img_path.name} (w={w}, h={h})")

    img_b64_url = image_to_base64_jpeg(img, quality=85)

    # LLaMA에 OCR 요청
    ocr_obj = llama_vision_ocr_json(img_b64_url)

    # items를 정규화 (bbox, confidence 필드 추가)
    items = ocr_obj.get("items", [])
    norm_items = []
    for i, it in enumerate(items):
        text = (it.get("text") or "").strip()
        if not text:
            continue
        norm_items.append({
            "id": int(it.get("id", i)),
            "text": text,
            "bbox": None,          # vanilla OCR baseline이라 일단 없음
            "confidence": None,    # 신뢰도도 없음
        })

    out = {
        "image_path": str(img_path.resolve()),
        "model": ocr_obj.get("model", MODEL_PRIMARY),
        "items": norm_items,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{base}_llama_ocr.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"✅ {base}: {len(norm_items)} 행 → {out_path}")


# ===== 5) main =====

def main():
    bases = parse_bases()
    print(f"[info] 총 {len(bases)}개 베이스 처리 예정: {', '.join(bases)}")
    for b in bases:
        process_one_base(b)
    print("\n✅ 모든 베이스 처리 완료")


if __name__ == "__main__":
    main()

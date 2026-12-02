#!/usr/bin/env python3 
# -*- coding: utf-8 -*-
"""
extract_texts_cli.py  (zero-padding robust, PaddleOCR対応版)

입력 모드
  -n test1                # 단일
  -r test1:test20         # 범위
  -l test1,test3,test5    # 복수(콤마 구분)

규칙
  OCR JSON : ../js/{base}_gt.json          -> PaddleOCR "rec_texts" (또는 fallback "text")
             -> ../results/ocr/result{N}_ocr.txt
  GPT JSON : ../rag/{base}_gptrag.json     -> "revised_text"
             (fallback ../rag/{base}_rag.json)
             -> ../results/gpt/result{N}_gpt.txt

변경점
  - 0패딩 유무와 폭(1~4자리)을 모두 시도하여 실제 파일을 탐색
  - OCR는 paddleOCR의 "rec_texts" 리스트를 우선 사용
  - 결과 파일 인덱스는 선행 0 제거 (ex. test01 -> result1_*.txt)
"""

from typing import List, Tuple, Iterable, Optional, Set
import argparse
import json
import re
from pathlib import Path

# ---------------------------
# 공용 유틸
# ---------------------------
def read_file_text(p: Path) -> str:
    return p.read_text(encoding="utf-8")

def extract_via_regex(raw: str, key: str) -> List[str]:
    # "key": "...." 패턴 추출 (따옴표 안의 한 줄 문자열)
    pattern = rf'"{re.escape(key)}"\s*:\s*"([^"]+)"'
    return re.findall(pattern, raw)

def extract_json_safely(p: Path, field: str) -> List[str]:
    """
    JSON이 dict/리스트/중첩 구조여도 field 값을 모두 수집.
    {"items":[{"text":...,"revised_text":...}, ...]} 형태 포함.
    파싱 실패/미존재 시 정규식 폴백.
    (값이 문자열인 경우만 수집)
    """
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return extract_via_regex(read_file_text(p), field)

    results: List[str] = []
    def walk(x):
        if isinstance(x, dict):
            if field in x and isinstance(x[field], str):
                results.append(x[field])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(obj)
    return results or extract_via_regex(read_file_text(p), field)

def write_lines(out_path: Path, lines: List[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")

def split_name(name: str) -> Tuple[str, str, str]:
    """
    'prefix + digits + suffix'로 분해. 예: 'test12' -> ('test', '12', '')
    숫자가 없으면 ('name', '', '') 반환.
    """
    m = re.match(r"^(.*?)(\d+)(.*?)$", name)
    if not m:
        return name, "", ""
    return m.group(1), m.group(2), m.group(3)

def numeric_core(num_str: str) -> str:
    """선행 0 제거: '001' -> '1'; 빈 문자열/0만 있으면 '0'"""
    if not num_str:
        return ""
    try:
        return str(int(num_str))
    except ValueError:
        return num_str

def all_numeric_variants(prefix: str, digits: str, suffix: str) -> List[str]:
    """
    파일 탐색용 base_name 후보 생성 (우선순위):
      1) 원본 그대로 (prefix+digits+suffix)
      2) 선행 0 제거(core)
      3) core를 0패딩 (짧은 것부터 -> 긴 것까지)
    """
    if digits == "":
        return [prefix + suffix]

    out = []
    raw = prefix + digits + suffix
    out.append(raw)

    core = numeric_core(digits)  # '01' -> '1'
    if core:
        cand = prefix + core + suffix
        if cand not in out:
            out.append(cand)

        for w in range(1, 5):  # 1~4
            cand = prefix + core.zfill(w) + suffix
            if cand not in out:
                out.append(cand)

    return out

def resolve_first_existing(candidates: Iterable[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None

def expand_range(rng: str) -> List[str]:
    """
    'start:end' 형식. 예: 'test1:test20'
    시작/끝의 prefix와 suffix가 동일해야 하며, 숫자만 증가.
    * 여기서는 0패딩 보존 여부와 무관하게 '논리 범위'만 확장.
    * 실제 파일 접근은 process_one()에서 변형을 모두 시도.
    """
    if ":" not in rng:
        raise ValueError("범위는 start:end 형식이어야 합니다 (예: test1:test20).")
    a, b = rng.split(":", 1)
    p1, n1, s1 = split_name(a.strip())
    p2, n2, s2 = split_name(b.strip())
    if not n1 or not n2:
        raise ValueError("범위의 시작/끝 이름에서 숫자를 찾지 못했습니다.")
    if p1 != p2 or s1 != s2:
        raise ValueError(f"접두/접미가 다릅니다: '{a}' vs '{b}'")
    i1, i2 = int(n1), int(n2)
    if i1 > i2:
        i1, i2 = i2, i1
    # 여기서는 '논리 이름'은 무조건 무패딩으로 생성
    base_names = [f"{p1}{i}{s1}" for i in range(i1, i2 + 1)]
    return base_names

# ---------------------------
# PaddleOCR용 OCR 추출 함수
# ---------------------------

def extract_paddleocr_texts(p: Path) -> List[str]:
    """
    PaddleOCR 3.x가 save_to_json으로 출력한 JSON에서 텍스트들을 추출.
    주로 "rec_texts": ["...", "..."] 형식을 대상으로 함.
      - rec_texts가 여러 군데 있을 수도 있으니 전체를 순회하며 수집
      - rec_texts가 없으면, 예전 포맷("text")도 fallback으로 시도
    """
    raw = read_file_text(p)
    try:
        obj = json.loads(raw)
    except Exception:
        # JSON 파싱 실패 시, 마지막 수단으로 정규식으로 rec_texts에서 문자열만 뽑기
        # "rec_texts": ["a","b","c"] 패턴
        pattern = r'"rec_texts"\s*:\s*\[(.*?)\]'
        matches = re.findall(pattern, raw, flags=re.DOTALL)
        results: List[str] = []
        for m in matches:
            # 대괄호 안에서 "..." 들만 다시 추출
            inner = re.findall(r'"([^"]+)"', m)
            results.extend(inner)
        return results

    texts: List[str] = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "rec_texts" and isinstance(v, list):
                    for item in v:
                        if isinstance(item, str):
                            texts.append(item)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(obj)

    # rec_texts가 하나도 없으면, 예전 포맷("text")도 시도
    if not texts:
        texts = extract_json_safely(p, "text")
    return texts

# ---------------------------
# 핵심 처리
# ---------------------------
def process_one(base_name: str, base_dir: Path, modes: Set[str]) -> None:
    """
    base_name (예: 'test1' 또는 'test01') 하나에 대해 OCR/GPT/Llama 텍스트 파일 생성.
    실제 JSON 찾을 때는 0패딩 유무/폭의 모든 변형을 시도한다.
    modes: {"ocr", "gpt", "llama"} 중 필요한 것만 포함.
    """
    prefix, digits, suffix = split_name(base_name)
    variants = all_numeric_variants(prefix, digits, suffix)  # 이름 변형들

    # OCR JSON 후보들
    ocr_candidates = [
        (base_dir / f"../pad_js/{bn}_res.json").resolve()
        for bn in variants
    ]
    # GPT JSON 후보들 (_gptrag 우선, 없으면 _rag)
    gpt_candidates_gptrag = [
        (base_dir / f"../gptrag/{bn}_gptrag.json").resolve()
        for bn in variants
    ]
    gpt_candidates_rag = [
        (base_dir / f"../gptrag/{bn}_rag.json").resolve()
        for bn in variants
    ]
    # llama JSON 후보들
    llama_candidates_llamarag = [
        (base_dir / f"../llamarag/{bn}_llamarag.json").resolve()
        for bn in variants
    ]
    llama_candidates_rag = [
        (base_dir / f"../llamarag/{bn}_rag.json").resolve()
        for bn in variants
    ]
    
    # Gemini JSON 후보들
    """
    gemini_candidates_pptwikirag = [
        (base_dir / f"../geminirag/{bn}_gemini_llamapolicy_pptwiki.json").resolve()
        for bn in variants
    ]
    """
    gemini_candidates_geminirag = [
        (base_dir / f"../geminirag/{bn}_geminirag.json").resolve()
        for bn in variants
    ]
    gemini_candidates_rag = [
        (base_dir / f"../geminirag/{bn}_rag.json").resolve()
        for bn in variants
    ]
    
    ocr_json_path = resolve_first_existing(ocr_candidates)
    gpt_json_path = resolve_first_existing(gpt_candidates_gptrag) or resolve_first_existing(gpt_candidates_rag)
    llama_json_path = resolve_first_existing(llama_candidates_llamarag) or resolve_first_existing(llama_candidates_rag)
    gemini_json_path = resolve_first_existing(gemini_candidates_geminirag) or resolve_first_existing(gemini_candidates_rag)

    # 결과 파일 인덱스: 선행 0 제거
    idx_digits = numeric_core(digits) if digits else ""
    idx = idx_digits if idx_digits else base_name  # 숫자 없으면 전체 이름 사용
    out_ocr = (base_dir / f"../results/pad/result{idx}_pad.txt").resolve()
    out_gpt = (base_dir / f"../results/gpt/result{idx}_gpt.txt").resolve()
    out_llama = (base_dir / f"../results/llama/result{idx}_llama.txt").resolve()
    out_gemini = (base_dir / f"../results/gemini/result{idx}_gemini.txt").resolve()
    # ====== OCR 추출 ======
    if "ocr" in modes:
        if ocr_json_path is not None:
            ocr_lines = extract_paddleocr_texts(ocr_json_path)
            write_lines(out_ocr, ocr_lines)
            print(f"✅ [{base_name}] OCR {len(ocr_lines)}줄 → {out_ocr}  (src: {ocr_json_path.name})")
        else:
            hint = ", ".join(p.name for p in ocr_candidates[:2])
            print(f"❌ [{base_name}] OCR JSON 미존재 (예: {hint})")
    else:
        print(f"⏭️ [{base_name}] OCR 스킵 (mode 설정)")

    # ====== GPT 추출 ======
    if "gpt" in modes:
        if gpt_json_path is not None:
            gpt_lines = extract_json_safely(gpt_json_path, "revised_text")
            write_lines(out_gpt, gpt_lines)
            print(f"✅ [{base_name}] GPT {len(gpt_lines)}줄 → {out_gpt}  (src: {gpt_json_path.name})")
        else:
            hint_g = ", ".join(p.name for p in (gpt_candidates_gptrag[:1] + gpt_candidates_rag[:1]))
            print(f"⚠️ [{base_name}] GPT JSON 미존재 (예: {hint_g})")
    else:
        print(f"⏭️ [{base_name}] GPT 스킵 (mode 설정)")
        
    # ====== Llama 추출 ======
    if "llama" in modes:
        if llama_json_path is not None:
            # BUG 수정: gpt_json_path가 아니라 llama_json_path에서 읽기
            llama_lines = extract_json_safely(llama_json_path, "revised_text")
            write_lines(out_llama, llama_lines)
            print(f"✅ [{base_name}] Llama {len(llama_lines)}줄 → {out_llama}  (src: {llama_json_path.name})")
        else:
            hint_l = ", ".join(p.name for p in (llama_candidates_llamarag[:1] + llama_candidates_rag[:1]))
            print(f"⚠️ [{base_name}] Llama JSON 미존재 (예: {hint_l})")
    else:
        print(f"⏭️ [{base_name}] Llama 스킵 (mode 설정)")
        
    # ====== Gemini 추출 ======
    if "gemini" in modes:
        if gemini_json_path is not None:
            gemini_lines = extract_json_safely(gemini_json_path, "revised_text")
            write_lines(out_gemini, gemini_lines)
            print(f"✅ [{base_name}] Gemini {len(gemini_lines)}줄 → {out_gemini}  (src: {gemini_json_path.name})")
        else:
            hint_l = ", ".join(p.name for p in (gemini_candidates_pptwikirag[:1] + gemini_candidates_geminirag[:1] + gemini_candidates_rag[:1]))
            print(f"⚠️ [{base_name}] Gemini JSON 미존재 (예: {hint_l})")
    else:
        print(f"⏭️ [{base_name}] Gemini 스킵 (mode 설정)")

# ---------------------------
# CLI
# ---------------------------
def main():
    ap = argparse.ArgumentParser(
        description="OCR/GPT/Llama/Gemini json에서 텍스트를 추출해 txt로 저장 (단일/범위/복수 입력)."
    )
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("-n", "--name", help="단일 입력 (예: test1)")
    grp.add_argument("-r", "--range", help="범위 입력 (예: test1:test20)")
    grp.add_argument("-l", "--list",  help="복수 입력, 콤마 구분 (예: test1,test3,test5)")

    # 새로 추가된 모드 옵션
    ap.add_argument(
        "-m", "--mode",
        default="ocr|gpt|llama|gemini",
        help="처리할 모드 지정 (예: ocr, gpt, llama, ocr|gpt, gpt|llama 등 / 기본: ocr|gpt|llama)"
    )

    args = ap.parse_args()

    base_dir = Path(__file__).resolve().parent

    # 모드 파싱
    raw_mode = (args.mode or "").lower()
    valid_modes = {"ocr", "gpt", "llama", "gemini"}
    modes: Set[str] = set()

    for token in raw_mode.split("|"):
        t = token.strip()
        if not t:
            continue
        if t not in valid_modes:
            ap.error(f"mode는 'ocr', 'gpt', 'llama'를 '|'로 조합해서 지정해야 합니다. (입력값: {t})")
        modes.add(t)

    if not modes:
        # 빈 문자열이 들어온 경우 대비
        modes = valid_modes

    # 타겟 목록 만들기 (논리 이름은 무패딩으로 정규화)
    targets: List[str] = []
    if args.name:
        p, d, s = split_name(args.name.strip())
        d_core = numeric_core(d)
        targets = [f"{p}{d_core}{s}" if d_core else args.name.strip()]
    elif args.range:
        targets = expand_range(args.range.strip())
    elif args.list:
        raw = [x.strip() for x in args.list.split(",") if x.strip()]
        norm = []
        for name in raw:
            p, d, s = split_name(name)
            d_core = numeric_core(d)
            norm.append(f"{p}{d_core}{s}" if d_core else name)
        targets = norm
    else:
        raise AssertionError("인자 파싱 에러")

    # 중복 제거 & 정렬(숫자 기준 정렬 시도)
    def sort_key(x: str):
        p, n, s = split_name(x)
        try:
            k = int(n) if n else -1
        except ValueError:
            k = -1
        return (p, k, s, x)

    targets = sorted(set(targets), key=sort_key)

    print(f"모드: {', '.join(sorted(modes))}")
    print(f"총 {len(targets)}개 처리: {', '.join(targets)}")
    for name in targets:
        process_one(name, base_dir, modes)

if __name__ == "__main__":
    main()

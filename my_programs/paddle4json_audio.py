#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
paddle_batch_ocr.py
- PaddleOCR 3.x (paddlex 파이프라인) 기반
- predict + save_to_img / save_to_json 사용
- 모드:
    - single : 단일 인덱스
    - range  : 연속 인덱스
    - multi  : 콤마/범위 혼합 (예: 1,3,5-7)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger
from paddleocr import PaddleOCR


# ==========================
# 설정 (필요시 여기만 수정)
# ==========================

# 원본 이미지가 들어 있는 디렉토리
IMG_DIR = Path("../test_parsed_image")

# 이미지 파일명 패턴: test{N}.jpg → test1.jpg, test2.jpg ...
IMG_PREFIX = "3_"
IMG_SUFFIX = "_img.jpg"

# 결과 이미지 / JSON 출력 디렉토리
OUT_IMG_DIR = Path("../padded_image_audio")
OUT_JSON_DIR = Path("../pad_js_audio")


# ==========================
# 유틸 함수들
# ==========================

def build_image_path(index: int) -> Path:
    """인덱스로부터 이미지 파일 경로 생성"""
    return IMG_DIR / f"{IMG_PREFIX}{index}{IMG_SUFFIX}"


def parse_multi_indices(expr: str) -> list[int]:
    """
    multi 모드용 인덱스 파서.
    예:
        "1,3,5-7"  -> [1,3,5,6,7]
        "10-12"    -> [10,11,12]
        "4"        -> [4]
    """
    result: list[int] = []
    parts = [p.strip() for p in expr.split(",") if p.strip()]
    for part in parts:
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if start > end:
                start, end = end, start
            result.extend(range(start, end + 1))
        else:
            result.append(int(part))
    # 중복 제거 + 정렬
    return sorted(set(result))


# ==========================
# OCR 핵심 처리
# ==========================

def create_ocr() -> PaddleOCR:
    """PaddleOCR 3.x 인스턴스 생성 (한 번만 만들어 재사용)"""
    logger.debug("PaddleOCR 초기화 시작")
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        # 필요하면 언어 지정 가능:
        # lang="japan",
    )
    logger.debug("PaddleOCR 초기화 완료")
    return ocr


def out_stem_without_img(img_path: Path) -> str:
    # "3_411_img" -> "3_411"
    return img_path.stem.replace("_img", "")

def run_ocr_on_image(
    ocr: PaddleOCR,
    img_path: Path,
    out_img_dir: Path,
    out_json_dir: Path,
) -> None:
    if not img_path.exists():
        logger.warning(f"이미지가 존재하지 않습니다: {img_path}")
        return

    logger.info(f"OCR 처리 시작: {img_path}")
    result = ocr.predict(input=str(img_path))

    if not result:
        logger.warning(f"OCR 결과 없음: {img_path}")
        return

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_json_dir.mkdir(parents=True, exist_ok=True)

    base = out_stem_without_img(img_path)  # "3_411"

    for k, res in enumerate(result):
        # result가 여러 개일 수도 있으니(드물지만) suffix로 구분
        suffix = "" if k == 0 else f"_{k}"

        out_img_path = out_img_dir / f"{base}{suffix}_res.jpg"
        out_json_path = out_json_dir / f"{base}{suffix}_res.json"

        # 1) 파일 경로로 직접 저장을 시도
        try:
            res.save_to_img(str(out_img_path))
            res.save_to_json(str(out_json_path))
        except TypeError:
            # 2) 만약 해당 버전이 "디렉토리만" 받는다면: 저장 후 rename
            res.save_to_img(str(out_img_dir))
            res.save_to_json(str(out_json_dir))

            # Paddle이 만든 기본 파일명을 찾아서 rename
            # (기본은 대개 "{원본stem}_res.jpg/json" 형태)
            default_img = out_img_dir / f"{img_path.stem}_res.jpg"
            default_js  = out_json_dir / f"{img_path.stem}_res.json"

            if default_img.exists():
                default_img.replace(out_img_path)
            if default_js.exists():
                default_js.replace(out_json_path)

    logger.info(f"OCR 처리 완료: {img_path}")


# ==========================
# 모드별 처리
# ==========================

def process_single(ocr: PaddleOCR, index: int) -> None:
    img_path = build_image_path(index)
    run_ocr_on_image(ocr, img_path, OUT_IMG_DIR, OUT_JSON_DIR)


def process_range(ocr: PaddleOCR, start: int, end: int) -> None:
    if start > end:
        start, end = end, start
    for i in range(start, end + 1):
        img_path = build_image_path(i)
        run_ocr_on_image(ocr, img_path, OUT_IMG_DIR, OUT_JSON_DIR)


def process_multi(ocr: PaddleOCR, expr: str) -> None:
    indices = parse_multi_indices(expr)
    for i in indices:
        img_path = build_image_path(i)
        run_ocr_on_image(ocr, img_path, OUT_IMG_DIR, OUT_JSON_DIR)


# ==========================
# 메인 (CLI)
# ==========================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="PaddleOCR 3.x - 개별/범위/복수 이미지 OCR 파이프라인"
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # single 모드
    p_single = subparsers.add_parser("single", help="단일 인덱스 처리")
    p_single.add_argument("index", type=int, help="이미지 인덱스 (예: 1 → test1.jpg)")

    # range 모드
    p_range = subparsers.add_parser("range", help="연속 인덱스 범위 처리")
    p_range.add_argument("start", type=int, help="시작 인덱스")
    p_range.add_argument("end", type=int, help="끝 인덱스 (포함)")

    # multi 모드
    p_multi = subparsers.add_parser("multi", help="복수 인덱스 처리 (콤마/범위 혼합)")
    p_multi.add_argument(
        "expr",
        type=str,
        help='예: "1,3,5-7" → test1.jpg, test3.jpg, test5~7.jpg 처리',
    )

    args = parser.parse_args()

    # logger 설정
    logger.add(
        "../logger/paddle_batch_ocr.log",
        format="[{time:HH.mm:ss}] <lvl>{message}</lvl>",
        level="DEBUG",
        enqueue=True,
    )

    ocr = create_ocr()

    if args.mode == "single":
        process_single(ocr, args.index)
    elif args.mode == "range":
        process_range(ocr, args.start, args.end)
    elif args.mode == "multi":
        process_multi(ocr, args.expr)
    else:
        parser.error(f"알 수 없는 모드: {args.mode}")

    logger.remove()


if __name__ == "__main__":
    main()

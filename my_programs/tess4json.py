import cv2
from PIL import Image
import numpy as np
import pytesseract
import matplotlib.pyplot as plt
import json
import os

import sys, os, getpass, pytesseract, pathlib
print("user     :", getpass.getuser())
print("python   :", sys.executable)
print("module   :", pytesseract.__file__)
print("readable :", os.access(pytesseract.__file__, os.R_OK))
print("writable :", os.access(pytesseract.__file__, os.W_OK))
print("pkg_dir  :", pathlib.Path(pytesseract.__file__).parent)
print("dir_w    :", os.access(pathlib.Path(pytesseract.__file__).parent, os.W_OK))

# Tesseract 실행 경로 (필요 시 수정)
pytesseract.pytesseract.tesseract_cmd = r'/data1/takelab/takelab-heon/.local/lib/python3.10/site-packages/pytesseract'

# OCR 대상 이미지 경로
image_path = '../test_image/test1.jpg'  # <- 여기에 실제 이미지 경로 지정
img = cv2.imread(image_path)

# 그레이스케일 변환
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 명암 반전 (흰 글씨 강조)
inverted = cv2.bitwise_not(gray)

# 적응형 이진화
adaptive = cv2.adaptiveThreshold(inverted, 255,
                                 cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, 15, 10)

# 모폴로지로 노이즈 제거 + 글자 강조
kernel = np.ones((1, 1), np.uint8)
morphed = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN, kernel)
morphed = cv2.medianBlur(morphed, 3)

# OCR 설정: 일본어 + 수직 레이아웃 대응
custom_config = r'--oem 3 --psm 11 -l jpn'
text = pytesseract.image_to_string(morphed, config=custom_config)

# 전처리 이미지 출력
plt.imshow(morphed, cmap='gray')
plt.title("Enhanced Preprocessing Result")
plt.axis('off')
plt.show()

text.strip()


# morphed를 받아 이진화 처리
ret, bin_img = cv2.threshold(morphed, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# 문장 병합용 팽창 처리
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5))
dilated = cv2.dilate(bin_img, kernel, iterations=1)

# 외곽선 추출
contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 결과 저장 준비
results = []
debug_img = img.copy()

for idx, contour in enumerate(contours):
    x, y, w, h = cv2.boundingRect(contour)
    if w < 50 or h < 20:  # 노이즈 제거
        continue

    roi = img[y:y+h, x:x+w]

    # OCR 실행 (단어별 신뢰도 포함)
    data = pytesseract.image_to_data(roi, lang='jpn+eng', config='--psm 6', output_type=pytesseract.Output.DICT)

    # 추출된 단어들 결합
    words = [word for word in data['text'] if word.strip() != '']
    text = ' '.join(words).strip()

    if len(text) == 0:
        continue

    # 신뢰도 계산
    confidences = [int(conf) for conf in data['conf'] if conf != '-1']
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

    text_id = f"text_{idx}"

    # 사각형 + 텍스트 ID만 시각화
    cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(debug_img, text_id, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    results.append({
        "id": text_id,
        "bbox": [x, y, x + w, y + h],
        "text": text,
        "confidence": round(avg_conf, 2),  # ✅ 추가된 정확도 정보
        "type": "text",
        "role": "sentence"
    })

# JSON 저장
json_path = "../js/" + os.path.splitext(os.path.basename(image_path))[0] + '_gt.json'
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump({"items": results}, f, indent=2, ensure_ascii=False)
print(f"✅ JSON saved to: {json_path}")

# 시각화 이미지 저장
debug_img_path = "../debug_img/" + os.path.splitext(os.path.basename(image_path))[0] + '_cropped.jpg'
cv2.imwrite(debug_img_path, debug_img)
print(f"🖼️ Visualized image saved to: {debug_img_path}")
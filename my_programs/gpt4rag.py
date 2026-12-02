import json
import os 
from pptx import Presentation
from openai import OpenAI

# 최신 OpenAI 클라이언트 초기화
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
GPT_MODEL = "gpt-5"


image_path = '../test_image/test2.jpg'
pptx_path = "../ppt/patt1.pptx"  # 입력받은 PPTX 파일명
input_json_path = "../js/" + os.path.splitext(os.path.basename(image_path))[0] + '_gt.json'
output_json_path = "../rag/" + os.path.splitext(os.path.basename(image_path))[0] + '_rag.json'
wiki_url = "https://ja.wikipedia.org/wiki/パターン認識"

# ==========================
# 1. PPTX 파일을 읽어 슬라이드 텍스트 추출
# ==========================
def extract_slide_text(pptx_file):
    prs = Presentation(pptx_file)
    texts = []
    for i, slide in enumerate(prs.slides):
        slide_text = []
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                clean_text = shape.text.strip()
                if clean_text:
                    slide_text.append(clean_text)
        if slide_text:
            texts.append(f"■ Slide {i+1}\n" + "\n".join(slide_text))
    return "\n\n".join(texts)

slide_raw_text = extract_slide_text(pptx_path)

# ==========================
# 2. GPT로 슬라이드 요약 (마크다운)
# ==========================
summary_prompt = f"""
あなたは、PPTスライドを簡潔にマークダウン形式で要約するAIです。
以下の授業スライドを読んで、重要な内容を箇条書きでマークダウン形式で要約してください。

[スライド全文]:
{slide_raw_text}
"""

try:
    response = client.chat.completions.create(
        model=GPT_MODEL,
        messages=[{"role": "user", "content": summary_prompt}],
        temperature=0.3
    )
    slide_context = response.choices[0].message.content.strip()
except Exception as e:
    print(f"❌ 슬라이드 요약 오류: {e}")
    slide_context = slide_raw_text  # 실패 시 원문 사용

# ==========================
# 3. OCR JSON 로드 및 RAG 수행
# ==========================
with open(input_json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

rag_results = []
confidence_threshold = 80

for item in data["items"]:
    text_id = item["id"]
    original_text = item["text"]
    conf = item.get("confidence", 100)
    bbox = item["bbox"]

    if conf >= confidence_threshold:
        revised_text = original_text
    else:
        rag_prompt = f"""
あなたは、画像から抽出された文を、以下の授業スライドとWikipediaの情報を基に正しく補正する日本語教師AIです。

[OCRで抽出された文]:
{original_text}

[授業スライド内容（要約）]:
{slide_context}

[参考Wikipediaリンク]:
{wiki_url}

この文が授業で正しく使われる形になるよう、意味を維持しつつ正しい文に直してください。既に正しい場合はそのまま返してください。
"""
        try:
            response = client.chat.completions.create(
                model=GPT_MODEL,
                messages=[{"role": "user", "content": rag_prompt}],
                temperature=0.3
            )
            revised_text = response.choices[0].message.content.strip()
        except Exception as e:
            print(f"❌ 오류: {text_id} - {e}")
            revised_text = original_text

    rag_results.append({
        "id": text_id,
        "bbox": bbox,
        "ocr_text": original_text,
        "revised_text": revised_text,
        "confidence": conf,
        "type": "text",
        "role": "sentence"
    })

# ==========================
# 4. 결과 저장
# ==========================
with open(output_json_path, 'w', encoding='utf-8') as f:
    json.dump({"items": rag_results}, f, indent=2, ensure_ascii=False)

print(f"✅ RAG 결과 저장 완료: {output_json_path}")
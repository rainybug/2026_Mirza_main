import json
import os
from pptx import Presentation
import os, sys, time, pathlib

print(f"[RUN MARKER] {time.time()}", flush=True)
print(f"__file__ = {globals().get('__file__')}", flush=True)
print(f"cwd      = {os.getcwd()}\npython   = {sys.executable}", flush=True)

# 선택 1) python-ollama 패키지 사용 (권장)
# pip install ollama
USE_OLLAMA_LIB = True

MODEL_NAME = "llama4:scout"  # Ollama에 등록된 모델 이름(커스텀 빌드/태그 가능)
CONFIDENCE_THRESHOLD = 80

image_path = '../test_image/test1.jpg'
pptx_path = "../ppt/patt1.pptx"
input_json_path = "../js/" + os.path.splitext(os.path.basename(image_path))[0] + '_gt.json'
output_json_path = "../rag/" + os.path.splitext(os.path.basename(image_path))[0] + '_rag.json'
wiki_url = "https://ja.wikipedia.org/wiki/パターン認識"


# ==========================
# 0. LLM 호출 유틸 (ollama lib or REST)
# ==========================
def _chat_via_ollama_lib(prompt: str, temperature: float = 0.3) -> str:
    import ollama
    resp = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a concise Japanese academic assistant."},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": temperature},
    )
    return resp["message"]["content"].strip()

def _chat_via_ollama_rest(prompt: str, temperature: float = 0.3) -> str:
    import requests
    base = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    url = f"{base}/api/chat"
    payload = {
        "model": MODEL_NAME,
        "stream": False,
        "messages": [
            {"role": "system", "content": "You are a concise Japanese academic assistant."},
            {"role": "user", "content": prompt},
        ],
        "options": {"temperature": temperature},
    }
    r = requests.post(url, json=payload, timeout=180)
    r.raise_for_status()
    data = r.json()
    return data["message"]["content"].strip()

def llm_chat(prompt: str, temperature: float = 0.3) -> str:
    try:
        if USE_OLLAMA_LIB:
            return _chat_via_ollama_lib(prompt, temperature)
        else:
            return _chat_via_ollama_rest(prompt, temperature)
    except Exception as e:
        # 실패 시 간단한 폴백
        print(f"[LLM ERROR] {e}")
        return ""


# ==========================
# 1. PPTX 파일 → 슬라이드 텍스트 추출
# ==========================
def extract_slide_text(pptx_file: str) -> str:
    prs = Presentation(pptx_file)
    texts = []
    for i, slide in enumerate(prs.slides):
        slide_text = []
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                t = (shape.text or "").strip()
                if t:
                    slide_text.append(t)
        if slide_text:
            texts.append(f"■ Slide {i+1}\n" + "\n".join(slide_text))
    return "\n\n".join(texts)

slide_raw_text = extract_slide_text(pptx_path)

# ==========================
# 2. 슬라이드 요약(마크다운) - 길이 보호용 청크 요약
# ==========================
def chunk(text: str, size: int = 2000):
    for i in range(0, len(text), size):
        yield text[i:i+size]

def summarize_to_markdown(long_text: str) -> str:
    partial_summaries = []
    for idx, part in enumerate(chunk(long_text, 2000), 1):
        prompt = f"""
あなたはPPTスライドの要約アシスタントです。
次のスライド断片を**日本語のMarkdown**で簡潔に要約してください。
- 箇条書き主体
- 数式/キーワードはそのまま保持
- スライドの観点（講義の目標・定義・式・手順・例）を分けて整理

[スライド断片 {idx}]:
{part}
"""
        s = llm_chat(prompt, temperature=0.2)
        if s:
            partial_summaries.append(s)

    # 부분 요약을 최종 통합 요약으로 한 번 더 압축
    merged = "\n\n---\n\n".join(partial_summaries) if partial_summaries else long_text
    final_prompt = f"""
以下の部分要約を**日本語のMarkdown**で統合し、重複を減らして講義ノートのように整理してください。
- 見出し（##）と箇条書きを活用
- 重要な式・定義・条件はコードブロックや数式のまま残す
- 冗長表現は短く

[部分要約の集合]:
{merged}
"""
    final_summary = llm_chat(final_prompt, temperature=0.2)
    return final_summary or merged

slide_context = summarize_to_markdown(slide_raw_text)

# ==========================
# 3. OCR JSON 로드 & 신뢰도 기반 RAG 보정
# ==========================
with open(input_json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

rag_results = []

for item in data.get("items", []):
    text_id = item["id"]
    original_text = item.get("text", "")
    conf = item.get("confidence", 100)
    bbox = item["bbox"]

    if conf >= CONFIDENCE_THRESHOLD:
        revised_text = original_text
    else:
        rag_prompt = f"""
あなたは、日本語の**パターン学習の授業**用OCR補正アシスタントです。
下記のOCR結果は誤認識を含む可能性があります。授業スライドの要約とWikipediaリンクを文脈として参照し、
**意味を崩さず**、**正確で自然な単語や文**に直してください。
すでに正しければそのまま返してください。
間違っていた場合、直した結果を返してください。

[OCRで抽出された文]
{original_text}

[授業スライド要約(Markdown)]
{slide_context}

[参考Wikipediaリンク]
{wiki_url}
"""
        revised_text = llm_chat(rag_prompt, temperature=0.2) or original_text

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
os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
with open(output_json_path, 'w', encoding='utf-8') as f:
    json.dump({"items": rag_results}, f, indent=2, ensure_ascii=False)

print(f"✅ RAG 结果保存: {output_json_path}")
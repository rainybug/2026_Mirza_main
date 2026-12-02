# -*- coding: utf-8 -*-
"""
Llama4 + 画像クロップ + Wikipedia要約(RAG)
- OCR低信頼テキストだけ補正
- bboxで切り出した画像をLlamaに同送
- Wikipediaリンク本文を取得→Markdown要約して文脈として利用
"""
import os, sys, time, json, io, base64, re
from pathlib import Path
from typing import Tuple, Union, List, Dict
from PIL import Image

print(f"[RUN MARKER] {time.time()}", flush=True)
print(f"__file__ = {globals().get('__file__')}", flush=True)
print(f"cwd      = {os.getcwd()}\npython   = {sys.executable}", flush=True)

# ==========================
# 設定
# ==========================
USE_OLLAMA_LIB = True            # python-ollama を使う / RESTにフォールバック可
MODEL_NAME = "llama4:scout"      # 画像入力対応のLlama4(ollama)モデルを指定
CONFIDENCE_THRESHOLD = 80

BASE = Path(__file__).resolve().parent if globals().get("__file__") else Path(os.getcwd())
image_path = (BASE / "../test_image/test2.jpg").resolve()
input_json_path  = (BASE / f"../js/{image_path.stem}_gt.json").resolve()
output_json_path = (BASE / f"../rag/{image_path.stem}_llamarag.json").resolve()

wiki_url = "https://ja.wikipedia.org/wiki/パターン認識"  # 任意の参照URL
SYSTEM_PROMPT = "You are a concise Japanese academic assistant."

# ==========================
# LLM 呼び出し (ollama)
# ==========================
def _chat_via_ollama_lib(prompt: str, images_b64: List[str] = None, temperature: float = 0.2) -> str:
    import ollama
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    user_msg: Dict[str, Union[str, List[str]]] = {"role": "user", "content": prompt}
    if images_b64:
        user_msg["images"] = images_b64
    msgs.append(user_msg)
    resp = ollama.chat(
        model=MODEL_NAME,
        messages=msgs,
        options={"temperature": temperature},
    )
    return (resp.get("message", {}).get("content") or "").strip()

def _chat_via_ollama_rest(prompt: str, images_b64: List[str] = None, temperature: float = 0.2) -> str:
    import requests
    base = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    url = f"{base}/api/chat"
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    user_msg: Dict[str, Union[str, List[str]]] = {"role": "user", "content": prompt}
    if images_b64:
        user_msg["images"] = images_b64
    msgs.append(user_msg)
    payload = {
        "model": MODEL_NAME,
        "stream": False,
        "messages": msgs,
        "options": {"temperature": temperature},
    }
    r = requests.post(url, json=payload, timeout=180)
    r.raise_for_status()
    data = r.json()
    return (data.get("message", {}).get("content") or "").strip()

def llm_chat(prompt: str, images_b64: List[str] = None, temperature: float = 0.2) -> str:
    try:
        if USE_OLLAMA_LIB:
            return _chat_via_ollama_lib(prompt, images_b64, temperature)
        else:
            return _chat_via_ollama_rest(prompt, images_b64, temperature)
    except Exception as e:
        print(f"[LLM ERROR] {e}", flush=True)
        return ""

# ==========================
# 画像ユーティリティ (bbox → base64)
# ==========================
def _clip(v, lo, hi):
    return max(lo, min(hi, v))

def _bbox_to_xyxy(
    bbox: Union[List[float], Dict[str, float]],
    W: int, H: int
) -> Tuple[int, int, int, int]:
    """
    bbox を (x1,y1,x2,y2) 整数ピクセル座標へ正規化。
    受け入れフォーマット:
      - [x1, y1, x2, y2]
      - [x, y, w, h]
      - {"x1":..,"y1":..,"x2":..,"y2":..}
      - {"x":..,"y":..,"w":..,"h":..}
    0~1なら正規化座標としてW/Hスケール。
    """
    def _is_norm(vals): return all(0.0 <= v <= 1.0 for v in vals)

    if isinstance(bbox, dict):
        keys = set(k.lower() for k in bbox.keys())
        if {"x1","y1","x2","y2"} <= keys:
            x1, y1, x2, y2 = (bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"])
            if _is_norm([x1,y1,x2,y2]):
                x1, y1, x2, y2 = x1*W, y1*H, x2*W, y2*H
        elif {"x","y","w","h"} <= keys:
            x, y, w, h = (bbox["x"], bbox["y"], bbox["w"], bbox["h"])
            if _is_norm([x,y,w,h]):
                x, y, w, h = x*W, y*H, w*W, h*H
            x1, y1, x2, y2 = x, y, x+w, y+h
        else:
            x1, y1, x2, y2 = 0, 0, W, H
    else:
        vals = list(bbox)
        if len(vals) == 4:
            if _is_norm(vals):
                vals = [vals[0]*W, vals[1]*H, vals[2]*W, vals[3]*H]
            x1, y1, x2, y2 = vals
            # (x,y,w,h) の可能性
            if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
                x1, y1, x2, y2 = vals[0], vals[1], vals[0]+vals[2], vals[1]+vals[3]
        else:
            x1, y1, x2, y2 = 0, 0, W, H

    x1 = int(_clip(round(x1), 0, W-1))
    y1 = int(_clip(round(y1), 0, H-1))
    x2 = int(_clip(round(x2), x1+1, W))
    y2 = int(_clip(round(y2), y1+1, H))
    return x1, y1, x2, y2

def crop_to_base64(img: Image.Image, bbox) -> str:
    W, H = img.size
    x1, y1, x2, y2 = _bbox_to_xyxy(bbox, W, H)
    crop = img.crop((x1, y1, x2, y2))
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")

# ==========================
# Wikipedia 取得 & 要約
# ==========================
def fetch_url_text(url: str, timeout: int = 15) -> str:
    """
    Wikipedia(等)の本文HTMLを取得してプレーンテキスト化(簡易)。
    """
    import requests
    from bs4 import BeautifulSoup

    headers = {
        "User-Agent": "llama-ocr-corrector/1.0 (+https://example.com; contact: user@example.com)"
    }
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
    except Exception as e:
        print(f"[WARN] fetch failed: {e}", flush=True)
        return ""

    soup = BeautifulSoup(r.text, "html.parser")

    # ja.wikipedia の本文領域を優先的に抽出
    main = soup.select_one("#mw-content-text .mw-parser-output") or soup
    # 目次・脚注・ナビボックスなどを除外
    for sel in [".toc", ".hatnote", ".navbox", ".metadata", ".reflist", ".infobox"]:
        for el in main.select(sel):
            el.decompose()

    lines: List[str] = []
    for el in main.children:
        name = getattr(el, "name", None)
        if name and re.match(r"h[2-4]", name):
            title = el.get_text(" ", strip=True)
            level = int(name[1])
            hashes = "#" * (level)  # h2→##, h3→###...
            lines.append(f"{hashes} {title}")
        elif name == "p":
            txt = el.get_text(" ", strip=True)
            if txt:
                lines.append(txt)
    text = "\n\n".join(lines)
    return text

def chunk(text: str, size: int = 2500):
    for i in range(0, len(text), size):
        yield text[i:i+size]

def summarize_wiki_to_markdown(url: str) -> str:
    """
    URL本文 → Llamaで分割要約 → 最終統合(Markdown)
    """
    raw = fetch_url_text(url)
    if not raw:
        return ""

    partial = []
    for idx, part in enumerate(chunk(raw, 2500), 1):
        prompt = f"""
以下のWikipedia本文断片を**日本語のMarkdown**で簡潔に要約してください。
- 見出し(## / ###)活用
- 箇条書き主体、重要語や式は保持
- ダブり・冗長表現は短縮

[本文断片 {idx}]
{part}
""".strip()
        s = llm_chat(prompt, temperature=0.2)
        if s:
            partial.append(s)

    merged = "\n\n---\n\n".join(partial) if partial else raw
    final_prompt = f"""
次の部分要約群を**日本語のMarkdown**で一体化し、重複を整理してください。
- 上位の見出しを活用して講義ノート風に
- キーワード/定義/式/例を明確に

[部分要約]
{merged}
""".strip()
    final = llm_chat(final_prompt, temperature=0.2)
    return final or merged

# ==========================
# 補正プロンプト
# ==========================
def build_prompt(ocr_text: str, wiki_md: str) -> str:
    return f"""
            "あなたは日本語のOCR補正アシスタントです。"
            "与えられた画像(該当箇所の切り出し)とOCR文字列、Wikipedia抜粋を参考に、"
            "誤認識を自然な日本語や英語、あるいは記号に正してください。"
            "数式・記号は可能な限り保持し、根拠なく内容を追加しないでください。"
            "あなたが補整した文は「*」で囲んでください。それ以外のところでは「*」は使わないでください。"

[参照Wikipedia要約(Markdown)]
{wiki_md}

[OCRテキスト]
{ocr_text}

[参照URL（内容取得は不要）]
{wiki_url}
""".strip()

# ==========================
# メイン処理
# ==========================
# 1) 入力と原画像
with open(input_json_path, "r", encoding="utf-8") as f:
    data = json.load(f)
image = Image.open(str(image_path)).convert("RGB")

# 2) Wikipedia要約の構築
print("[INFO] Fetching & summarizing Wikipedia...", flush=True)
wiki_md = summarize_wiki_to_markdown(wiki_url)
if not wiki_md:
    print("[WARN] Wikipedia要約が空です。RAG文脈なしで進行します。", flush=True)

# 3) アイテムごとに補正
rag_results = []
items = data.get("items", []) if isinstance(data, dict) else data

for item in items:
    text_id = item.get("id")
    original_text = item.get("text", "")
    conf = item.get("confidence", 100)
    bbox = item.get("bbox")
    revised_text = original_text

    if conf < CONFIDENCE_THRESHOLD:
        # bboxを切り出して画像をLlamaに添付
        images_b64 = []
        try:
            if bbox is not None:
                images_b64 = [crop_to_base64(image, bbox)]
            else:
                buf = io.BytesIO()
                image.save(buf, format="JPEG", quality=85)
                images_b64 = [base64.b64encode(buf.getvalue()).decode("ascii")]
        except Exception as e:
            print(f"[WARN] crop failed for id={text_id}: {e}", flush=True)

        prompt = build_prompt(original_text, wiki_md)
        out = llm_chat(prompt, images_b64=images_b64, temperature=0.2)
        if out:
            revised_text = out.strip()


    # 답변에서 *로 둘러싸인 부분을 추출
        print(revised_text)
        text = revised_text
        matches = re.findall(r"\*(.*?)\*", text)
        result = "".join(matches)

    rag_results.append({
        "id": text_id,
        "bbox": bbox,
        "ocr_text": original_text,
        "revised_text": result,
        "confidence": conf,
        "type": item.get("type", "text"),
        "role": item.get("role", "sentence"),
    })

# 4) 保存
output_json_path.parent.mkdir(parents=True, exist_ok=True)
with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump({"items": rag_results}, f, indent=2, ensure_ascii=False)
print(f"✅ RAG 結果保存: {output_json_path}", flush=True)

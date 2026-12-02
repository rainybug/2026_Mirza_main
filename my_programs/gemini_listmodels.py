import os
import google.generativeai as genai

# API 키 설정
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

# 사용 가능한 모든 모델 출력
print("--- 모든 사용 가능한 모델 리스트 ---")
for m in genai.list_models():
    print(f"이름: {m.name}")
    print(f"지원 메서드: {m.supported_generation_methods}")
    print("-" * 30)
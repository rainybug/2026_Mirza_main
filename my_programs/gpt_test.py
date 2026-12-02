import openai

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
try:
    response = client.chat.completions.create(
        model="gpt-5",
        messages=[
            {"role": "user", "content": "Hello, are you GPT-4?"}
        ]
    )
    print("GPT-4 Access: ✅ Available")
    print(response.choices[0].message.content)
except Exception as e:
    print(f"GPT-4 Access Error: ❌ {e}")
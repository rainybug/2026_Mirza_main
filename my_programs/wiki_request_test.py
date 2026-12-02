import requests

def test_search(q: str):
    api_url = "https://ja.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": q,
        "format": "json",
        "utf8": 1,
    }
    headers = {"User-Agent": "RAG-Helper/1.0 (your-email@example.com)"}
    r = requests.get(api_url, params=params, headers=headers, timeout=10)
    print("status:", r.status_code)
    print(r.text[:500])

if __name__ == "__main__":
    test_search("ニューラルネットワーク")

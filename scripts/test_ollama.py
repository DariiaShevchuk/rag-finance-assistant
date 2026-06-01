import json
import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:1.5b"


def main():
    prompt = """
Return only valid JSON.
Answer this question briefly: What is an ETF?

Use this JSON format:
{
  "answer": "...",
  "confidence": 0.0
}
"""

    body = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
    }

    response = requests.post(
        OLLAMA_URL,
        json=body,
        timeout=120,
    )

    response.raise_for_status()

    data = response.json()
    raw_text = data["response"]

    print("RAW MODEL OUTPUT:")
    print(raw_text)

    print("\nPARSED JSON:")
    parsed = json.loads(raw_text)
    print(json.dumps(parsed, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
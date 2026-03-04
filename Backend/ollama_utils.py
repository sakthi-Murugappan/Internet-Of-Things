import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

def ask_llama(prompt: str):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": "phi3",
            "prompt": prompt,
            "stream": False
        }
    )

    if response.status_code == 200:
        return response.json()["response"]
    else:
        return f"Error: {response.text}"
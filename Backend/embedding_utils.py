import requests

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"

def generate_embedding(text: str):
    response = requests.post(
        OLLAMA_EMBED_URL,
        json={
            "model": "nomic-embed-text",
            "prompt": text
        }
    )

    if response.status_code == 200:
        return response.json()["embedding"]
    else:
        raise Exception(f"Embedding error: {response.text}")
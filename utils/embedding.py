from __future__ import annotations

import os
from typing import List

import requests


def get_ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def embed_with_ollama(texts: List[str], *, model: str = None) -> List[List[float]]:
    """Return embeddings for a list of texts using Ollama's /api/embeddings."""
    base_url = get_ollama_base_url()
    model_name = model or os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    url = f"{base_url}/api/embeddings"

    vectors: List[List[float]] = []
    for text in texts:
        resp = requests.post(url, json={"model": model_name, "prompt": text}, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        vectors.append(data["embedding"])  # type: ignore[index]
    return vectors




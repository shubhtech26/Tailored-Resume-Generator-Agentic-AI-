from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from pydantic import PrivateAttr
from crewai.tools import BaseTool

from utils.embedding import embed_with_ollama
from utils.pdf_extraction import extract_text_from_pdf


def _chunk_text(text: str, max_chars: int = 900) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    for p in paragraphs:
        if len(p) <= max_chars:
            chunks.append(p)
        else:
            start = 0
            while start < len(p):
                chunks.append(p[start : start + max_chars])
                start += max_chars
    return chunks


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


@dataclass
class _DocChunk:
    idx: int
    text: str
    vector: np.ndarray


class LocalPDFSearchTool(BaseTool):
    name: str = "LocalPDFSearchTool"
    description: str = "Search a local PDF by semantic similarity using local embeddings via Ollama."
    file_path: str
    _chunks: List[_DocChunk] = PrivateAttr(default_factory=list)

    def __init__(self, *, file_path: str) -> None:
        super().__init__(file_path=str(file_path))
        text = extract_text_from_pdf(self.file_path)
        raw_chunks = _chunk_text(text)
        vectors = embed_with_ollama(raw_chunks)
        object.__setattr__(
            self,
            "_chunks",
            [
                _DocChunk(idx=i, text=chunk, vector=np.array(vec, dtype=np.float32))
                for i, (chunk, vec) in enumerate(zip(raw_chunks, vectors))
            ],
        )

    def _run(self, query: str) -> str:
        q_vec = np.array(embed_with_ollama([query])[0], dtype=np.float32)
        scored: List[Tuple[float, _DocChunk]] = []
        for ch in self._chunks:
            scored.append((_cosine_similarity(q_vec, ch.vector), ch))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:5]
        parts = []
        for score, ch in top:
            parts.append(f"[score={score:.3f} chunk={ch.idx}]\n{ch.text}\n")
        return "\n---\n".join(parts) if parts else ""



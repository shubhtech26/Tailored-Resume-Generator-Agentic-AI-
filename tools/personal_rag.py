from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from utils.embedding import embed_with_ollama
from utils.pdf_extraction import extract_text_from_pdf
from crewai.tools import BaseTool


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


@dataclass
class IndexedDoc:
    doc_id: str
    text: str
    vector: np.ndarray

def search_personal_corpus(index: List[IndexedDoc], query: str, k: int = 5) -> str:
    if not index:
        return ""
    q_vec = np.array(embed_with_ollama([query])[0], dtype=np.float32)
    scored: List[Tuple[float, IndexedDoc]] = []
    for d in index:
        scored.append((_cosine_similarity(q_vec, d.vector), d))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:k]
    result_blocks = []
    for score, doc in top:
        result_blocks.append(f"[score={score:.3f}]\n{doc.text.strip()}\n")
    return "\n---\n".join(result_blocks) if result_blocks else ""


def build_personal_index(*, resume_text: str, profile_dir: str | None = None) -> List[IndexedDoc]:
    texts: List[Tuple[str, str]] = [("resume", resume_text)]
    if profile_dir:
        p = Path(profile_dir)
        if p.exists():
            for f in p.rglob("*"):
                if f.is_file() and f.suffix.lower() in {".txt", ".md", ".pdf"}:
                    try:
                        if f.suffix.lower() == ".pdf":
                            content = extract_text_from_pdf(str(f))
                        else:
                            content = f.read_text(encoding="utf-8", errors="ignore")
                        if content.strip():
                            texts.append((f.name, content))
                    except Exception:
                        continue

    embeddings = embed_with_ollama([t for _, t in texts])
    docs: List[IndexedDoc] = []
    for (doc_id, text), vec in zip(texts, embeddings):
        docs.append(IndexedDoc(doc_id=doc_id, text=text, vector=np.array(vec, dtype=np.float32)))
    return docs


class PersonalRAGSearchTool(BaseTool):
    name: str = "PersonalRAGSearch"
    description: str = (
        "Search the user's personal corpus (resume, skills, portfolio docs) for relevant passages."
    )

    def __init__(self, *, docs: List[IndexedDoc]) -> None:
        super().__init__()
        self._docs = docs

    def _run(self, query: str) -> str:  # CrewAI's BaseTool expects _run
        return search_personal_corpus(self._docs, query)



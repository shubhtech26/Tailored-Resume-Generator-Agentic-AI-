from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pdfplumber


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Extract text from a PDF using pdfplumber, with basic cleanup."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    texts: list[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            texts.append(page_text)

    raw = "\n".join(texts)
    return clean_text(raw)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    # Collapse multiple spaces/newlines
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()




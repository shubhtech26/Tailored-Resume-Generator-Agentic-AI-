from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Set

import yaml


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _load_style_keywords(style_path: Path) -> Set[str]:
    if not style_path.exists():
        return set()
    data = yaml.safe_load(style_path.read_text(encoding="utf-8")) or {}
    kws = set([k.strip() for k in data.get("must_have_keywords", []) if isinstance(k, str)])
    return kws


def _load_lexicon(lex_path: Path) -> List[str]:
    if not lex_path.exists():
        return []
    lines = [ln.strip() for ln in lex_path.read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def _scan_keywords_from_text(text: str, lexicon: List[str]) -> Set[str]:
    text_norm = _normalize(text)
    found: Set[str] = set()
    for kw in lexicon:
        if not kw:
            continue
        pattern = re.escape(kw.lower())
        # word-ish boundary; allow symbols inside tech terms
        if re.search(rf"(?<!\w){pattern}(?!\w)", text_norm):
            found.add(kw)
    return found


def evaluate_keyword_coverage(
    *,
    jd_text: str,
    resume_markdown: str,
    project_root: Path,
) -> Dict[str, object]:
    style_path = project_root / "config" / "style.yaml"
    lex_path = project_root / "data" / "tech_keywords.txt"

    style_kws = _load_style_keywords(style_path)
    lexicon = _load_lexicon(lex_path)
    jd_kws = _scan_keywords_from_text(jd_text, lexicon)

    target = {k.lower() for k in (style_kws | jd_kws)}
    resume_norm = _normalize(resume_markdown)

    matched: List[str] = []
    missing: List[str] = []
    for kw in sorted(target):
        if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", resume_norm):
            matched.append(kw)
        else:
            missing.append(kw)

    total = len(target)
    covered = len(matched)
    pct = (covered / total * 100.0) if total else 100.0
    return {
        "total": total,
        "matched": covered,
        "percent": round(pct, 1),
        "matched_keywords": matched,
        "missing_keywords": missing,
    }



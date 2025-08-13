from __future__ import annotations

import io
import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from crew import run_resume_flow
from tools.markdown_to_pdf import convert_markdown_to_pdf
from utils.keyword_eval import evaluate_keyword_coverage


st.set_page_config(page_title="Tailored Resume Generator", page_icon="📄", layout="centered")
load_dotenv()


def ensure_provider() -> None:
    has_openai = bool(os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY"))
    # Assume Ollama default if running locally
    has_ollama = True
    if not (has_openai or has_ollama):
        st.error("No LLM provider configured. Set OPENAI_API_KEY or run Ollama locally.")
        st.stop()


st.title("Tailored Resume Generator (CrewAI)")
st.write("Upload your base resume (PDF) and a job description (PDF or paste text). Get a tailored resume PDF.")

ensure_provider()

resume_file = st.file_uploader("Base Resume (PDF)", type=["pdf"], accept_multiple_files=False)
jd_file = st.file_uploader("Job Description (PDF)", type=["pdf"], accept_multiple_files=False)
jd_text = st.text_area("Or paste JD text (optional if JD PDF uploaded)", height=180)
want_cl = st.checkbox("Also generate a cover letter", value=False)
profile_dir = st.text_input("Optional: path to a folder with your personal corpus (.pdf/.md/.txt)")

if st.button("Generate", type="primary"):
    if not resume_file:
        st.warning("Please upload a base resume PDF.")
        st.stop()
    if not jd_file and not jd_text.strip():
        st.warning("Provide a JD PDF or paste JD text.")
        st.stop()

    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path("outputs") / f"run-{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    resume_path = out_dir / "input_resume.pdf"
    with open(resume_path, "wb") as f:
        f.write(resume_file.getbuffer())

    jd_path = None
    if jd_file:
        jd_path = out_dir / "input_jd.pdf"
        with open(jd_path, "wb") as f:
            f.write(jd_file.getbuffer())

    with st.spinner("Running agents..."):
        outputs = run_resume_flow(
            resume_pdf_path=str(resume_path),
            jd_pdf_path=str(jd_path) if jd_path else None,
            jd_text=jd_text if jd_text.strip() else None,
            generate_cover_letter=want_cl,
            profile_dir=profile_dir.strip() or None,
        )

    st.subheader("Tailored Resume (Markdown)")
    st.code(outputs.resume_markdown, language="markdown")
    resume_md_path = out_dir / "tailored_resume.md"
    resume_pdf_path = out_dir / "tailored_resume.pdf"
    resume_md_path.write_text(outputs.resume_markdown, encoding="utf-8")
    convert_markdown_to_pdf(outputs.resume_markdown, str(resume_pdf_path))

    with open(resume_pdf_path, "rb") as f:
        st.download_button("Download Resume PDF", data=f, file_name="tailored_resume.pdf", mime="application/pdf")

    # Keyword coverage evaluation
    st.subheader("Keyword Coverage")
    jd_plain = jd_text if jd_text.strip() else (open(jd_path, "rb").read().decode(errors="ignore") if jd_path else "")
    try:
        coverage = evaluate_keyword_coverage(
            jd_text=jd_plain,
            resume_markdown=outputs.resume_markdown,
            project_root=Path("."),
        )
        st.write(f"Matched {coverage['matched']} / {coverage['total']} keywords ({coverage['percent']}%).")
        if coverage.get("missing_keywords"):
            st.caption("Missing:")
            st.code(
                ", ".join(coverage.get("missing_keywords", [])) or "",
                language="text",
            )
    except Exception as e:
        st.caption(f"Keyword coverage check skipped: {e}")

    if outputs.cover_letter_text:
        st.subheader("Cover Letter")
        st.text(outputs.cover_letter_text)
        cl_pdf_path = out_dir / "cover_letter.pdf"
        convert_markdown_to_pdf(outputs.cover_letter_text, str(cl_pdf_path), title="Cover Letter")
        with open(cl_pdf_path, "rb") as f:
            st.download_button("Download Cover Letter PDF", data=f, file_name="cover_letter.pdf", mime="application/pdf")



from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from rich import print as rprint

from crew import run_resume_flow
from tools.markdown_to_pdf import convert_markdown_to_pdf


app = typer.Typer(add_completion=False)


def _ensure_provider() -> None:
    # Allow OpenAI, Azure, or local providers like Ollama
    has_openai = bool(os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY"))
    has_ollama = bool(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))  # default local
    if not (has_openai or has_ollama):
        raise RuntimeError(
            "No LLM provider configured. Set OPENAI_API_KEY or run Ollama locally (default http://localhost:11434)."
        )


@app.command()
def run(
    resume: Path = typer.Option(..., exists=True, file_okay=True, dir_okay=False, readable=True, help="Path to base resume PDF"),
    jd: Optional[Path] = typer.Option(None, exists=True, file_okay=True, dir_okay=False, readable=True, help="Path to JD PDF (optional if --jd-text provided)"),
    jd_text: Optional[str] = typer.Option(None, help="JD as plain text (optional if --jd provided)"),
    output_dir: Path = typer.Option(Path("outputs"), help="Directory to store outputs"),
    cover_letter: bool = typer.Option(False, help="Also generate a cover letter"),
    profile_dir: Optional[Path] = typer.Option(None, exists=True, file_okay=False, dir_okay=True, readable=True, help="Directory with your personal corpus (.pdf/.md/.txt) for alignment"),
):
    """Generate a tailored resume (Markdown + PDF), optionally a cover letter."""
    load_dotenv()
    _ensure_provider()

    if jd is None and jd_text is None:
        raise typer.BadParameter("Provide either --jd or --jd-text")

    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = output_dir / f"run-{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    rprint("[bold green]Running Crew...[/bold green]")
    outputs = run_resume_flow(
        resume_pdf_path=str(resume.resolve()),
        jd_pdf_path=str(jd.resolve()) if jd is not None else None,
        jd_text=jd_text,
        generate_cover_letter=cover_letter,
        profile_dir=str(profile_dir.resolve()) if profile_dir is not None else None,
    )

    resume_md_path = run_dir / "tailored_resume.md"
    resume_pdf_path = run_dir / "tailored_resume.pdf"
    resume_md_path.write_text(outputs.resume_markdown, encoding="utf-8")
    convert_markdown_to_pdf(outputs.resume_markdown, str(resume_pdf_path))

    rprint(f"[bold]Saved resume:[/bold] {resume_md_path} | {resume_pdf_path}")

    if outputs.cover_letter_text:
        cl_md_path = run_dir / "cover_letter.txt"
        cl_pdf_path = run_dir / "cover_letter.pdf"
        cl_md_path.write_text(outputs.cover_letter_text, encoding="utf-8")
        # Convert to PDF via minimal Markdown conversion (treat as paragraph text)
        convert_markdown_to_pdf(outputs.cover_letter_text, str(cl_pdf_path), title="Cover Letter")
        rprint(f"[bold]Saved cover letter:[/bold] {cl_md_path} | {cl_pdf_path}")

    rprint("[bold green]Done.[/bold green]")


if __name__ == "__main__":
    app()



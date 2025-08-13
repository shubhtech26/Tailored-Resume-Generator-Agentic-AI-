from __future__ import annotations

import os
from typing import Optional

import pdfkit
from markdown import markdown


DEFAULT_CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; color: #111; }
h1, h2, h3 { margin: 0 0 8px 0; }
h1 { font-size: 22px; }
h2 { font-size: 16px; color: #333; border-bottom: 1px solid #e6e6e6; padding-bottom: 4px; }
p, li { font-size: 12px; line-height: 1.45; margin: 2px 0; }
ul { margin: 6px 0 8px 16px; padding: 0; }
.header { margin-bottom: 8px; }
.section { margin-top: 10px; }
"""


def convert_markdown_to_pdf(markdown_text: str, output_pdf_path: str, *, title: str = "Resume", css: Optional[str] = None) -> str:
    """Convert Markdown text to a PDF using pdfkit (wkhtmltopdf required).

    Returns the saved PDF path.
    """
    css_text = css or DEFAULT_CSS
    html_body = markdown(markdown_text, extensions=["extra"])  # type: ignore[arg-type]
    html = f"""
<!DOCTYPE html>
<html>
  <head>
    <meta charset=\"utf-8\" />
    <title>{title}</title>
    <style>{css_text}</style>
  </head>
  <body>
    {html_body}
  </body>
</html>
"""

    options = {
        "margin-top": "10mm",
        "margin-right": "10mm",
        "margin-bottom": "10mm",
        "margin-left": "10mm",
        "disable-smart-shrinking": None,
        "quiet": None,
    }

    try:
        os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
        pdfkit.from_string(html, output_pdf_path, options=options)  # type: ignore[arg-type]
    except OSError as exc:
        raise RuntimeError(
            "wkhtmltopdf not found. Please install it (e.g., 'brew install wkhtmltopdf' on macOS)."
        ) from exc

    return output_pdf_path




## Tailored Resume Generator (CrewAI + Streamlit)

Generate a tailored, ATS-friendly resume PDF from a base resume and a job description using an agentic AI workflow powered by CrewAI. The app:

- Extracts content from a base resume (PDF) and a job description (PDF or text)
- Analyzes and rewrites each experience using the STAR method
- Extracts key responsibilities, tone, and recruiter expectations from the JD
- Produces a concise, well-structured Markdown resume aligned to JD keywords
- Converts the Markdown to a professionally formatted PDF
- Optional: Generates a conversational cover letter

### Features

- CrewAI framework with 3+ agents: Resume Analyzer, JD Analyst, Resume Writer
- YAML-based config for agents and tasks (`config/agents.yaml`, `config/tasks.yaml`)
- PDF parsing with `PDFSearchTool` (crewai-tools) and robust text extraction fallback
- Markdown generation and PDF export via `pdfkit`
- Optional Streamlit UI for local use
 - Optional QLoRA fine-tuning scaffold to personalize the model
 - Keyword coverage metrics to verify JD alignment

### Project Structure

```
config/
  agents.yaml
  tasks.yaml
tools/
  __init__.py
  markdown_to_pdf.py
utils/
  __init__.py
  pdf_extraction.py
crew.py
main.py
app.py            # Optional Streamlit UI
requirements.txt
.env.example
README.md
outputs/
```

### Prerequisites

- Python 3.10+
- One of the following LLM providers:
  - Free/local: Ollama with a model like `llama3.1`, `qwen2.5`, or `mistral`
    - Install: `brew install ollama` (macOS) or see `https://ollama.com`
    - Run: `ollama serve` and `ollama pull llama3.1`
  - Paid: OpenAI API key set in `.env` as `OPENAI_API_KEY`
- wkhtmltopdf installed locally (required by `pdfkit`)
  - macOS (Homebrew): `brew install wkhtmltopdf`
  - Ubuntu/Debian: `sudo apt-get install -y wkhtmltopdf`

### Setup

```bash
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp env.example .env  # then set either LLM_MODEL for Ollama or OPENAI_API_KEY

# Optional: configure Ollama (default URL used if running locally)
# export OLLAMA_BASE_URL=http://localhost:11434
```

Edit `.env` to include:

```
LLM_MODEL=ollama/llama3.1  # default; works with local Ollama
# Or, if using OpenAI instead:
# OPENAI_API_KEY=sk-...
```

### Usage (CLI)

Basic run with resume PDF and JD PDF:

```bash
python main.py --resume /absolute/path/to/resume.pdf --jd /absolute/path/to/jd.pdf
```

Or with JD as plain text:

```bash
python main.py --resume /absolute/path/to/resume.pdf --jd-text "Short JD text goes here" \
  --output-dir ./outputs --cover-letter
```

Outputs (Markdown + PDF, and optional cover letter) will be saved under `outputs/` with a timestamped folder.

### Personal corpus alignment (`--profile-dir`)

Provide a folder with your phrasing and experience snippets in `.pdf/.md/.txt` to ground outputs:

```bash
python main.py --resume /abs/resume.pdf --jd /abs/jd.pdf \
  --profile-dir /abs/profile_corpus --cover-letter
```

Example files you can include in your corpus:
- `experience.md` with your bullet points and metrics
- `action_verbs.txt` listing verbs like Led, Built, Optimized, Engineered, etc.

### Style control (`config/style.yaml`)

Tune behavior without training:
- `must_have_keywords`: prioritized terms you want in Summary/Skills/Experience
- `preferred_verbs`, `banned_phrases`, `bullet_limits`, `projects_notes`

The writer/refiner tasks read this guidance and enforce keyword-gap fill where needed.

### Keyword coverage in UI

After generation, the Streamlit UI shows how many JD/style keywords matched in the resume and which are missing. Extend `data/tech_keywords.txt` and `config/style.yaml` to customize checks.

### Usage (Streamlit UI)

```bash
streamlit run app.py
```

Upload your base resume (PDF) and either a JD PDF or paste JD text. Then click Generate.

### Notes

- This project uses CrewAI agents and tasks defined in YAML. You can tune prompts, roles, and expected outputs in `config/*.yaml`.
- `pdfkit` requires `wkhtmltopdf` to be installed and accessible on your PATH. If not found, the app will raise an informative error.
- The Resume Writer enforces concision and avoids extra whitespace; it produces clean, ATS-friendly Markdown that is then converted to PDF.

### Fine-tuning (QLoRA) — optional

You can fine-tune a small adapter so the model learns your exact style:

1) Prepare data JSONL at `data/train.jsonl` with records like:
```
{"resume_text":"...","jd_text":"...","target_resume_md":"...final tailored markdown..."}
```
2) Run training on a GPU machine (Colab/AWS):
```
export BASE_MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct
export DATASET=jsonl::data/train.jsonl
export OUTPUT_DIR=outputs/qlora
python scripts/train_qlora.py
```
3) (Optional) Merge LoRA and convert to GGUF for Ollama (see llama.cpp docs), then:
```
ollama create my-resume-model -f ./Modelfile
export LLM_MODEL=ollama/my-resume-model
```

### Git: branch and push

Use one of the following approaches.

Option A: using Git only (replace YOUR_GITHUB_REPO_URL)
```bash
cd "/Users/shubh/Desktop/untitled folder"
git init
git checkout -b feature/agentic-resume-ollama
git add .
git commit -m "feat: CrewAI agents with local Ollama, profile corpus, keyword coverage, QLoRA scaffold"
git remote add origin YOUR_GITHUB_REPO_URL
git push -u origin feature/agentic-resume-ollama
```

Option B: using GitHub CLI (gh) to create a repo and push
```bash
cd "/Users/shubh/Desktop/untitled folder"
git init
git checkout -b feature/agentic-resume-ollama
git add .
git commit -m "feat: CrewAI agents with local Ollama, profile corpus, keyword coverage, QLoRA scaffold"
gh repo create your-username/agentic-resume --source=. --private --push
git push -u origin feature/agentic-resume-ollama
```



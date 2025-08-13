from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from crewai import Agent, Crew, Process, Task
from crewai_tools import PDFSearchTool
from tools.local_pdf_search import LocalPDFSearchTool
from tools.personal_rag import (
    build_personal_index,
    search_personal_corpus,
    IndexedDoc,
    PersonalRAGSearchTool,
)


CONFIG_DIR = Path(__file__).parent / "config"


def _load_yaml(file_path: Path) -> dict:
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _env_or_default(model_value: str) -> str:
    # Support ${ENV:-default}
    if model_value.startswith("${") and model_value.endswith("}"):
        inner = model_value[2:-1]
        if ":-" in inner:
            env_key, default = inner.split(":-", 1)
            return os.getenv(env_key, default)
        return os.getenv(inner, "ollama/llama3.1")
    return model_value


@dataclass
class CrewOutputs:
    resume_markdown: str
    cover_letter_text: Optional[str] = None


class ResumeCrew:
    def __init__(
        self,
        *,
        resume_pdf_path: str,
        jd_pdf_path: Optional[str] = None,
        jd_text: Optional[str] = None,
        generate_cover_letter: bool = False,
        profile_dir: Optional[str] = None,
    ) -> None:
        self.resume_pdf_path = str(resume_pdf_path)
        self.jd_pdf_path = str(jd_pdf_path) if jd_pdf_path else None
        self.jd_text = jd_text
        self.generate_cover_letter = generate_cover_letter
        self.profile_dir = profile_dir

        agents_cfg = _load_yaml(CONFIG_DIR / "agents.yaml")["agents"]
        tasks_cfg = _load_yaml(CONFIG_DIR / "tasks.yaml")["tasks"]
        self.style_cfg = _load_yaml(CONFIG_DIR / "style.yaml") if (CONFIG_DIR / "style.yaml").exists() else {}
        self.agents_cfg = agents_cfg
        self.tasks_cfg = tasks_cfg

    def _make_agent(self, key: str, tools: list[Any]) -> Agent:
        cfg = self.agents_cfg[key]
        return Agent(
            role=cfg["role"],
            goal=cfg["goal"],
            backstory=cfg["backstory"],
            verbose=bool(cfg.get("verbose", True)),
            allow_delegation=bool(cfg.get("allow_delegation", False)),
            llm=_env_or_default(cfg.get("model", "gpt-4o-mini")),
            tools=tools,
        )

    def _build_resume_crew(self, resume_text: str, jd_text: str) -> Crew:
        # Tools: bind PDFSearchTool to file paths if available
        # Prefer local search tool to avoid embedchain/OpenAI dependency
        resume_tool = (
            LocalPDFSearchTool(file_path=self.resume_pdf_path)
            if self.resume_pdf_path
            else None
        )
        jd_tool = (
            LocalPDFSearchTool(file_path=self.jd_pdf_path)
            if self.jd_pdf_path
            else None
        )

        # Personal RAG tool built from resume and optional profile directory
        personal_docs: list[IndexedDoc] = build_personal_index(
            resume_text=resume_text, profile_dir=self.profile_dir
        )

        personal_rag_tool = PersonalRAGSearchTool(docs=personal_docs)
        resume_analyzer = self._make_agent(
            "resume_analyzer", tools=[t for t in [resume_tool, personal_rag_tool] if t]
        )
        jd_analyst = self._make_agent("jd_analyst", tools=[t for t in [jd_tool] if t])
        resume_writer = self._make_agent("resume_writer", tools=[personal_rag_tool])
        resume_refiner = self._make_agent("resume_refiner", tools=[personal_rag_tool])

        # Build tasks with formatted descriptions
        personal_context = search_personal_corpus(
            personal_docs, query="key achievements, skills, metrics, phrasing"
        )
        style_block = self._style_block()

        t_analyze_resume = Task(
            description=self.tasks_cfg["analyze_resume"]["description"].format(
                resume_text=resume_text, personal_context=personal_context
            ),
            expected_output=self.tasks_cfg["analyze_resume"]["expected_output"],
            agent=resume_analyzer,
        )

        t_analyze_jd = Task(
            description=self.tasks_cfg["analyze_jd"]["description"].format(jd_text=jd_text),
            expected_output=self.tasks_cfg["analyze_jd"]["expected_output"],
            agent=jd_analyst,
        )

        # The writer task consumes prior outputs by referencing them in the description
        # CrewAI will pass prior task outputs in context in sequential process
        t_write_resume = Task(
            description=self.tasks_cfg["write_resume"]["description"].format(
                star_json="{{output_of_prev_task_1}}",  # Placeholder comment for readability
                jd_insights="{{output_of_prev_task_2}}",
                personal_context=personal_context + style_block,
            ),
            expected_output=self.tasks_cfg["write_resume"]["expected_output"],
            agent=resume_writer,
            context=[t_analyze_resume, t_analyze_jd],
        )

        t_refine_resume = Task(
            description=self.tasks_cfg["refine_resume"]["description"].format(
                draft_md="{{output_of_prev_task}}",
                jd_insights="{{output_of_prev_task_2}}",
                personal_context=personal_context + style_block,
            ),
            expected_output=self.tasks_cfg["refine_resume"]["expected_output"],
            agent=resume_refiner,
            context=[t_write_resume, t_analyze_jd],
        )

        return Crew(
            agents=[resume_analyzer, jd_analyst, resume_writer, resume_refiner],
            tasks=[t_analyze_resume, t_analyze_jd, t_write_resume, t_refine_resume],
            process=Process.sequential,
            verbose=True,
        )

    def _build_cover_letter_crew(self, jd_insights_text: str) -> Crew:
        jd_analyst = self._make_agent(
            "jd_analyst",
            tools=[LocalPDFSearchTool(file_path=self.jd_pdf_path)] if self.jd_pdf_path else [],
        )
        cover_letter_writer = self._make_agent("cover_letter_writer", tools=[])

        t_analyze_jd = Task(
            description=self.tasks_cfg["analyze_jd"]["description"].format(jd_text=jd_insights_text),
            expected_output=self.tasks_cfg["analyze_jd"]["expected_output"],
            agent=jd_analyst,
        )

        t_write_cover = Task(
            description=self.tasks_cfg["write_cover_letter"]["description"].format(
                jd_insights="{{output_of_prev_task}}"
            ),
            expected_output=self.tasks_cfg["write_cover_letter"]["expected_output"],
            agent=cover_letter_writer,
            context=[t_analyze_jd],
        )

        return Crew(
            agents=[jd_analyst, cover_letter_writer],
            tasks=[t_analyze_jd, t_write_cover],
            process=Process.sequential,
            verbose=True,
        )

    def run(self, *, resume_text: str, jd_text: str) -> CrewOutputs:
        resume_crew = self._build_resume_crew(resume_text=resume_text, jd_text=jd_text)
        resume_raw = resume_crew.kickoff()
        resume_markdown: str = self._coerce_text(resume_raw)

        cover_letter_text: Optional[str] = None
        if self.generate_cover_letter:
            cover_crew = self._build_cover_letter_crew(jd_insights_text=jd_text)
            cover_raw = cover_crew.kickoff()
            cover_letter_text = self._coerce_text(cover_raw)

        return CrewOutputs(resume_markdown=resume_markdown, cover_letter_text=cover_letter_text)

    def _build_rag_config(self) -> dict:
        # No longer used; kept for backward compatibility if needed later
        return {}

    @staticmethod
    def _coerce_text(output: Any) -> str:
        if isinstance(output, str):
            return output
        # Common CrewAI output wrappers
        for attr in ("raw", "final_output", "output", "result", "content"):
            try:
                val = getattr(output, attr, None)
            except Exception:
                val = None
            if isinstance(val, str) and val.strip():
                return val
        # Fallbacks for dict-like
        try:
            if hasattr(output, "to_dict"):
                import json
                return json.dumps(output.to_dict(), ensure_ascii=False, indent=2)
            if isinstance(output, dict):
                import json
                return json.dumps(output, ensure_ascii=False, indent=2)
        except Exception:
            pass
        # Last resort
        return str(output)

    def _style_block(self) -> str:
        if not self.style_cfg:
            return ""
        parts = []
        role = self.style_cfg.get("role")
        if role:
            parts.append(f"Role focus: {role}")
        tone = self.style_cfg.get("tone")
        if tone:
            parts.append(f"Tone: {tone}")
        kws = self.style_cfg.get("must_have_keywords", [])
        if kws:
            parts.append("Must-have keywords: " + ", ".join(kws))
        banned = self.style_cfg.get("banned_phrases", [])
        if banned:
            parts.append("Avoid: " + ", ".join(banned))
        verbs = self.style_cfg.get("preferred_verbs", [])
        if verbs:
            parts.append("Preferred verbs: " + ", ".join(verbs))
        bl = self.style_cfg.get("bullet_limits", {})
        if bl:
            parts.append(
                f"Bullet limits: per_experience_min={bl.get('per_experience_min')}, per_experience_max={bl.get('per_experience_max')}"
            )
        notes = self.style_cfg.get("projects_notes")
        if notes:
            parts.append("Projects notes:\n" + str(notes))
        if not parts:
            return ""
        return "\n\nSTYLE GUIDANCE:\n" + "\n".join(parts) + "\n\n"


def run_resume_flow(
    *,
    resume_pdf_path: str,
    jd_pdf_path: Optional[str] = None,
    jd_text: Optional[str] = None,
    generate_cover_letter: bool = False,
    profile_dir: Optional[str] = None,
) -> CrewOutputs:
    if not jd_pdf_path and not jd_text:
        raise ValueError("Provide either jd_pdf_path or jd_text.")

    from utils.pdf_extraction import extract_text_from_pdf

    resume_text = extract_text_from_pdf(resume_pdf_path)
    resolved_jd_text = jd_text if jd_text is not None else extract_text_from_pdf(jd_pdf_path)  # type: ignore[arg-type]

    crew = ResumeCrew(
        resume_pdf_path=resume_pdf_path,
        jd_pdf_path=jd_pdf_path,
        jd_text=resolved_jd_text,
        generate_cover_letter=generate_cover_letter,
        profile_dir=profile_dir,
    )
    return crew.run(resume_text=resume_text, jd_text=resolved_jd_text)

    def _build_rag_config(self) -> dict:
        # No longer used; kept for backward compatibility if needed later
        return {}

    @staticmethod
    def _coerce_text(output: Any) -> str:
        if isinstance(output, str):
            return output
        # Common CrewAI output wrappers
        for attr in ("raw", "final_output", "output", "result", "content"):
            try:
                val = getattr(output, attr, None)
            except Exception:
                val = None
            if isinstance(val, str) and val.strip():
                return val
        # Fallbacks for dict-like
        try:
            if hasattr(output, "to_dict"):
                import json
                return json.dumps(output.to_dict(), ensure_ascii=False, indent=2)
            if isinstance(output, dict):
                import json
                return json.dumps(output, ensure_ascii=False, indent=2)
        except Exception:
            pass
        # Last resort
        return str(output)



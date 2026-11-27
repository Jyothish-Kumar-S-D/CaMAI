"""Resume text extraction and LLM-based structured analysis."""

import io

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.orm import Session

from camai.llm import LLMRouter
from camai.models import ResumeAnalysisRecord
from camai.schemas import ProfileUpdate, ResumeAnalysis
from camai.services import profiles

RESUME_SYSTEM_PROMPT = """You are an expert technical recruiter and resume reviewer.
Extract the candidate's information from the resume faithfully: do not invent employers,
dates, or skills that are not supported by the text. Write skills in lowercase canonical
form (e.g. "python", "postgresql", "langchain"). Improvement suggestions should be specific
to this resume, not generic advice."""


class ResumeParseError(ValueError):
    pass


def extract_text(data: bytes, filename: str) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ResumeParseError(f"Could not read PDF: {exc}") from exc
    elif name.endswith((".txt", ".md")):
        text = data.decode("utf-8", errors="replace")
    else:
        raise ResumeParseError("Unsupported file type; upload a .pdf, .txt, or .md resume")
    text = text.strip()
    if len(text) < 50:
        raise ResumeParseError("The resume contains too little extractable text")
    return text


def analyze_resume(llm: LLMRouter, resume_text: str) -> ResumeAnalysis:
    messages = [
        SystemMessage(RESUME_SYSTEM_PROMPT),
        HumanMessage(f"<resume>\n{resume_text}\n</resume>\n\nAnalyze this resume."),
    ]
    return llm.structured(ResumeAnalysis).invoke(messages)


def analyze_and_store(
    session: Session,
    llm: LLMRouter,
    user_id: int,
    resume_text: str,
    update_profile: bool = True,
) -> ResumeAnalysis:
    profile = profiles.get_profile(session, user_id)
    analysis = analyze_resume(llm, resume_text)
    session.add(ResumeAnalysisRecord(user_id=user_id, analysis=analysis.model_dump()))
    profile.resume_text = resume_text
    if update_profile:
        profiles.update_profile(
            session,
            user_id,
            ProfileUpdate(
                headline=analysis.headline,
                current_role=analysis.current_role,
                years_experience=analysis.years_experience,
                skills=analysis.skills,
                # Only seed target roles; never overwrite ones the user chose.
                target_roles=None if profile.target_roles else analysis.suggested_roles[:3],
            ),
            merge_lists=True,
        )
    session.flush()
    return analysis


def latest_analysis(session: Session, user_id: int) -> ResumeAnalysis | None:
    user = profiles.get_user(session, user_id)
    if not user.resume_analyses:
        return None
    record = max(user.resume_analyses, key=lambda r: (r.created_at, r.id))
    return ResumeAnalysis.model_validate(record.analysis)

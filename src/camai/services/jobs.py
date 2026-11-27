"""Job retrieval: SQL filtering plus relevance scoring against a profile."""

import re

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from camai.models import Job
from camai.schemas import JobMatch, JobOut
from camai.services.profiles import normalize_skill

SENIORITY_ORDER = ["intern", "junior", "mid", "senior"]

_SKILL_ALIASES = {
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "nodejs": "node.js",
    "node": "node.js",
    "ml": "machine learning",
    "llm": "llm apis",
    "llms": "llm apis",
    "spark": "apache spark",
    "torch": "pytorch",
    "sklearn": "scikit-learn",
}


def canonical_skill(skill: str) -> str:
    s = normalize_skill(skill)
    return _SKILL_ALIASES.get(s, s)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9+#.]+", text.lower()) if len(t) > 1}


def search_jobs(
    session: Session,
    query: str | None = None,
    skills: list[str] | None = None,
    location: str | None = None,
    remote: str | None = None,
    seniority: str | None = None,
    max_years_required: float | None = None,
    min_salary: int | None = None,
    limit: int = 8,
) -> list[JobMatch]:
    """Find jobs matching hard filters, ranked by skill overlap and query relevance."""
    stmt = select(Job)
    if location:
        # Remote roles are always reachable regardless of location.
        stmt = stmt.where(or_(Job.location.ilike(f"%{location}%"), Job.remote == "remote"))
    if remote and remote != "any":
        stmt = stmt.where(Job.remote == remote)
    if seniority:
        stmt = stmt.where(Job.seniority == seniority.lower())
    if max_years_required is not None:
        # Allow a little stretch above the candidate's experience.
        stmt = stmt.where(Job.min_years <= max_years_required + 1)
    if min_salary:
        stmt = stmt.where(or_(Job.salary_max.is_(None), Job.salary_max >= min_salary))

    wanted = {canonical_skill(s) for s in skills or []}
    query_tokens = _tokens(query or "")
    matches: list[JobMatch] = []
    for job in session.scalars(stmt):
        job_skills = [canonical_skill(s) for s in job.skills]
        matched = [s for s in job_skills if s in wanted]
        missing = [s for s in job_skills if s not in wanted]

        skill_score = len(matched) / len(job_skills) if job_skills else 0.0
        if query_tokens:
            title_hits = len(query_tokens & _tokens(job.title)) / len(query_tokens)
            body_hits = len(query_tokens & _tokens(f"{job.description} {' '.join(job_skills)}"))
            query_score = min(1.0, title_hits + 0.15 * body_hits)
        else:
            query_score = 0.0

        if wanted and query_tokens:
            score = 0.55 * skill_score + 0.45 * query_score
        else:
            score = skill_score if wanted else query_score
        if (wanted or query_tokens) and score == 0:
            continue
        matches.append(
            JobMatch(
                job=JobOut.model_validate(job),
                score=round(score * 100, 1),
                matched_skills=matched,
                missing_skills=missing,
            )
        )

    matches.sort(key=lambda m: m.score, reverse=True)
    return matches[:limit]


_GENERIC_TITLE_WORDS = {"engineer", "developer", "senior", "junior", "intern", "lead"}


def jobs_for_roles(session: Session, roles: list[str]) -> list[Job]:
    """Postings whose titles share a distinctive word with any target role."""
    all_jobs = list(session.scalars(select(Job)))
    found: dict[int, Job] = {}
    for role in roles:
        tokens = (_tokens(role) - _GENERIC_TITLE_WORDS) or _tokens(role)
        for job in all_jobs:
            if tokens & _tokens(job.title):
                found.setdefault(job.id, job)
    return list(found.values())

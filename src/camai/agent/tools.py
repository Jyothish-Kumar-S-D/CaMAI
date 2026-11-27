"""LangChain tools the career agent can call.

Tools receive the current user's id from graph state (`InjectedState`), so the
model never has to (and cannot) choose whose data it reads or writes.
"""

import json
from typing import Annotated

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import InjectedState
from sqlalchemy.orm import Session, sessionmaker

from camai.config import Settings
from camai.db import session_scope
from camai.llm import LLMRouter
from camai.schemas import ProfileUpdate, RemotePreference
from camai.services import career, profiles
from camai.services import jobs as job_service
from camai.services import resume as resume_service

UserId = Annotated[int, InjectedState("user_id")]


def build_tools(
    session_factory: sessionmaker[Session], llm: LLMRouter, settings: Settings
) -> list[BaseTool]:
    @tool
    def get_user_profile(user_id: UserId) -> str:
        """Fetch the user's saved career profile: skills, experience, target roles,
        location and salary preferences, and notes from earlier conversations."""
        with session_scope(session_factory) as session:
            return profiles.profile_out(profiles.get_profile(session, user_id)).model_dump_json()

    @tool
    def update_user_profile(
        user_id: UserId,
        headline: str | None = None,
        current_role: str | None = None,
        years_experience: float | None = None,
        add_skills: list[str] | None = None,
        target_roles: list[str] | None = None,
        preferred_locations: list[str] | None = None,
        remote_preference: RemotePreference | None = None,
        salary_expectation: int | None = None,
        industries: list[str] | None = None,
        remember: list[str] | None = None,
    ) -> str:
        """Save information the user shared about themselves so it persists across
        conversations. Call this whenever the user states a fact or preference about
        their career. `add_skills` and `remember` are appended to what is stored;
        `target_roles`, `preferred_locations` and `industries` replace the stored lists.
        Use `remember` for short facts that fit no other field, e.g.
        "prefers early-stage startups" or "has a 3-month notice period"."""
        with session_scope(session_factory) as session:
            replaced = ProfileUpdate(
                headline=headline,
                current_role=current_role,
                years_experience=years_experience,
                target_roles=target_roles,
                preferred_locations=preferred_locations,
                remote_preference=remote_preference,
                salary_expectation=salary_expectation,
                industries=industries,
            )
            profiles.update_profile(session, user_id, replaced)
            appended = ProfileUpdate(skills=add_skills, notes=remember)
            profile = profiles.update_profile(session, user_id, appended, merge_lists=True)
            saved = profiles.profile_out(profile).model_dump(
                exclude={"user_id", "updated_at", "has_resume"}, exclude_defaults=True
            )
            return "Profile saved. Current profile: " + json.dumps(saved)

    @tool
    def analyze_resume(user_id: UserId, resume_text: str | None = None) -> str:
        """Analyze a resume into structured data (skills, experience, strengths,
        improvement suggestions, suggested roles) and update the user's profile.
        Pass `resume_text` if the user pasted a resume in the chat; omit it to
        analyze the resume already on file."""
        with session_scope(session_factory) as session:
            text = resume_text or profiles.get_profile(session, user_id).resume_text
            if not text:
                return (
                    "No resume on file. Ask the user to paste their resume or upload it "
                    "via POST /users/{id}/resume."
                )
            analysis = resume_service.analyze_and_store(session, llm, user_id, text)
            return analysis.model_dump_json()

    @tool
    def search_jobs(
        user_id: UserId,
        query: str | None = None,
        location: str | None = None,
        remote: RemotePreference | None = None,
        seniority: str | None = None,
        extra_skills: list[str] | None = None,
        use_profile: bool = True,
    ) -> str:
        """Search the job database. Results are ranked by overlap with the user's
        skills and by relevance to `query` (e.g. "machine learning engineer"), and
        each result lists matched and missing skills. With `use_profile`, the user's
        saved skills, experience, location and work-arrangement preferences fill in
        any filter you don't set. `seniority` is one of intern, junior, mid, senior."""
        with session_scope(session_factory) as session:
            profile = profiles.profile_out(profiles.get_profile(session, user_id))
            skills = list(extra_skills or [])
            max_years = None
            if use_profile:
                skills += profile.skills
                query = query or " ".join(profile.target_roles) or None
                remote = remote or profile.remote_preference  # type: ignore[assignment]
                if not location and remote != "remote" and profile.preferred_locations:
                    location = profile.preferred_locations[0]
                max_years = profile.years_experience
            matches = job_service.search_jobs(
                session,
                query=query,
                skills=skills,
                location=location,
                remote=remote,
                seniority=seniority,
                max_years_required=max_years,
                limit=settings.job_search_limit,
            )
            if not matches:
                return "No matching jobs found. Try broadening the query or filters."
            # Compact rows keep the agent's context (and free-tier token budgets) small.
            rows = [
                {
                    "job_id": m.job.id,
                    "title": m.job.title,
                    "company": m.job.company,
                    "location": m.job.location,
                    "remote": m.job.remote,
                    "seniority": m.job.seniority,
                    "min_years": m.job.min_years,
                    "salary_range": [m.job.salary_min, m.job.salary_max],
                    "industry": m.job.industry,
                    "match_score": m.score,
                    "matched_skills": m.matched_skills,
                    "missing_skills": m.missing_skills,
                    "summary": m.job.description[:160],
                }
                for m in matches
            ]
            return json.dumps(rows)

    @tool
    def identify_skill_gaps(user_id: UserId, target_roles: list[str] | None = None) -> str:
        """Compare the user's skills with what job postings for their target roles
        require, and return prioritised gaps with learning resources. Uses the saved
        target roles when `target_roles` is omitted."""
        with session_scope(session_factory) as session:
            try:
                return career.skill_gap(session, llm, user_id, target_roles).model_dump_json()
            except career.MissingTargetRolesError as exc:
                return f"{exc}. Ask the user which roles they are aiming for."

    @tool
    def get_career_recommendations(user_id: UserId, focus: str | None = None) -> str:
        """Generate a personalised career plan (roles to pursue, skills, projects,
        networking, a 30-day action plan) from the saved profile and matching jobs.
        Use `focus` for a specific goal such as "transition into MLOps"."""
        with session_scope(session_factory) as session:
            return career.recommendations(session, llm, user_id, focus).model_dump_json()

    return [
        get_user_profile,
        update_user_profile,
        analyze_resume,
        search_jobs,
        identify_skill_gaps,
        get_career_recommendations,
    ]

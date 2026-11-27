"""Skill-gap analysis and personalised career recommendations."""

import json
from collections import Counter

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.orm import Session

from camai.llm import LLMRouter
from camai.schemas import (
    CareerRecommendations,
    JobMatch,
    SkillGapInsights,
    SkillGapReport,
)
from camai.services import jobs as job_service
from camai.services import profiles

COACH_SYSTEM_PROMPT = """You are CaMAI, an experienced career coach for technology careers.
Ground every claim in the candidate profile and job-market data you are given. Prefer
specific, actionable advice (named courses, concrete project ideas, measurable goals) over
generic encouragement. If data is missing, say what assumption you are making."""


class MissingTargetRolesError(ValueError):
    pass


def skill_gap(
    session: Session, llm: LLMRouter, user_id: int, target_roles: list[str] | None = None
) -> SkillGapReport:
    profile = profiles.profile_out(profiles.get_profile(session, user_id))
    roles = target_roles or profile.target_roles
    if not roles:
        raise MissingTargetRolesError(
            "No target roles given and none saved in the profile; set target_roles first"
        )

    # Deterministic part: what the market asks for versus what the user has.
    postings = job_service.jobs_for_roles(session, roles)
    demand = Counter(job_service.canonical_skill(s) for job in postings for s in job.skills)
    have = {job_service.canonical_skill(s) for s in profile.skills}
    missing = [skill for skill, _ in demand.most_common() if skill not in have]

    # LLM part: prioritise and explain the gaps.
    context = {
        "target_roles": roles,
        "current_skills": sorted(have),
        "years_experience": profile.years_experience,
        "skill_demand_in_matching_postings": dict(demand.most_common()),
        "missing_skills": missing,
        "postings_considered": [f"{j.title} @ {j.company}" for j in postings],
    }
    insights = llm.structured(SkillGapInsights).invoke(
        [
            SystemMessage(COACH_SYSTEM_PROMPT),
            HumanMessage(
                "Prioritise this candidate's skill gaps for their target roles. Cover the "
                "missing skills in order of importance (you may merge closely related ones)."
                f"\n\n<data>\n{json.dumps(context, indent=2)}\n</data>"
            ),
        ]
    )
    return SkillGapReport(
        target_roles=roles,
        current_skills=sorted(have),
        market_skill_demand=dict(demand.most_common()),
        missing_skills=missing,
        insights=insights,
    )


def recommendations(
    session: Session, llm: LLMRouter, user_id: int, focus: str | None = None
) -> CareerRecommendations:
    user = profiles.get_user(session, user_id)
    profile = profiles.profile_out(user.profile)
    matches: list[JobMatch] = job_service.search_jobs(
        session,
        query=" ".join(profile.target_roles) or profile.current_role,
        skills=profile.skills,
        max_years_required=profile.years_experience,
        limit=6,
    )
    job_lines = "\n".join(
        f"- {m.job.title} @ {m.job.company} ({m.job.location}, {m.job.remote}) "
        f"score={m.score} missing={', '.join(m.missing_skills) or 'none'}"
        for m in matches
    )
    prompt = (
        f"<profile>\n{profiles.profile_summary(profile, user.name)}\n</profile>\n\n"
        f"<matching_jobs>\n{job_lines or '(no close matches in the job database)'}\n"
        "</matching_jobs>\n\n"
        "Create a personalised career plan for this candidate."
    )
    if focus:
        prompt += f" Focus especially on: {focus}"
    return llm.structured(CareerRecommendations).invoke(
        [SystemMessage(COACH_SYSTEM_PROMPT), HumanMessage(prompt)]
    )

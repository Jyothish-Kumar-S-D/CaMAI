"""Pydantic schemas: LLM structured outputs and API request/response bodies."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

RemotePreference = Literal["remote", "hybrid", "onsite", "any"]
Priority = Literal["high", "medium", "low"]


# --- LLM structured outputs -------------------------------------------------


class ExperienceItem(BaseModel):
    title: str
    organization: str
    duration: str = Field(description="As written on the resume, e.g. 'Jan 2023 - Present'")
    highlights: list[str] = Field(description="Key achievements, one short sentence each")


class ResumeAnalysis(BaseModel):
    """Structured analysis of a resume."""

    candidate_name: str | None
    headline: str = Field(description="One-line professional summary")
    current_role: str | None
    years_experience: float = Field(description="Total professional experience in years")
    skills: list[str] = Field(description="Technical and professional skills, lowercase")
    education: list[str]
    experience: list[ExperienceItem]
    strengths: list[str]
    improvement_suggestions: list[str] = Field(
        description="Concrete, actionable edits that would make the resume stronger"
    )
    suggested_roles: list[str] = Field(description="Job titles this resume is a good fit for")


class SkillGapItem(BaseModel):
    skill: str
    priority: Priority
    reason: str = Field(description="Why this skill matters for the target roles")
    learning_resources: list[str] = Field(description="Specific courses, docs, or projects")
    estimated_weeks: int = Field(description="Rough time to reach working proficiency")


class SkillGapInsights(BaseModel):
    """LLM-written prioritisation of the missing skills."""

    summary: str
    gaps: list[SkillGapItem]
    transferable_strengths: list[str]


class CareerRecommendation(BaseModel):
    title: str
    category: Literal["role", "skill", "project", "networking", "resume", "certification"]
    rationale: str
    next_steps: list[str]
    priority: Priority


class CareerRecommendations(BaseModel):
    """Personalised career plan."""

    summary: str
    recommended_roles: list[str]
    recommendations: list[CareerRecommendation]
    thirty_day_plan: list[str] = Field(description="Ordered actions for the next 30 days")


# --- Domain / API -----------------------------------------------------------


class UserCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: EmailStr | None = None


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str | None
    created_at: datetime


class ProfileUpdate(BaseModel):
    """Partial profile update; list fields replace the stored list."""

    headline: str | None = None
    current_role: str | None = None
    years_experience: float | None = Field(default=None, ge=0, le=60)
    skills: list[str] | None = None
    target_roles: list[str] | None = None
    preferred_locations: list[str] | None = None
    remote_preference: RemotePreference | None = None
    salary_expectation: int | None = Field(default=None, ge=0)
    industries: list[str] | None = None
    notes: list[str] | None = None


class ProfileOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    user_id: int
    headline: str | None
    current_role: str | None
    years_experience: float | None
    skills: list[str]
    target_roles: list[str]
    preferred_locations: list[str]
    remote_preference: str | None
    salary_expectation: int | None
    industries: list[str]
    notes: list[str]
    has_resume: bool = False
    updated_at: datetime | None


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    company: str
    location: str
    remote: str
    seniority: str
    min_years: int
    salary_min: int | None
    salary_max: int | None
    industry: str
    skills: list[str]
    description: str


class JobMatch(BaseModel):
    job: JobOut
    score: float = Field(description="0-100 relevance score")
    matched_skills: list[str]
    missing_skills: list[str]


class SkillGapReport(BaseModel):
    target_roles: list[str]
    current_skills: list[str]
    market_skill_demand: dict[str, int] = Field(
        description="How many matching job postings ask for each skill"
    )
    missing_skills: list[str]
    insights: SkillGapInsights


class ResumeTextIn(BaseModel):
    text: str = Field(min_length=50, max_length=100_000)
    update_profile: bool = True


class ChatRequest(BaseModel):
    user_id: int
    message: str = Field(min_length=1, max_length=20_000)
    thread_id: str | None = Field(
        default=None, description="Continue an existing conversation; omit to start a new one"
    )


class ChatResponse(BaseModel):
    thread_id: str
    reply: str
    tools_used: list[str]
    providers_used: list[str] = Field(
        default_factory=list, description="LLM providers that answered this turn's agent steps"
    )


class ChatTurn(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str
    name: str | None = None


class RecommendationRequest(BaseModel):
    focus: str | None = Field(default=None, description="Optional focus, e.g. 'switch to MLOps'")

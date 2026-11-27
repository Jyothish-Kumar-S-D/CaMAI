"""ORM models: users, their persistent career profiles, resume analyses, and jobs."""

from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from camai.db import Base


def _now() -> datetime:
    return datetime.now(UTC)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str | None] = mapped_column(String(255), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    profile: Mapped["CareerProfile"] = relationship(
        back_populates="user", cascade="all, delete-orphan", uselist=False
    )
    resume_analyses: Mapped[list["ResumeAnalysisRecord"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class CareerProfile(Base):
    """Everything CaMAI remembers about a user between conversations."""

    __tablename__ = "career_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    headline: Mapped[str | None] = mapped_column(String(255))
    current_role: Mapped[str | None] = mapped_column(String(120))
    years_experience: Mapped[float | None]
    skills: Mapped[list[str]] = mapped_column(JSON, default=list)
    target_roles: Mapped[list[str]] = mapped_column(JSON, default=list)
    preferred_locations: Mapped[list[str]] = mapped_column(JSON, default=list)
    remote_preference: Mapped[str | None] = mapped_column(String(20))  # remote/hybrid/onsite/any
    salary_expectation: Mapped[int | None]
    industries: Mapped[list[str]] = mapped_column(JSON, default=list)
    # Free-form facts the agent learned in conversation ("prefers startups", ...).
    notes: Mapped[list[str]] = mapped_column(JSON, default=list)
    resume_text: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )

    user: Mapped[User] = relationship(back_populates="profile")


class ResumeAnalysisRecord(Base):
    __tablename__ = "resume_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    analysis: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    user: Mapped[User] = relationship(back_populates="resume_analyses")


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(200), index=True)
    company: Mapped[str] = mapped_column(String(200))
    location: Mapped[str] = mapped_column(String(200))
    remote: Mapped[str] = mapped_column(String(20))  # remote/hybrid/onsite
    seniority: Mapped[str] = mapped_column(String(40))
    min_years: Mapped[int] = mapped_column(Integer, default=0)
    salary_min: Mapped[int | None]
    salary_max: Mapped[int | None]
    industry: Mapped[str] = mapped_column(String(80))
    skills: Mapped[list[str]] = mapped_column(JSON, default=list)
    description: Mapped[str] = mapped_column(Text)

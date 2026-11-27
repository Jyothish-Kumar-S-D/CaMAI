"""Persistent user profiles: the long-term memory CaMAI keeps across conversations."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from camai.models import CareerProfile, User
from camai.schemas import ProfileOut, ProfileUpdate, UserCreate

MAX_NOTES = 50


class UserNotFoundError(LookupError):
    pass


class DuplicateEmailError(ValueError):
    pass


def normalize_skill(skill: str) -> str:
    return " ".join(skill.strip().lower().split())


def _dedupe(items: list[str], normalize: bool = False) -> list[str]:
    seen: dict[str, str] = {}
    for item in items:
        cleaned = normalize_skill(item) if normalize else item.strip()
        if cleaned and cleaned.lower() not in seen:
            seen[cleaned.lower()] = cleaned
    return list(seen.values())


def create_user(session: Session, data: UserCreate) -> User:
    if data.email and session.scalar(select(User.id).where(User.email == data.email)):
        raise DuplicateEmailError(f"A user with email {data.email} already exists")
    user = User(name=data.name, email=data.email)
    user.profile = CareerProfile()
    session.add(user)
    session.flush()
    return user


def get_user(session: Session, user_id: int) -> User:
    user = session.get(User, user_id)
    if user is None:
        raise UserNotFoundError(f"User {user_id} not found")
    if user.profile is None:
        user.profile = CareerProfile()
        session.flush()
    return user


def get_profile(session: Session, user_id: int) -> CareerProfile:
    return get_user(session, user_id).profile


def update_profile(
    session: Session, user_id: int, update: ProfileUpdate, merge_lists: bool = False
) -> CareerProfile:
    """Apply a partial update. With `merge_lists`, list fields are appended to."""
    profile = get_profile(session, user_id)
    for field, value in update.model_dump(exclude_unset=True, exclude_none=True).items():
        if isinstance(value, list):
            current = getattr(profile, field) or []
            combined = [*current, *value] if merge_lists else value
            value = _dedupe(combined, normalize=field == "skills")
            if field == "notes":
                value = value[-MAX_NOTES:]
        setattr(profile, field, value)
    session.flush()
    return profile


def profile_out(profile: CareerProfile) -> ProfileOut:
    return ProfileOut(
        user_id=profile.user_id,
        headline=profile.headline,
        current_role=profile.current_role,
        years_experience=profile.years_experience,
        skills=profile.skills or [],
        target_roles=profile.target_roles or [],
        preferred_locations=profile.preferred_locations or [],
        remote_preference=profile.remote_preference,
        salary_expectation=profile.salary_expectation,
        industries=profile.industries or [],
        notes=profile.notes or [],
        has_resume=bool(profile.resume_text),
        updated_at=profile.updated_at,
    )


def profile_summary(profile: ProfileOut, name: str | None = None) -> str:
    """Compact plain-text rendering of a profile for prompts."""
    rows = [
        ("Name", name),
        ("Headline", profile.headline),
        ("Current role", profile.current_role),
        ("Years of experience", profile.years_experience),
        ("Skills", ", ".join(profile.skills)),
        ("Target roles", ", ".join(profile.target_roles)),
        ("Preferred locations", ", ".join(profile.preferred_locations)),
        ("Work arrangement", profile.remote_preference),
        ("Salary expectation (annual)", profile.salary_expectation),
        ("Industries of interest", ", ".join(profile.industries)),
        ("Resume on file", "yes" if profile.has_resume else "no"),
    ]
    lines = [f"- {label}: {value}" for label, value in rows if value not in (None, "")]
    if profile.notes:
        lines.append("- Things learned in earlier conversations:")
        lines.extend(f"  - {note}" for note in profile.notes)
    return "\n".join(lines) if lines else "- (profile is empty)"

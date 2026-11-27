"""FastAPI application exposing the CaMAI agent and its underlying services."""

import logging
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from functools import cached_property
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from langchain_core.exceptions import ModelError
from sqlalchemy.orm import Session, sessionmaker

from camai import __version__
from camai.agent.graph import CareerAgent, ThreadOwnershipError, open_checkpointer
from camai.config import Settings, get_settings
from camai.db import init_db, make_engine, make_session_factory, session_scope
from camai.llm import (
    LLMRouter,
    NoProviderConfiguredError,
    is_rate_limit_error,
    retry_after_seconds,
)
from camai.schemas import (
    CareerRecommendations,
    ChatRequest,
    ChatResponse,
    ChatTurn,
    JobMatch,
    ProfileOut,
    ProfileUpdate,
    RecommendationRequest,
    RemotePreference,
    ResumeAnalysis,
    ResumeTextIn,
    SkillGapReport,
    UserCreate,
    UserOut,
)
from camai.services import career, profiles
from camai.services import jobs as job_service
from camai.services import resume as resume_service

logger = logging.getLogger(__name__)


class Container:
    """Process-wide dependencies. The LLM chain and agent are built on first use,
    so the API still serves non-LLM endpoints when no provider key is set."""

    def __init__(
        self,
        settings: Settings,
        session_factory: sessionmaker[Session],
        llm_factory: Callable[[], LLMRouter],
        checkpoint_path: str | None,
    ) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self._llm_factory = llm_factory
        self._checkpoint_path = checkpoint_path

    @cached_property
    def llm(self) -> LLMRouter:
        return self._llm_factory()

    @cached_property
    def agent(self) -> CareerAgent:
        return CareerAgent(
            self.session_factory,
            self.llm,
            self.settings,
            open_checkpointer(self._checkpoint_path),
        )


def create_app(
    settings: Settings | None = None,
    llm_factory: Callable[[], LLMRouter] | None = None,
    checkpoint_path: str | None = "default",
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.resolved_database_url.startswith("sqlite:///"):
            settings.data_dir.mkdir(parents=True, exist_ok=True)
        engine = make_engine(settings.resolved_database_url)
        factory = make_session_factory(engine)
        init_db(engine, factory)
        app.state.container = Container(
            settings,
            factory,
            llm_factory or (lambda: LLMRouter.from_settings(settings)),
            settings.resolved_checkpoint_db if checkpoint_path == "default" else checkpoint_path,
        )
        yield
        engine.dispose()

    app = FastAPI(
        title="CaMAI - Career Management AI",
        version=__version__,
        description=(
            "An agentic career assistant: resume analysis, job retrieval, skill-gap "
            "identification and personalised recommendations, orchestrated by a "
            "LangGraph agent with persistent user profiles."
        ),
        lifespan=lifespan,
    )

    async def llm_errors(request: Request, exc: Exception) -> JSONResponse:
        if is_rate_limit_error(exc):
            wait = retry_after_seconds(exc)
            when = f"about {round(wait / 60)} minutes" if wait else "a minute"
            headers = {"Retry-After": str(int(wait))} if wait else None
            return JSONResponse(
                {
                    "detail": f"The LLM provider's quota is used up; it resets in {when}. "
                    "Free tiers allow only a few requests per minute or day. Add another "
                    "provider key (e.g. a free GROQ_API_KEY) so CaMAI can fall back to it."
                },
                status_code=429,
                headers=headers,
            )
        if isinstance(exc, ModelError):
            logger.exception("LLM provider error")
            return JSONResponse({"detail": f"LLM provider error: {exc}"}, status_code=502)
        logger.exception("Unhandled error")
        return JSONResponse({"detail": "Internal server error"}, status_code=500)

    # LangChain's ModelError covers most provider errors; Exception catches raw SDK ones.
    app.add_exception_handler(ModelError, llm_errors)
    app.add_exception_handler(Exception, llm_errors)

    # --- dependencies -----------------------------------------------------

    def container(request: Request) -> Container:
        return request.app.state.container

    def db(c: Annotated[Container, Depends(container)]) -> Iterator[Session]:
        try:
            with session_scope(c.session_factory) as session:
                yield session
        except profiles.UserNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    def llm(c: Annotated[Container, Depends(container)]) -> LLMRouter:
        try:
            return c.llm
        except NoProviderConfiguredError as exc:
            raise HTTPException(503, str(exc)) from exc

    def agent(
        c: Annotated[Container, Depends(container)], _: Annotated[LLMRouter, Depends(llm)]
    ) -> CareerAgent:
        return c.agent

    DB = Annotated[Session, Depends(db)]
    LLM = Annotated[LLMRouter, Depends(llm)]
    Agent = Annotated[CareerAgent, Depends(agent)]

    # --- routes -----------------------------------------------------------

    @app.get("/health", tags=["meta"])
    def health(c: Annotated[Container, Depends(container)]) -> dict:
        try:
            providers = c.llm.provider_names
        except NoProviderConfiguredError:
            providers = []
        return {"status": "ok", "version": __version__, "llm_providers": providers}

    @app.post("/users", response_model=UserOut, status_code=201, tags=["users"])
    def create_user(body: UserCreate, session: DB):
        try:
            return profiles.create_user(session, body)
        except profiles.DuplicateEmailError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/users/{user_id}", response_model=UserOut, tags=["users"])
    def get_user(user_id: int, session: DB):
        return profiles.get_user(session, user_id)

    @app.get("/users/{user_id}/profile", response_model=ProfileOut, tags=["profile"])
    def get_profile(user_id: int, session: DB):
        return profiles.profile_out(profiles.get_profile(session, user_id))

    @app.patch("/users/{user_id}/profile", response_model=ProfileOut, tags=["profile"])
    def patch_profile(user_id: int, body: ProfileUpdate, session: DB):
        return profiles.profile_out(profiles.update_profile(session, user_id, body))

    @app.post("/users/{user_id}/resume", response_model=ResumeAnalysis, tags=["resume"])
    def upload_resume(user_id: int, session: DB, llm: LLM, file: Annotated[UploadFile, File()]):
        """Upload a PDF/TXT/MD resume; it is analyzed and merged into the profile."""
        try:
            text = resume_service.extract_text(file.file.read(), file.filename or "")
        except resume_service.ResumeParseError as exc:
            raise HTTPException(422, str(exc)) from exc
        return resume_service.analyze_and_store(session, llm, user_id, text)

    @app.post("/users/{user_id}/resume/text", response_model=ResumeAnalysis, tags=["resume"])
    def analyze_resume_text(user_id: int, body: ResumeTextIn, session: DB, llm: LLM):
        return resume_service.analyze_and_store(
            session, llm, user_id, body.text, update_profile=body.update_profile
        )

    @app.get("/users/{user_id}/resume/analysis", response_model=ResumeAnalysis, tags=["resume"])
    def latest_resume_analysis(user_id: int, session: DB):
        analysis = resume_service.latest_analysis(session, user_id)
        if analysis is None:
            raise HTTPException(404, "No resume has been analyzed for this user")
        return analysis

    @app.get("/jobs/search", response_model=list[JobMatch], tags=["jobs"])
    def search_jobs(
        session: DB,
        q: str | None = None,
        skills: Annotated[list[str] | None, Query()] = None,
        location: str | None = None,
        remote: RemotePreference | None = None,
        seniority: str | None = None,
        user_id: Annotated[int | None, Query(description="Rank against a profile")] = None,
        limit: Annotated[int, Query(ge=1, le=50)] = 10,
    ):
        skills = list(skills or [])
        max_years = None
        if user_id is not None:
            profile = profiles.profile_out(profiles.get_profile(session, user_id))
            skills += profile.skills
            q = q or " ".join(profile.target_roles) or None
            max_years = profile.years_experience
        return job_service.search_jobs(
            session,
            query=q,
            skills=skills,
            location=location,
            remote=remote,
            seniority=seniority,
            max_years_required=max_years,
            limit=limit,
        )

    @app.post("/users/{user_id}/skill-gap", response_model=SkillGapReport, tags=["career"])
    def skill_gap(
        user_id: int,
        session: DB,
        llm: LLM,
        target_roles: Annotated[list[str] | None, Query()] = None,
    ):
        try:
            return career.skill_gap(session, llm, user_id, target_roles)
        except career.MissingTargetRolesError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post(
        "/users/{user_id}/recommendations", response_model=CareerRecommendations, tags=["career"]
    )
    def recommendations(
        user_id: int, session: DB, llm: LLM, body: RecommendationRequest | None = None
    ):
        return career.recommendations(session, llm, user_id, body.focus if body else None)

    @app.post("/chat", response_model=ChatResponse, tags=["agent"])
    def chat(body: ChatRequest, agent: Agent):
        """Talk to the CaMAI agent. Reuse the returned `thread_id` to continue."""
        try:
            return agent.chat(body.user_id, body.message, body.thread_id)
        except profiles.UserNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ThreadOwnershipError as exc:
            raise HTTPException(403, str(exc)) from exc

    @app.get("/users/{user_id}/chat/{thread_id}", response_model=list[ChatTurn], tags=["agent"])
    def chat_history(user_id: int, thread_id: str, agent: Agent):
        try:
            return agent.history(user_id, thread_id)
        except ThreadOwnershipError as exc:
            raise HTTPException(403, str(exc)) from exc

    return app

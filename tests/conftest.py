from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from camai.api.app import create_app
from camai.config import Settings
from camai.llm import LLMRouter
from camai.schemas import (
    CareerRecommendation,
    CareerRecommendations,
    ExperienceItem,
    ResumeAnalysis,
    SkillGapInsights,
    SkillGapItem,
)

RESUME_ANALYSIS = ResumeAnalysis(
    candidate_name="Asha Rao",
    headline="Python developer moving into LLM applications",
    current_role="Software Engineer",
    years_experience=2.5,
    skills=["python", "fastapi", "sql", "docker", "langchain"],
    education=["B.Tech Computer Science"],
    experience=[
        ExperienceItem(
            title="Software Engineer",
            organization="Acme",
            duration="2023 - Present",
            highlights=["Built REST APIs serving 1M requests/day"],
        )
    ],
    strengths=["backend APIs"],
    improvement_suggestions=["Quantify impact of the chatbot project"],
    suggested_roles=["LLM Application Engineer", "Backend Engineer (Python)"],
)

SKILL_GAP_INSIGHTS = SkillGapInsights(
    summary="Strong backend base; needs retrieval and agent tooling.",
    gaps=[
        SkillGapItem(
            skill="langgraph",
            priority="high",
            reason="Required by most agentic LLM roles",
            learning_resources=["LangGraph docs tutorials"],
            estimated_weeks=3,
        )
    ],
    transferable_strengths=["python", "fastapi"],
)

RECOMMENDATIONS = CareerRecommendations(
    summary="Target LLM application roles.",
    recommended_roles=["LLM Application Engineer"],
    recommendations=[
        CareerRecommendation(
            title="Build a RAG portfolio project",
            category="project",
            rationale="Demonstrates retrieval skills",
            next_steps=["Pick a dataset", "Ship a demo"],
            priority="high",
        )
    ],
    thirty_day_plan=["Week 1: LangGraph tutorial"],
)

STRUCTURED: dict[type[BaseModel], BaseModel] = {
    ResumeAnalysis: RESUME_ANALYSIS,
    SkillGapInsights: SKILL_GAP_INSIGHTS,
    CareerRecommendations: RECOMMENDATIONS,
}


class ScriptedChatModel(GenericFakeChatModel):
    """Replays scripted AIMessages; supports tool binding and structured output."""

    provider_tag: str = "anthropic"
    fail: bool = False
    rate_limited_calls: int = 0  # raise a rate-limit error for this many calls first
    calls: list[list[Any]] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("provider unavailable")
        if self.rate_limited_calls > 0:
            self.rate_limited_calls -= 1
            raise ModelRateLimitError("429 RESOURCE_EXHAUSTED")
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        result.generations[0].message.response_metadata["model_provider"] = self.provider_tag
        return result

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def respond(messages):
            self.calls.append(messages)
            if self.fail:
                raise RuntimeError("provider unavailable")
            return STRUCTURED[schema]

        return RunnableLambda(respond)


def tool_call(name: str, args: dict | None = None, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": call_id}])


def make_model(script: list[AIMessage], **kwargs) -> ScriptedChatModel:
    return ScriptedChatModel(messages=iter(script), calls=[], **kwargs)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path, providers=["anthropic"])


@pytest.fixture
def make_client(settings) -> Iterator[Callable[[list[AIMessage]], TestClient]]:
    clients: list[TestClient] = []

    def factory(script: list[AIMessage] | None = None, router: LLMRouter | None = None):
        router = router or LLMRouter([("anthropic", make_model(script or []))])
        client = TestClient(create_app(settings, llm_factory=lambda: router, checkpoint_path=None))
        client.__enter__()
        client.router = router  # type: ignore[attr-defined]
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)

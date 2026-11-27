"""Multi-provider LLM access with automatic fallback.

Providers are tried in the order set by `CAMAI_PROVIDERS`. Any provider without
credentials is skipped, so CaMAI runs on a free Gemini or Groq key (or a local
Ollama model) when no Anthropic key is present, and falls back to them when a
provider errors or is rate-limited.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from pydantic import BaseModel

from camai.config import Provider, Settings

logger = logging.getLogger(__name__)

# `response_metadata["model_provider"]` value each integration stamps on its replies.
_PROVIDER_TAGS: dict[Provider, str] = {
    "anthropic": "anthropic",
    "gemini": "google_genai",
    "groq": "groq",
    "ollama": "ollama",
}


class NoProviderConfiguredError(RuntimeError):
    pass


class AllProvidersFailedError(ModelError):
    """Every provider in the chain failed; keeps each provider's error."""

    def __init__(self, errors: list[tuple[Provider, Exception]]) -> None:
        self.errors = errors
        super().__init__(
            "All LLM providers failed: "
            + "; ".join(f"{p}: {str(e).strip().splitlines()[0][:300]}" for p, e in errors)
        )


def _provider_errors(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, AllProvidersFailedError):
        return [e for _, e in exc.errors]
    return [exc]


def is_rate_limit_error(exc: BaseException) -> bool:
    """True for a provider's "too many requests" error (HTTP 429 / quota exhausted).

    For a failed provider chain, true if any provider was rate-limited.
    """
    from langchain_core.exceptions import ModelRateLimitError

    if isinstance(exc, AllProvidersFailedError):
        return any(is_rate_limit_error(e) for e in _provider_errors(exc))
    if isinstance(exc, ModelRateLimitError):
        return True
    if type(exc).__name__ == "RateLimitError":  # anthropic / groq SDKs
        return True
    text = str(exc)
    return "429" in text and ("RESOURCE_EXHAUSTED" in text or "rate limit" in text.lower())


MAX_RETRY_WAIT_SECONDS = 60
_RETRY_DELAY = re.compile(r"retry(?:Delay': '| in )(\d+(?:\.\d+)?)s", re.IGNORECASE)


def retry_after_seconds(exc: BaseException) -> float | None:
    """The shortest wait a rate-limited provider asked for, if its error says."""
    waits = []
    for err in _provider_errors(exc):
        match = _RETRY_DELAY.search(str(err)) if is_rate_limit_error(err) else None
        if match:
            waits.append(float(match.group(1)))
    return min(waits) if waits else None


_TRANSIENT_ERROR_NAMES = {
    "APIConnectionError",  # anthropic / groq SDKs (APITimeoutError subclasses it)
    "APITimeoutError",
    "InternalServerError",
    "ServiceUnavailableError",
    "OverloadedError",
}


# Groq returns HTTP 400 with these codes when a sampled output fails its own JSON or
# tool-call validation; the same request usually succeeds when sent again.
_GENERATION_FAILURE_CODES = ("json_validate_failed", "tool_use_failed")


def is_transient_error(exc: BaseException) -> bool:
    """Network failures, timeouts, provider-side 5xx errors, and random generation
    failures: errors that may succeed when retried."""
    from langchain_core.exceptions import ModelAPIError, ModelConnectionError, ModelTimeoutError

    if isinstance(exc, ModelConnectionError | ModelTimeoutError | ModelAPIError):
        return True
    if any(code in str(exc) for code in _GENERATION_FAILURE_CODES):
        return True
    return any(cls.__name__ in _TRANSIENT_ERROR_NAMES for cls in type(exc).__mro__)


def should_retry(exc: BaseException) -> bool:
    """Retry if some provider hit a short rate limit (per-minute quota) or a transient
    network/server error. Daily quotas that last hours, and errors such as a bad
    request or an unknown model, are not worth waiting for."""
    for err in _provider_errors(exc):
        if is_transient_error(err):
            return True
        if not is_rate_limit_error(err):
            continue
        match = _RETRY_DELAY.search(str(err))
        if match is None or float(match.group(1)) <= MAX_RETRY_WAIT_SECONDS:
            return True
    return False


def _build_chat_model(provider: Provider, settings: Settings) -> BaseChatModel:
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        kwargs: dict[str, Any] = {}
        if settings.anthropic_refusal_fallback:
            kwargs = {
                "betas": ["server-side-fallback-2026-07-01"],
                "model_kwargs": {"fallbacks": "default"},
            }
        return ChatAnthropic(
            model=settings.anthropic_model,
            max_tokens=settings.max_tokens,
            reasoning_effort=settings.anthropic_effort,
            max_retries=2,
            **kwargs,
        )
    if provider == "gemini":
        import os

        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
            max_output_tokens=settings.max_tokens,
            max_retries=2,
        )
    if provider == "groq":
        from langchain_groq import ChatGroq

        # Groq counts requested output tokens against its tokens-per-minute limit.
        return ChatGroq(model=settings.groq_model, max_tokens=4096, max_retries=2)
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url)
    raise ValueError(f"Unknown provider: {provider}")


def _portable_history(provider: Provider) -> RunnableLambda:
    """Rewrite replies from *other* providers into plain text + tool calls.

    Reasoning blocks (e.g. Claude thinking blocks, Gemini thought signatures) are
    only valid for the provider that produced them, so a fallback model gets the
    portable parts of those turns instead. The provider's own turns pass through
    untouched, which keeps its reasoning blocks intact across tool calls.
    """
    own_tag = _PROVIDER_TAGS[provider]

    def convert(messages: Any) -> Any:
        if not isinstance(messages, list):
            return messages
        out: list[BaseMessage] = []
        for msg in messages:
            if not isinstance(msg, AIMessage):
                out.append(msg)
                continue
            tag = msg.response_metadata.get("model_provider")
            if tag is None or tag == own_tag:
                out.append(msg)
                continue
            out.append(
                AIMessage(content=msg.text, tool_calls=msg.tool_calls, id=msg.id, name=msg.name)
            )
        return out

    return RunnableLambda(convert, name=f"portable_history[{provider}]")


def _logged(provider: Provider, runnable: Runnable) -> Runnable:
    """Log which provider served each call, and each failure that triggers a fallback."""

    def on_error(run: Any) -> None:
        reason = str(run.error).strip().splitlines()[0][:200] if run.error else "unknown error"
        logger.warning("LLM provider %s failed, trying the next one: %s", provider, reason)

    return runnable.with_listeners(
        on_end=lambda run: logger.info("LLM call served by %s", provider), on_error=on_error
    )


def provider_of(message: BaseMessage) -> str | None:
    """Which configured provider produced an AI message."""
    tag = message.response_metadata.get("model_provider")
    return next((p for p, t in _PROVIDER_TAGS.items() if t == tag), tag)


def _structured_kwargs(provider: Provider) -> dict[str, Any]:
    # Native JSON-schema output where supported: Claude Opus 5.5 rejects forced tool
    # choice, and Groq's gpt-oss models produce malformed JSON via forced tool calls.
    if provider == "groq":
        return {"method": "json_schema", "strict": True}
    if provider in ("anthropic", "gemini"):
        return {"method": "json_schema"}
    return {"method": "function_calling"}


# Providers whose free tiers have small per-minute token budgets (Groq: 8K tokens/min).
_SMALL_BUDGET_PROVIDERS: set[Provider] = {"groq", "ollama"}
_OLD_TOOL_RESULT_CHARS = 600


def _compact_history(messages: Any) -> Any:
    """Shorten tool results from earlier turns; the current turn's stay complete.

    Only used for small-budget providers. Claude's history is never rewritten,
    because editing earlier turns invalidates its thinking blocks.
    """
    if not isinstance(messages, list):
        return messages
    last_user = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    out: list[BaseMessage] = []
    for i, msg in enumerate(messages):
        text = msg.text if isinstance(msg, ToolMessage) else ""
        if i < last_user and len(text) > _OLD_TOOL_RESULT_CHARS:
            msg = msg.model_copy(
                update={"content": text[:_OLD_TOOL_RESULT_CHARS] + " ...[truncated]"}
            )
        out.append(msg)
    return out


def _preprocess(provider: Provider) -> Runnable:
    steps: Runnable = _portable_history(provider)
    if provider in _SMALL_BUDGET_PROVIDERS:
        steps = steps | RunnableLambda(_compact_history, name="compact_history")
    return steps


@dataclass
class LLMRouter:
    """An ordered set of chat models that fall back to one another."""

    models: list[tuple[Provider, BaseChatModel]]
    rate_limit_retries: int = 4
    retry_initial_wait: float = 5.0

    @classmethod
    def from_settings(cls, settings: Settings) -> LLMRouter:
        models: list[tuple[Provider, BaseChatModel]] = []
        for provider in dict.fromkeys(settings.providers):
            if not settings.provider_available(provider):
                continue
            try:
                models.append((provider, _build_chat_model(provider, settings)))
            except Exception:  # a misconfigured provider shouldn't block the others
                logger.exception("Could not initialise provider %s", provider)
        if not models:
            raise NoProviderConfiguredError(
                "No LLM provider is configured. Set at least one of ANTHROPIC_API_KEY, "
                "GOOGLE_API_KEY (free at https://aistudio.google.com/apikey), "
                "GROQ_API_KEY (free at https://console.groq.com/keys), "
                "or CAMAI_OLLAMA_ENABLED=true for a local Ollama model."
            )
        logger.info("LLM provider chain: %s", " -> ".join(p for p, _ in models))
        return cls(models, rate_limit_retries=settings.rate_limit_retries)

    @property
    def provider_names(self) -> list[str]:
        return [p for p, _ in self.models]

    def _chain(self, build: Any) -> Runnable:
        runnables = [(p, _logged(p, _preprocess(p) | build(p, m))) for p, m in self.models]

        # Unlike `with_fallbacks`, which re-raises only the first provider's error,
        # keep every error so a rate limit on a later provider can still be retried.
        def run_with_fallbacks(input: Any, config: RunnableConfig) -> Any:
            errors: list[tuple[Provider, Exception]] = []
            for provider, runnable in runnables:
                try:
                    return runnable.invoke(input, config)
                except Exception as exc:  # noqa: BLE001 - any provider failure falls back
                    errors.append((provider, exc))
            if len(errors) == 1:
                raise errors[0][1]
            raise AllProvidersFailedError(errors)

        chain: Runnable = RunnableLambda(run_with_fallbacks, name="llm_fallbacks")
        if self.rate_limit_retries <= 0:
            return chain
        # Free tiers allow only a few requests per minute. Fallbacks take over at once;
        # when every provider is rate-limited, wait and retry the whole chain.
        return chain.with_retry(
            retry_if_exception_type=should_retry,
            exponential_jitter_params={"initial": self.retry_initial_wait, "max": 30, "jitter": 2},
            stop_after_attempt=self.rate_limit_retries + 1,
        )

    def chat(self) -> Runnable:
        return self._chain(lambda p, m: m)

    def with_tools(self, tools: Sequence[Any]) -> Runnable:
        """A tool-calling model; the model decides whether to call a tool."""
        return self._chain(lambda p, m: m.bind_tools(tools))

    def structured(self, schema: type[BaseModel]) -> Runnable:
        """A model whose output is parsed and validated into `schema`."""
        return self._chain(lambda p, m: m.with_structured_output(schema, **_structured_kwargs(p)))

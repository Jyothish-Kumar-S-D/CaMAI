from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from camai.llm import LLMRouter, _portable_history
from tests.conftest import ScriptedChatModel, make_model, tool_call
from tests.test_api import create_user


def test_chat_runs_tools_and_persists_profile(make_client):
    client = make_client(
        [
            tool_call(
                "update_user_profile",
                {
                    "target_roles": ["Data Engineer"],
                    "add_skills": ["Python", "SQL"],
                    "remember": ["prefers remote work"],
                },
            ),
            tool_call("search_jobs", {"query": "data engineer"}, call_id="call_2"),
            AIMessage("Top match: Data Engineer at StreamCore."),
            AIMessage("Welcome back! Still aiming for Data Engineer roles?"),
        ]
    )
    uid = create_user(client)

    resp = client.post(
        "/chat", json={"user_id": uid, "message": "I know Python and SQL; find data jobs"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "Top match: Data Engineer at StreamCore."
    assert body["tools_used"] == ["update_user_profile", "search_jobs"]

    profile = client.get(f"/users/{uid}/profile").json()
    assert profile["target_roles"] == ["Data Engineer"]
    assert profile["skills"] == ["python", "sql"]
    assert profile["notes"] == ["prefers remote work"]

    model = client.router.models[0][1]
    # The profile saved by the first tool call is in the system prompt of the next step.
    assert "Data Engineer" in model.calls[1][0].content
    search_result = [m for m in model.calls[2] if isinstance(m, ToolMessage)][-1]
    assert "StreamCore" in search_result.content

    # A new conversation still knows the user through the persistent profile.
    resp = client.post("/chat", json={"user_id": uid, "message": "hello again"})
    new_thread = resp.json()["thread_id"]
    assert new_thread != body["thread_id"]
    system = model.calls[-1][0]
    assert isinstance(system, SystemMessage) and "prefers remote work" in system.content
    assert len(model.calls[-1]) == 2  # system + the new user message only


def test_conversation_context_is_kept_per_thread(make_client):
    client = make_client([AIMessage("Noted."), AIMessage("You said you like Rust.")])
    uid = create_user(client)

    first = client.post("/chat", json={"user_id": uid, "message": "I like Rust"}).json()
    client.post(
        "/chat",
        json={"user_id": uid, "message": "What do I like?", "thread_id": first["thread_id"]},
    )
    last_call = client.router.models[0][1].calls[-1]
    assert [m.content for m in last_call if isinstance(m, HumanMessage)] == [
        "I like Rust",
        "What do I like?",
    ]

    history = client.get(f"/users/{uid}/chat/{first['thread_id']}").json()
    assert [t["role"] for t in history] == ["user", "assistant", "user", "assistant"]


def test_threads_are_private_to_their_user(make_client):
    client = make_client([AIMessage("hi")])
    alice, bob = create_user(client, "Alice"), create_user(client, "Bob")
    thread = client.post("/chat", json={"user_id": alice, "message": "hi"}).json()["thread_id"]

    resp = client.post("/chat", json={"user_id": bob, "message": "x", "thread_id": thread})
    assert resp.status_code == 403
    assert client.get(f"/users/{bob}/chat/{thread}").status_code == 403


def test_step_limit_forces_final_answer(make_client, settings):
    settings.max_agent_steps = 1
    client = make_client(
        [
            tool_call("search_jobs"),
            AIMessage(
                "Here is what I found so far.",
                tool_calls=[{"name": "search_jobs", "args": {}, "id": "call_9"}],
            ),
        ]
    )
    uid = create_user(client)
    body = client.post("/chat", json={"user_id": uid, "message": "find jobs"}).json()
    assert body["reply"] == "Here is what I found so far."
    assert body["tools_used"] == ["search_jobs"]


def test_falls_back_to_free_provider(make_client):
    paid = make_model([], fail=True)
    free = make_model([AIMessage("Answered by the free fallback.")], provider_tag="google_genai")
    client = make_client(router=LLMRouter([("anthropic", paid), ("gemini", free)]))
    uid = create_user(client)

    body = client.post("/chat", json={"user_id": uid, "message": "hi"}).json()
    assert body["reply"] == "Answered by the free fallback."
    assert body["providers_used"] == ["gemini"]
    assert paid.calls and free.calls

    # Structured outputs fall back too.
    resp = client.post(f"/users/{uid}/recommendations")
    assert resp.status_code == 200


def test_portable_history_strips_other_providers_reasoning():
    claude_turn = AIMessage(
        content=[
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Let me search."},
        ],
        tool_calls=[{"name": "search_jobs", "args": {}, "id": "t1"}],
        response_metadata={"model_provider": "anthropic"},
    )
    history = [HumanMessage("hi"), claude_turn]

    for_gemini = _portable_history("gemini").invoke(history)
    assert for_gemini[1].content == "Let me search."
    assert for_gemini[1].tool_calls[0]["id"] == "t1"

    for_claude = _portable_history("anthropic").invoke(history)
    assert for_claude[1] is claude_turn  # own reasoning blocks are kept intact


def test_rate_limited_calls_are_retried(make_client):
    model = make_model([AIMessage("Worked after a retry.")], rate_limited_calls=2)
    client = make_client(router=LLMRouter([("gemini", model)], retry_initial_wait=0.01))
    uid = create_user(client)
    body = client.post("/chat", json={"user_id": uid, "message": "hi"}).json()
    assert body["reply"] == "Worked after a retry."
    assert len(model.calls) == 3


def test_exhausted_rate_limit_returns_429(make_client):
    model = make_model([], rate_limited_calls=99)
    client = make_client(router=LLMRouter([("gemini", model)], rate_limit_retries=0))
    uid = create_user(client)
    resp = client.post("/chat", json={"user_id": uid, "message": "hi"})
    assert resp.status_code == 429
    assert "quota" in resp.json()["detail"]


def test_daily_quota_is_not_retried():
    from langchain_core.exceptions import ModelRateLimitError

    from camai.llm import should_retry

    assert should_retry(ModelRateLimitError("429 RESOURCE_EXHAUSTED retryDelay': '10s'"))
    assert not should_retry(ModelRateLimitError("429 RESOURCE_EXHAUSTED retryDelay': '6700s'"))
    assert not should_retry(RuntimeError("boom"))


def test_transient_errors_are_retried():
    import groq
    import httpx
    from langchain_core.exceptions import ModelNotFoundError

    from camai.llm import AllProvidersFailedError, should_retry

    conn = groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"))
    assert should_retry(conn)
    assert should_retry(
        AllProvidersFailedError([("gemini", ModelNotFoundError("404")), ("groq", conn)])
    )
    assert not should_retry(ModelNotFoundError("404 model not found"))
    assert should_retry(RuntimeError("Error code: 400 - {'code': 'json_validate_failed'}"))


def test_rate_limit_on_fallback_provider_is_retried(make_client):
    from langchain_core.exceptions import ModelNotFoundError

    class BrokenModel(ScriptedChatModel):
        def _generate(self, *args, **kwargs):
            raise ModelNotFoundError("404 model not found")

    broken = BrokenModel(messages=iter([]), calls=[])
    groq = make_model(
        [AIMessage("Groq answered after its rate limit cleared.")],
        provider_tag="groq",
        rate_limited_calls=1,
    )
    router = LLMRouter([("gemini", broken), ("groq", groq)], retry_initial_wait=0.01)
    client = make_client(router=router)
    uid = create_user(client)

    body = client.post("/chat", json={"user_id": uid, "message": "hi"}).json()
    assert body["reply"] == "Groq answered after its rate limit cleared."
    assert body["providers_used"] == ["groq"]


def test_all_providers_failing_reports_every_error(make_client):
    gemini = make_model([], fail=True)
    groq = make_model([], provider_tag="groq", rate_limited_calls=99)
    router = LLMRouter([("gemini", gemini), ("groq", groq)], rate_limit_retries=0)
    client = make_client(router=router)
    uid = create_user(client)
    resp = client.post("/chat", json={"user_id": uid, "message": "hi"})
    assert resp.status_code == 429  # groq's rate limit wins over gemini's generic failure


def test_compact_history_only_shortens_earlier_tool_results():
    from camai.llm import _compact_history

    long = "x" * 5000
    history = [
        HumanMessage("first"),
        ToolMessage(long, tool_call_id="a"),
        HumanMessage("second"),
        ToolMessage(long, tool_call_id="b"),
    ]
    out = _compact_history(history)
    assert out[1].content.endswith("[truncated]") and len(out[1].content) < 700
    assert out[3].content == long  # current turn untouched
    assert history[1].content == long  # stored history not mutated

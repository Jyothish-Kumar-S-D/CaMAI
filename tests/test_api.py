from camai.config import Settings
from camai.llm import LLMRouter

RESUME = (
    "Asha Rao - Software Engineer at Acme (2023 - Present). Built REST APIs in Python and "
    "FastAPI, deployed with Docker, and prototyped a LangChain chatbot."
)


def create_user(client, name="Asha Rao") -> int:
    email = f"{name.split()[0].lower()}@example.com"
    resp = client.post("/users", json={"name": name, "email": email})
    assert resp.status_code == 201
    return resp.json()["id"]


def test_profile_crud(make_client):
    client = make_client()
    uid = create_user(client)
    dup = client.post("/users", json={"name": "Other", "email": "asha@example.com"})
    assert dup.status_code == 409

    resp = client.patch(
        f"/users/{uid}/profile",
        json={"skills": ["Python", " SQL ", "python"], "remote_preference": "remote"},
    )
    assert resp.status_code == 200
    assert resp.json()["skills"] == ["python", "sql"]
    assert client.get(f"/users/{uid}/profile").json()["remote_preference"] == "remote"
    assert client.get("/users/999/profile").status_code == 404


def test_job_search_ranks_by_profile(make_client):
    client = make_client()
    uid = create_user(client)
    client.patch(
        f"/users/{uid}/profile",
        json={
            "skills": ["python", "langchain", "langgraph", "fastapi", "llm"],
            "target_roles": ["LLM Application Engineer"],
            "years_experience": 3,
        },
    )
    results = client.get("/jobs/search", params={"user_id": uid}).json()
    assert results[0]["job"]["title"] == "LLM Application Engineer"
    assert "llm apis" in results[0]["matched_skills"]  # "llm" alias resolved
    assert results == sorted(results, key=lambda r: r["score"], reverse=True)

    remote_only = client.get("/jobs/search", params={"q": "engineer", "remote": "remote"}).json()
    assert remote_only and all(r["job"]["remote"] == "remote" for r in remote_only)


def test_resume_analysis_updates_profile(make_client):
    client = make_client()
    uid = create_user(client)

    resp = client.post(f"/users/{uid}/resume/text", json={"text": RESUME})
    assert resp.status_code == 200
    assert resp.json()["years_experience"] == 2.5

    profile = client.get(f"/users/{uid}/profile").json()
    assert profile["has_resume"] and "langchain" in profile["skills"]
    assert profile["target_roles"] == ["LLM Application Engineer", "Backend Engineer (Python)"]
    assert client.get(f"/users/{uid}/resume/analysis").json()["candidate_name"] == "Asha Rao"


def test_resume_upload_rejects_unsupported_files(make_client):
    client = make_client()
    uid = create_user(client)
    resp = client.post(
        f"/users/{uid}/resume", files={"file": ("cv.docx", b"x" * 100, "application/octet-stream")}
    )
    assert resp.status_code == 422


def test_skill_gap_and_recommendations(make_client):
    client = make_client()
    uid = create_user(client)
    assert client.post(f"/users/{uid}/skill-gap").status_code == 422  # no target roles yet

    client.patch(
        f"/users/{uid}/profile",
        json={"skills": ["python", "fastapi"], "target_roles": ["LLM Application Engineer"]},
    )
    report = client.post(f"/users/{uid}/skill-gap").json()
    assert "langgraph" in report["missing_skills"]
    assert "python" not in report["missing_skills"]
    assert report["market_skill_demand"]["python"] >= 1
    assert report["insights"]["gaps"][0]["skill"] == "langgraph"

    recs = client.post(f"/users/{uid}/recommendations", json={"focus": "agents"}).json()
    assert recs["recommended_roles"] == ["LLM Application Engineer"]


def test_no_provider_configured(make_client, monkeypatch):
    for var in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    settings = Settings(ollama_enabled=False)
    client = make_client()
    client.app.state.container._llm_factory = lambda: LLMRouter.from_settings(settings)
    uid = create_user(client)

    assert client.get("/health").json()["llm_providers"] == []
    resp = client.post("/chat", json={"user_id": uid, "message": "hi"})
    assert resp.status_code == 503
    assert "GROQ_API_KEY" in resp.json()["detail"]
    # Non-LLM endpoints keep working.
    assert client.get("/jobs/search", params={"q": "data"}).status_code == 200

"""Runs the real app, index, database and analytics MCP server. Only the model is scripted."""

import json
from contextlib import asynccontextmanager

import fakeredis
import httpx
import pytest

from conftest import ScriptedModel, document_script, tool_call
from investigator_fakes import FakeAnalyst, make_tools
from pharma_assist.api import create_app
from pharma_assist.assistant import open_assistant
from pharma_assist.config import StartupError
from pharma_assist.extraction import AdverseEvent, Reaction
from pharma_assist.graph import RouteDecision, Verdict
from pharma_assist.investigator.playbook import PlaybookStore
from pharma_assist.investigator.service import open_investigations
from pharma_assist.jobs import JobQueue

QUESTION = "What is the maximum dose of Velortin?"


@asynccontextmanager
async def running(settings, model):
    app = create_app(settings, lambda s: open_assistant(s, model))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app, raise_app_exceptions=False), base_url="http://test"
        ) as client,
    ):
        client.app = app
        yield client


async def test_ask_then_cache_then_follow_up(make_settings):
    model = document_script("Up to 2 mg weekly [1].")
    async with running(make_settings(), model) as client:
        first = (await client.post("/v1/ask", json={"question": QUESTION})).json()
        assert first["status"] == "answered"
        assert first["sources"][0]["number"] == 1
        assert not first["cached"]

        # The scripts are used up, so a second answer can only come from the cache.
        second = (await client.post("/v1/ask", json={"question": QUESTION.lower()})).json()
        assert second["cached"]
        assert second["thread_id"] != first["thread_id"]

        model.structured["RouteDecision"].append(
            RouteDecision(route="out_of_scope", question="Is that right for me?")
        )
        body = {"question": "Is that right for me?", "thread_id": second["thread_id"]}
        third = (await client.post("/v1/ask", json=body)).json()
        assert third["status"] == "out_of_scope"
        assert "Up to 2 mg weekly" in model.prompts[-1]

        metrics = (await client.get("/v1/metrics")).json()
        assert metrics["answers"] == {"answered": 2, "out_of_scope": 1}
        assert metrics["cache_hit_rate"] == 0.333


async def test_real_mcp_tool_and_missing_openfda_server(make_settings):
    sql = "SELECT COUNT(*) FROM products"
    model = ScriptedModel(
        structured={
            "RouteDecision": [RouteDecision(route="tools", question="How many products?")],
            "Verdict": [Verdict(unsupported_claims=[], grounded=True)],
        },
        chat=[tool_call("query_sales", sql=sql), tool_call("calculate", expression="5 * 2"), "5."],
    )
    async with running(make_settings(), model) as client:
        tools = (await client.get("/health")).json()["tools"]
        assert tools == ["query_sales", "calculate", "search_documents"]
        answer = (await client.post("/v1/ask", json={"question": "How many products?"})).json()
        assert [call["ok"] for call in answer["tool_calls"]] == [True, True]
        assert json.loads(answer["tool_calls"][0]["output"])["rows"] == [[5]]
        assert float(answer["tool_calls"][1]["output"]) == 10


async def test_stream_sends_steps_then_answer(make_settings):
    async with running(make_settings(), document_script("2 mg [1].")) as client:
        response = await client.post("/v1/ask/stream", json={"question": QUESTION})
        events = [e.split("\n")[0] for e in response.text.strip().split("\n\n")]
        assert events[0] == "event: step"
        assert events[-1] == "event: answer"


async def test_uploaded_document_is_searchable_and_survives_a_restart(make_settings):
    settings = make_settings()
    document = {"title": "Travel Policy", "content": "## Trains\nBook zeppelin tickets early."}
    async with running(settings, document_script("x")) as client:
        response = await client.post("/v1/documents", json=document)
        assert response.status_code == 201
        assert response.json() == {"doc_id": "travel-policy", "chunks": 1}
    async with running(settings, document_script("x")) as client:
        found = client.app.state.assistant.index.search("zeppelin tickets", 1)
        assert found[0].metadata["title"] == "Travel Policy"


async def test_extract(make_settings):
    event = AdverseEvent(
        product="Velortin",
        patient_age_years=None,
        patient_sex=None,
        reporter="patient",
        onset=None,
        outcome=None,
        serious=False,
        reactions=[Reaction(term="Vomiting", quote="throwing up")],
    )
    model = ScriptedModel(structured={"AdverseEvent": [event]})
    async with running(make_settings(), model) as client:
        text = "I have been throwing up since I started Velortin."
        result = (await client.post("/v1/extract", json={"text": text})).json()
        assert result["missing_elements"] == ["patient"]


@pytest.mark.parametrize(
    "body",
    [{}, {"question": "  "}, {"question": QUESTION, "extra": 1}, {"question": "x" * 2001}],
)
async def test_invalid_requests(make_settings, body):
    async with running(make_settings(), document_script("x")) as client:
        response = await client.post("/v1/ask", json=body)
        assert response.status_code == 422
        assert response.json()["error"]["request_id"] == response.headers["X-Request-ID"]


async def test_api_key(make_settings):
    async with running(make_settings(api_key="secret"), document_script("2 mg [1].")) as client:
        assert (await client.post("/v1/ask", json={"question": QUESTION})).status_code == 401
        headers = {"X-API-Key": "secret"}
        response = await client.post("/v1/ask", json={"question": QUESTION}, headers=headers)
        assert response.status_code == 200
        assert (await client.get("/health")).status_code == 200


class ProviderError(Exception):
    def __init__(self, status_code):
        super().__init__("secret detail")
        self.status_code = status_code


@pytest.mark.parametrize(
    ("error", "status"),
    [(ProviderError(429), 503), (ProviderError(401), 502), (RuntimeError("secret detail"), 500)],
)
async def test_failures_are_reported_without_details(make_settings, error, status):
    async with running(make_settings(), document_script(error)) as client:
        response = await client.post("/v1/ask", json={"question": QUESTION})
        assert response.status_code == status
        assert "secret detail" not in response.text


async def test_busy_and_slow(make_settings):
    async with running(make_settings(max_concurrent_requests=1), document_script("x")) as client:
        await client.app.state.slots.acquire()
        response = await client.post("/v1/ask", json={"question": QUESTION})
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "5"
    async with running(make_settings(request_timeout_s=0), document_script("x")) as client:
        response = await client.post("/v1/ask", json={"question": QUESTION})
        assert response.status_code == 504


async def test_second_process_gets_a_clear_message(make_settings):
    settings = make_settings()
    async with running(settings, document_script("x")):
        with pytest.raises(StartupError, match="in use"):
            async with open_assistant(settings, document_script("x")):
                pass


async def test_jobs_need_redis(make_settings):
    async with running(make_settings(), document_script("x")) as client:
        response = await client.post("/v1/extract/jobs", json={"text": "A nurse reported nausea."})
        assert response.status_code == 503
        client.app.state.assistant.jobs = JobQueue(fakeredis.FakeAsyncRedis(decode_responses=True))
        response = await client.post("/v1/extract/jobs", json={"text": "A nurse reported nausea."})
        assert response.status_code == 202
        job = (await client.get(f"/v1/extract/jobs/{response.json()['job_id']}")).json()
        assert job["status"] == "queued"
        assert (await client.get("/v1/extract/jobs/unknown")).status_code == 404


async def test_investigation_from_question_to_approval(make_settings):
    settings = make_settings(openfda_mcp_url=None)
    async with running(settings, document_script("x")) as client:
        health = (await client.get("/health")).json()
        assert health["investigations"]
        assert health["tools"] == [
            "query_sales",
            "calculate",
            "get_drug_label",
            "top_reported_reactions",
            "search_documents",
        ]
        path = settings.state_dir / "test.db"
        store = PlaybookStore(settings.playbooks_dir)
        async with open_investigations(path, FakeAnalyst(), make_tools(), store) as service:
            client.app.state.assistant.investigations = service
            body = {"question": "Can metformin cause lactic acidosis?"}
            started = await client.post("/v1/investigations", json=body)
            assert started.status_code == 202
            url = f"/v1/investigations/{started.json()['id']}"
            await service.wait(started.json()["id"])
            found = (await client.get(url)).json()
            assert (found["status"], found["verdict"]) == ("waiting", "possible signal")
            assert len(found["network"]["nodes"]) == 6

            assert (await client.post(f"{url}/review", json={"decision": "yes"})).status_code == 422
            review = {"decision": "approve", "reviewer": "Dr Rao"}
            assert (await client.post(f"{url}/review", json=review)).status_code == 200
            await service.wait(started.json()["id"])
            assert (await client.get(url)).json()["status"] == "approved"
            assert (await client.post(f"{url}/review", json=review)).status_code == 409
            assert len((await client.get("/v1/investigations")).json()) == 1
            assert (await client.get("/v1/investigations/none")).status_code == 404


async def test_investigations_are_off_without_the_fda_server(make_settings):
    async with running(make_settings(), document_script("x")) as client:
        body = {"question": "Can metformin cause lactic acidosis?"}
        assert (await client.post("/v1/investigations", json=body)).status_code == 503


async def test_pages_load(make_settings):
    async with running(make_settings(), document_script("x")) as client:
        for path in ("/", "/ask"):
            assert "<!DOCTYPE html>" in (await client.get(path)).text

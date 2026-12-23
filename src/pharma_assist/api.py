"""The REST API."""

import asyncio
import json
import logging
import secrets
import time
import uuid
from collections import Counter, deque
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from pharma_assist import __version__
from pharma_assist.assistant import Answer, Assistant, InvalidDocumentError, open_assistant
from pharma_assist.config import Settings, get_settings
from pharma_assist.extraction import ExtractionResult
from pharma_assist.investigator.service import Investigation, InvestigationService, ReviewError
from pharma_assist.investigator.workflow import Review
from pharma_assist.jobs import Job, JobQueue

logger = logging.getLogger("pharma_assist.api")
PAGES = Path(__file__).parent / "static"


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class AskRequest(ApiModel):
    question: str = Field(min_length=3, max_length=2000)
    thread_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9-]{8,64}$",
        description="Send the thread_id of an earlier answer to ask a follow-up",
    )
    use_cache: bool = True


class InvestigationRequest(ApiModel):
    question: str = Field(
        min_length=5, max_length=300, examples=["Can metformin cause lactic acidosis?"]
    )


class ExtractRequest(ApiModel):
    text: str = Field(min_length=20, max_length=20_000)


class DocumentRequest(ApiModel):
    title: str = Field(min_length=3, max_length=120, pattern=r"^[^\r\n]+$")
    content: str = Field(min_length=20, max_length=200_000, description="Markdown text")


class DocumentResponse(BaseModel):
    doc_id: str
    chunks: int


class Metrics:
    """Simple in-process counters. LangSmith gives full traces when its keys are set."""

    def __init__(self) -> None:
        self.answers: Counter[str] = Counter()
        self.cache_hits = 0
        self.errors = 0
        self._latencies: deque[int] = deque(maxlen=1000)

    def record(self, answer: Answer) -> None:
        self.answers[answer.status] += 1
        self.cache_hits += answer.cached
        self._latencies.append(answer.latency_ms)

    def snapshot(self) -> dict[str, Any]:
        latencies = list(self._latencies) or [0]
        total = sum(self.answers.values())
        return {
            "answers": dict(self.answers),
            "errors": self.errors,
            "cache_hit_rate": round(self.cache_hits / total, 3) if total else 0,
            "latency_ms": {
                "p50": int(np.percentile(latencies, 50)),
                "p95": int(np.percentile(latencies, 95)),
            },
        }


def get_assistant(request: Request) -> Assistant:
    return request.app.state.assistant


async def check_api_key(
    request: Request, x_api_key: Annotated[str | None, Header()] = None
) -> None:
    expected = request.app.state.settings.api_key
    if expected is None:
        return
    # compare_digest takes the same time for any wrong key, so timing reveals nothing.
    if not secrets.compare_digest((x_api_key or "").encode(), expected.get_secret_value().encode()):
        raise HTTPException(401, "Missing or wrong X-API-Key header.")


@asynccontextmanager
async def request_slot(request: Request) -> AsyncIterator[None]:
    """Limit time and concurrency. Extra requests are refused at once instead of piling up."""
    slots: asyncio.Semaphore = request.app.state.slots
    if slots.locked():
        raise HTTPException(503, "The service is busy. Try again shortly.", {"Retry-After": "5"})
    async with slots, asyncio.timeout(request.app.state.settings.request_timeout_s):
        yield


AssistantDep = Annotated[Assistant, Depends(get_assistant)]
router = APIRouter(prefix="/v1", dependencies=[Depends(check_api_key)])


@router.post("/ask", summary="Answer a question with sources")
async def ask(body: AskRequest, request: Request, assistant: AssistantDep) -> Answer:
    async with request_slot(request):
        answer = await assistant.ask(body.question, body.thread_id, body.use_cache)
    request.app.state.metrics.record(answer)
    return answer


@router.post("/ask/stream", summary="Same as /ask, but sends each step as a server-sent event")
async def ask_stream(
    body: AskRequest, request: Request, assistant: AssistantDep
) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        # The 200 status is already sent, so problems are reported as an event.
        try:
            async with request_slot(request):
                async for item in assistant.stream(body.question, body.thread_id, body.use_cache):
                    if isinstance(item, Answer):
                        request.app.state.metrics.record(item)
                        yield _sse("answer", item.model_dump())
                    else:
                        yield _sse("step", {"message": item})
        except Exception as exc:
            request.app.state.metrics.errors += 1
            status, message = describe_error(exc)
            yield _sse("error", {"status": status, "message": message})

    return StreamingResponse(events(), media_type="text/event-stream")


@router.post("/extract", summary="Extract an adverse event from free text")
async def extract(
    body: ExtractRequest, request: Request, assistant: AssistantDep
) -> ExtractionResult:
    async with request_slot(request):
        return await assistant.extract(body.text)


def get_investigations(assistant: AssistantDep) -> InvestigationService:
    if assistant.investigations is None:
        raise HTTPException(503, "Investigations are off because a data source is not connected.")
    return assistant.investigations


InvestigationsDep = Annotated[InvestigationService, Depends(get_investigations)]


@router.post("/investigations", status_code=202, summary="Start a drug safety investigation")
async def start_investigation(
    body: InvestigationRequest, investigations: InvestigationsDep
) -> Investigation:
    return await investigations.start(body.question)


@router.get("/investigations", summary="List recent investigations")
async def list_investigations(investigations: InvestigationsDep) -> list[Investigation]:
    return await investigations.recent()


@router.get("/investigations/{investigation_id}", summary="Progress, evidence graph and report")
async def get_investigation(
    investigation_id: str, investigations: InvestigationsDep
) -> Investigation:
    found = await investigations.get(investigation_id)
    if found is None:
        raise HTTPException(404, "No such investigation.")
    return found


@router.post("/investigations/{investigation_id}/review", summary="Approve, reject or look further")
async def review_investigation(
    investigation_id: str, body: Review, investigations: InvestigationsDep
) -> Investigation:
    try:
        return await investigations.review(investigation_id, body)
    except ReviewError as exc:
        raise HTTPException(409, str(exc)) from exc


def get_jobs(assistant: AssistantDep) -> JobQueue:
    if assistant.jobs is None:
        raise HTTPException(503, "Background jobs need Redis. Set APP_REDIS_URL.")
    return assistant.jobs


JobsDep = Annotated[JobQueue, Depends(get_jobs)]


@router.post("/extract/jobs", status_code=202, summary="Queue a report for extraction")
async def queue_extraction(body: ExtractRequest, jobs: JobsDep) -> Job:
    return await jobs.submit(body.text)


@router.get("/extract/jobs/{job_id}", summary="Get the state and result of a queued report")
async def extraction_job(job_id: str, jobs: JobsDep) -> Job:
    job = await jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "No such job. Results are kept for a day.")
    return job


@router.post("/documents", status_code=201, summary="Add or replace a document")
async def add_document(body: DocumentRequest, assistant: AssistantDep) -> DocumentResponse:
    doc_id, chunks = await assistant.add_document(body.title, body.content)
    return DocumentResponse(doc_id=doc_id, chunks=chunks)


@router.get("/metrics", summary="Counts, cache hit rate and latency")
async def metrics(request: Request) -> dict[str, Any]:
    return request.app.state.metrics.snapshot()


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def describe_error(exc: Exception) -> tuple[int, str]:
    """Pick a status and a safe message. Details go to the log, never to the caller."""
    match exc:
        case StarletteHTTPException():
            return exc.status_code, str(exc.detail)
        case InvalidDocumentError():
            return 422, str(exc)
        case TimeoutError():
            return 504, "The request took too long."
    provider_status = getattr(exc, "status_code", None)
    logger.error("Request failed", exc_info=exc)
    if provider_status == 429:
        return 503, "The model provider's rate limit was reached. Try again shortly."
    if provider_status in (401, 403):
        return 502, "The model provider rejected the server's API key."
    if isinstance(provider_status, int):
        return 502, "The model provider returned an error."
    return 500, "Something went wrong on the server."


def create_app(
    settings: Settings | None = None,
    opener: Callable[[Settings], AbstractAsyncContextManager[Assistant]] = open_assistant,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with opener(settings) as assistant:
            app.state.assistant = assistant
            yield

    app = FastAPI(
        title="Pharma Assist",
        version=__version__,
        description="Answers with sources over documents, sales data and public FDA data.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.metrics = Metrics()
    app.state.slots = asyncio.Semaphore(settings.max_concurrent_requests)
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    async def home() -> FileResponse:
        return FileResponse(PAGES / "investigate.html")

    @app.get("/ask", include_in_schema=False)
    async def ask_page() -> FileResponse:
        return FileResponse(PAGES / "ask.html")

    @app.get("/health", summary="Is the service up, and what is loaded?")
    async def health(assistant: AssistantDep) -> dict[str, Any]:
        return {
            "status": "ok",
            "model": settings.llm_model,
            "chunks": assistant.index.chunk_count,
            "tools": assistant.tool_names,
            "investigations": assistant.investigations is not None,
        }

    @app.middleware("http")
    async def handle_request(request: Request, call_next: Any) -> Response:
        """Give each request an id, log it, and turn unexpected errors into clean JSON."""
        request_id = request.state.request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            app.state.metrics.errors += 1
            response = _error_response(request, *describe_error(exc))
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s %s %.0fms id=%s",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
            request_id,
        )
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        response = _error_response(request, exc.status_code, str(exc.detail))
        response.headers.update(exc.headers or {})
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        problems = [f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in exc.errors()]
        return _error_response(request, 422, "; ".join(problems))

    return app


def _error_response(request: Request, status: int, message: str) -> JSONResponse:
    """Every error has the same shape, so clients need one way to handle them."""
    body = {"status": status, "message": message, "request_id": request.state.request_id}
    return JSONResponse({"error": body}, status_code=status)

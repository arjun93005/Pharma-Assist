"""Connects the parts and answers questions. The API, command line and evaluation all use this."""

import asyncio
import hashlib
import logging
import os
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel
from qdrant_client import QdrantClient

from pharma_assist.cache import AnswerCache, MemoryStore, RedisStore, critical_terms
from pharma_assist.config import Settings, StartupError
from pharma_assist.database import ensure_database
from pharma_assist.extraction import ExtractionResult, extract_adverse_event
from pharma_assist.graph import (
    Passage,
    Route,
    Status,
    ToolCall,
    build_graph,
    cited_numbers,
    new_turn,
)
from pharma_assist.investigator.playbook import PlaybookStore
from pharma_assist.investigator.service import InvestigationService, open_investigations
from pharma_assist.investigator.workflow import REQUIRED_TOOLS
from pharma_assist.jobs import JobQueue
from pharma_assist.llm import Analyst, create_chat_model, create_investigator_model
from pharma_assist.prompts import PROMPT_VERSION
from pharma_assist.rag.chunking import load_sources, parse_markdown, slugify
from pharma_assist.rag.embeddings import create_embeddings
from pharma_assist.rag.index import DocumentIndex, HybridRetriever

logger = logging.getLogger(__name__)


class InvalidDocumentError(ValueError):
    """The document cannot be stored. The message is safe to show to the caller."""


class Source(BaseModel):
    number: int
    title: str
    section: str
    text: str


class Answer(BaseModel):
    answer: str
    status: Status
    route: Route
    sources: list[Source]
    tool_calls: list[ToolCall]
    steps: list[str]
    thread_id: str
    cached: bool = False
    latency_ms: int = 0


class Assistant:
    def __init__(
        self,
        settings: Settings,
        model: BaseChatModel,
        embeddings: Embeddings,
        index: DocumentIndex,
        graph: CompiledStateGraph,
        cache: AnswerCache,
        tool_names: list[str],
        jobs: JobQueue | None = None,
        investigations: InvestigationService | None = None,
    ) -> None:
        self._settings = settings
        self._model = model
        self._embeddings = embeddings
        self._graph = graph
        self._cache = cache
        self.index = index
        self.tool_names = tool_names
        self.jobs = jobs  # None when Redis is not configured
        self.investigations = investigations  # None when a data source is not connected

    @property
    def _namespace(self) -> str:
        """Cached answers stop matching when the documents, model or prompts change."""
        parts = f"{self._settings.llm_model}|{self._settings.embedding_model}|{PROMPT_VERSION}"
        digest = hashlib.sha256(f"{parts}|{self.index.version}".encode()).hexdigest()[:16]
        return f"pharma-assist:{digest}"

    @property
    def _product_names(self) -> frozenset[str]:
        return frozenset(title.split()[0].lower() for title in self.index.titles)

    async def ask(
        self, question: str, thread_id: str | None = None, use_cache: bool = True
    ) -> Answer:
        async for event in self.stream(question, thread_id, use_cache):
            if isinstance(event, Answer):
                return event
        raise RuntimeError("The workflow ended without an answer.")

    async def stream(
        self, question: str, thread_id: str | None = None, use_cache: bool = True
    ) -> AsyncIterator[str | Answer]:
        """Yield each step as it happens, then the answer.

        The answer is not streamed word by word, because it must pass verification first.
        """
        started = time.perf_counter()
        # A follow-up depends on its conversation, so only the first question can use the cache.
        use_cache = use_cache and thread_id is None
        thread_id = thread_id or uuid.uuid4().hex
        config: Any = {"configurable": {"thread_id": thread_id}, "run_name": "pharma-assist"}
        namespace, terms = self._namespace, critical_terms(question, self._product_names)
        vector: list[float] = []

        if use_cache:
            hit = await self._cache.get_exact(namespace, question)
            if hit is None:
                vector = await asyncio.to_thread(self._embeddings.embed_query, question)
                hit = await self._cache.get_similar(namespace, vector, terms)
            if hit is not None:
                # Record the turn so that a follow-up question still has its context.
                turn = {"messages": [HumanMessage(question), AIMessage(hit["answer"])]}
                await self._graph.aupdate_state(config, turn, as_node="finish")
                yield Answer(
                    **{**hit, "thread_id": thread_id, "cached": True, "steps": ["Found in cache"]},
                    latency_ms=_elapsed_ms(started),
                )
                return

        state: dict[str, Any] = {}
        shown = 0
        async for state in self._graph.astream(new_turn(question), config, stream_mode="values"):
            for step in state["steps"][shown:]:
                yield step
            shown = len(state["steps"])

        answer = Answer(
            answer=state["draft"],
            status=state["status"],
            route=state["route"],
            sources=_cited_sources(state["draft"], state["passages"]),
            tool_calls=state["tool_calls"],
            steps=state["steps"],
            thread_id=thread_id,
            latency_ms=_elapsed_ms(started),
        )
        # Tool results can change at any time, so only document answers are cached.
        if use_cache and answer.status == "answered" and answer.route == "documents":
            stored = answer.model_dump(exclude={"thread_id", "cached", "latency_ms"})
            await self._cache.set(namespace, question, vector, terms, stored)
        yield answer

    async def extract(self, text: str) -> ExtractionResult:
        return await extract_adverse_event(self._model, text)

    async def add_document(self, title: str, content: str) -> tuple[str, int]:
        """Save and index a document. The same title replaces the earlier version."""
        doc_id = slugify(title)
        if not doc_id:
            raise InvalidDocumentError("The title needs a letter from A to Z or a digit.")
        text = f"# {title}\n\n{content}"
        chunks = await asyncio.to_thread(self.index.upsert, parse_markdown(text, doc_id))
        self._settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        path = self._settings.uploads_dir / f"{doc_id}.md"
        await asyncio.to_thread(path.write_text, text, encoding="utf-8")
        return doc_id, chunks


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _cited_sources(answer: str, passages: list[Passage]) -> list[Source]:
    return [
        Source(
            number=n,
            title=passages[n - 1]["title"],
            section=passages[n - 1]["section"],
            text=passages[n - 1]["text"],
        )
        for n in cited_numbers(answer, len(passages))
    ]


def build_index(settings: Settings, embeddings: Embeddings) -> tuple[DocumentIndex, QdrantClient]:
    if settings.qdrant_url:
        client = QdrantClient(url=settings.qdrant_url)
    else:
        try:
            client = QdrantClient(path=str(settings.index_dir))
        except RuntimeError as exc:  # the on-disk index allows one process at a time
            raise StartupError(
                "The document index is in use. Stop the running server, or set APP_QDRANT_URL."
            ) from exc
    index = DocumentIndex(
        client, embeddings, settings.embedding_model, settings.chunk_size, settings.chunk_overlap
    )
    result = index.sync(load_sources(settings.corpus_dir, settings.uploads_dir))
    logger.info("Index ready: %s", result)
    return index, client


async def load_tools(settings: Settings, stack: AsyncExitStack) -> list[BaseTool]:
    """Connect to each MCP server on its own, so one that is down does not stop the others."""
    # A child process gets only what it needs. The model provider's key is not on this list.
    shared = ("PATH", "HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE", "OPENFDA_API_KEY", "NCBI_API_KEY")
    env = {name: os.environ[name] for name in shared if name in os.environ}
    env["APP_DATA_DIR"] = str(settings.data_dir)

    def child(module: str) -> dict[str, Any]:
        args = ["-m", f"pharma_assist.mcp_servers.{module}"]
        return {"transport": "stdio", "command": sys.executable, "args": args, "env": env}

    servers: dict[str, Any] = {name: child(name) for name in ("analytics", "openfda", "pubmed")}
    if settings.openfda_mcp_url:
        servers["openfda"] = {"transport": "streamable_http", "url": settings.openfda_mcp_url}
    client = MultiServerMCPClient(servers)

    tools: list[BaseTool] = []
    for name, server in servers.items():
        if server["transport"] == "stdio":
            # One long-lived session, because starting a process for every call is slow.
            session = await stack.enter_async_context(client.session(name))
            tools += await load_mcp_tools(session)
            continue
        try:
            async with asyncio.timeout(5):
                tools += await client.get_tools(server_name=name)
        except Exception as exc:
            logger.warning("The %s tools are off: no server at %s", name, server["url"])
            logger.debug("%s connection error: %r", name, exc)
    return tools


@asynccontextmanager
async def open_assistant(
    settings: Settings, model: BaseChatModel | None = None
) -> AsyncIterator[Assistant]:
    """Start everything the assistant needs, and close it afterwards."""
    async with AsyncExitStack() as stack:
        investigator_model = model or create_investigator_model(
            settings.llm_model, settings.llm_timeout_s
        )
        model = model or create_chat_model(
            settings.llm_model, settings.llm_timeout_s, settings.llm_max_retries
        )
        ensure_database(settings.database_path)
        embeddings = create_embeddings(settings.embedding_model)
        index, qdrant = await asyncio.to_thread(build_index, settings, embeddings)
        stack.callback(qdrant.close)

        store: MemoryStore | RedisStore = MemoryStore()
        jobs = None
        if settings.redis_url:
            from redis.asyncio import Redis

            redis = Redis.from_url(settings.redis_url, decode_responses=True)
            stack.push_async_callback(redis.aclose)
            store = RedisStore(redis)
            jobs = JobQueue(redis)

        all_tools = await load_tools(settings, stack)
        # The investigator has its own tools. Fewer choices help the question-answering agent.
        tools = [tool for tool in all_tools if tool.name not in REQUIRED_TOOLS]
        investigations = None
        if {tool.name for tool in all_tools} >= set(REQUIRED_TOOLS):
            investigations = await stack.enter_async_context(
                open_investigations(
                    settings.state_dir / "investigations.db",
                    Analyst(investigator_model),
                    all_tools,
                    PlaybookStore(settings.playbooks_dir),
                )
            )
        graph = build_graph(
            model,
            HybridRetriever(index=index, k=settings.top_k),
            tools,
            max_rewrites=settings.max_rewrites,
            max_tool_rounds=settings.max_tool_rounds,
            checkpointer=InMemorySaver(),
        )
        cache = AnswerCache(store, settings.cache_ttl_s, settings.semantic_cache_threshold)
        names = [tool.name for tool in tools] + ["search_documents"]
        yield Assistant(
            settings, model, embeddings, index, graph, cache, names, jobs, investigations
        )

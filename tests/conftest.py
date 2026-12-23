from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field
from qdrant_client import QdrantClient

from pharma_assist.config import PROJECT_ROOT, Settings
from pharma_assist.graph import RelevantPassages, RouteDecision, Verdict
from pharma_assist.rag.chunking import load_sources
from pharma_assist.rag.embeddings import HashEmbeddings
from pharma_assist.rag.index import DocumentIndex

CORPUS = PROJECT_ROOT / "data" / "corpus"


class ScriptedModel(BaseChatModel):
    """Plays back prepared replies, so tests check our logic and never call a real model."""

    structured: dict[str, list[Any]] = Field(default_factory=dict)
    chat: list[Any] = Field(default_factory=list)
    prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
        self.prompts.append("\n".join(str(m.content) for m in messages))
        reply = self.chat.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = reply if isinstance(reply, AIMessage) else AIMessage(reply)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        def reply(messages: Any) -> Any:
            self.prompts.append("\n".join(str(m.content) for m in messages))
            return self.structured[schema.__name__].pop(0)

        return RunnableLambda(reply)


def tool_call(name: str, call_id: str = "call-1", **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def document_script(answer: str, question: str = "What is the maximum dose of Velortin?") -> Any:
    """Replies for one document question that succeeds at the first attempt."""
    return ScriptedModel(
        structured={
            "RouteDecision": [RouteDecision(route="documents", question=question)],
            "RelevantPassages": [RelevantPassages(passage_numbers=[1, 2])],
            "Verdict": [Verdict(unsupported_claims=[], grounded=True)],
        },
        chat=[answer],
    )


@pytest.fixture
def index() -> DocumentIndex:
    index = DocumentIndex(QdrantClient(":memory:"), HashEmbeddings(), "test", 700, 80)
    index.sync(load_sources(CORPUS))
    return index


@pytest.fixture
def make_settings(tmp_path: Path) -> Callable[..., Settings]:
    """Settings that use offline embeddings and a temporary data folder."""

    def make(**overrides: Any) -> Settings:
        corpus = tmp_path / "corpus"
        if not corpus.exists():
            corpus.mkdir()
            for path in CORPUS.glob("*.md"):
                (corpus / path.name).write_bytes(path.read_bytes())
        # Port 9 refuses connections, which also tests starting without the openFDA server.
        defaults = {
            "embedding_model": "hash",
            "data_dir": tmp_path,
            "openfda_mcp_url": "http://127.0.0.1:9/mcp",
        }
        return Settings(**{**defaults, **overrides})

    return make

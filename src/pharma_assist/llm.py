"""The only module that knows how to create a language model."""

from typing import Any, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ValidationError

from pharma_assist.config import StartupError
from pharma_assist.disk_cache import DiskCache

SchemaT = TypeVar("SchemaT", bound=BaseModel)

# Groq stops a reply after 2048 tokens by default. Its models think first, which can use up that
# limit and leave a long answer cut off or empty. Groq also counts the limit itself as use, so only
# the investigator, which reads several studies in one call, asks for more.
GROQ_LONG_REPLY = 4096


def create_chat_model(
    name: str, timeout_s: float = 30, max_retries: int = 2, long_replies: bool = False
) -> BaseChatModel:
    """Create a model from "provider:model", e.g. "openai:gpt-5-mini" or "ollama:llama3.1"."""
    options: dict[str, Any] = {}
    # The Ollama and Bedrock clients configure these in their own way.
    if not name.startswith(("ollama:", "bedrock")):
        options = {"timeout": timeout_s, "max_retries": max_retries}
    if long_replies and name.startswith("groq:"):
        options["max_tokens"] = GROQ_LONG_REPLY
    try:
        return init_chat_model(name, **options)
    except Exception as exc:  # each provider raises its own error for a missing key or package
        raise StartupError(f"Cannot use the model '{name}'. Check .env. Details: {exc}") from exc


def create_investigator_model(name: str, timeout_s: float = 30) -> BaseChatModel:
    """A model for investigations. Nobody waits on the line, so it is patient with rate limits."""
    return create_chat_model(name, timeout_s, max_retries=8, long_replies=True)


def structured(model: BaseChatModel, schema: type[SchemaT]) -> Runnable[Any, SchemaT]:
    """Make the model answer with JSON that matches `schema`, retrying one bad reply."""
    return model.with_structured_output(schema, method="json_schema").with_retry(
        stop_after_attempt=2
    )


class BadReplyError(Exception):
    """The model was reached, but its reply did not have the required form."""


def is_bad_reply(exc: Exception) -> bool:
    """Tell an unusable reply from problems such as rate limits, which must not be hidden."""
    if isinstance(exc, (OutputParserException, ValidationError)):
        return True
    # Groq checks the reply itself and reports a bad one as an error with this code.
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else None
    return isinstance(error, dict) and error.get("code") == "json_validate_failed"


class Analyst:
    """Asks a model one question at a time and returns checked data, never free text.

    With a cache, the same question gets the same answer. Benchmarks use this, so that a change to
    one setting is compared with everything else held still. `sample` asks for a fresh set.
    """

    def __init__(
        self, model: BaseChatModel, name: str = "", cache: DiskCache | None = None, sample: int = 0
    ) -> None:
        self._model = model
        self._name = name
        self._cache = cache
        self._sample = sample

    async def ask(self, schema: type[SchemaT], instructions: str, content: str) -> SchemaT:
        key = DiskCache.key(
            self._name, self._sample, schema.model_json_schema(), instructions, content
        )
        if self._cache and (saved := self._cache.get(key)):
            return schema.model_validate_json(saved)
        try:
            answer = await structured(self._model, schema).ainvoke(
                [SystemMessage(instructions), HumanMessage(content)]
            )
        except Exception as exc:
            if is_bad_reply(exc):
                raise BadReplyError(f"The model gave no valid {schema.__name__}.") from exc
            raise
        if self._cache:
            self._cache.set(key, answer.model_dump_json())
        return answer

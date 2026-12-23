"""Extraction component: turns a free-text safety report into structured data."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from pharma_assist import prompts
from pharma_assist.llm import structured


class Reaction(BaseModel):
    term: str = Field(description="Short medical name of the reaction")
    quote: str = Field(description="Exact words from the text that describe it")


class AdverseEvent(BaseModel):
    """What the model extracts."""

    product: str | None
    patient_age_years: int | None
    patient_sex: str | None
    reporter: str | None = Field(description="Who reported it, such as nurse or patient")
    onset: str | None = Field(description="When it started, as written in the text")
    outcome: str | None
    serious: bool
    reactions: list[Reaction]


class ExtractionResult(BaseModel):
    """The extracted event plus checks made in code, not by the model."""

    event: AdverseEvent
    missing_elements: list[str] = Field(description="Missing parts of a valid safety case")
    unverified_reactions: list[str] = Field(description="Reactions whose quote is not in the text")


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def check_event(event: AdverseEvent, text: str) -> ExtractionResult:
    required = {
        "patient": event.patient_age_years is not None or event.patient_sex,
        "reporter": event.reporter,
        "product": event.product,
        "adverse event": event.reactions,
    }
    source = _normalise(text)
    return ExtractionResult(
        event=event,
        missing_elements=[name for name, value in required.items() if not value],
        unverified_reactions=[
            r.term for r in event.reactions if not r.quote or _normalise(r.quote) not in source
        ],
    )


async def extract_adverse_event(model: BaseChatModel, text: str) -> ExtractionResult:
    event = await structured(model, AdverseEvent).ainvoke(
        [SystemMessage(prompts.EXTRACTOR), HumanMessage(text)]
    )
    return check_event(event, text)

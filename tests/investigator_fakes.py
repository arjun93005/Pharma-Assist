"""A small pretend world for testing the investigator: a scripted analyst and pretend tools."""

import json

from langchain_core.tools import tool

from pharma_assist.investigator.workflow import (
    Critique,
    Finding,
    LabelReading,
    Plan,
    Report,
    StudyReading,
    StudyReadings,
)

LABEL = {"labels": 9, "labels_mentioning": 4, "label_read": "metformin (oral)", "label_id": "abc"}
QUOTE = "The risk was two times higher with the drug"

PLAN = Plan(
    is_safety_question=True,
    drug="metformin",
    reaction="lactic acidosis",
    meddra_terms=["Lactic acidosis"],
    label_terms=["lactic acidosis"],
    literature_query="metformin AND lactic acidosis",
)
STUDY = StudyReading(
    pmid="1",
    stance="supports",
    subject="this drug",
    same_reaction=True,
    ratio_low=None,
    ratio_high=None,
    design="observational study",
    quote=QUOTE,
    finding="Risk doubled.",
)


class FakeAnalyst:
    """Answers by the type that is asked for. An answer can be a value or a function."""

    def __init__(self, **answers):
        self.asked = []
        self.answers = {
            "Plan": PLAN,
            "LabelReading": LabelReading(warns=False, quote=""),
            "StudyReadings": StudyReadings(studies=[STUDY]),
            "Critique": Critique(alternative_explanations=["Kidney disease"], follow_ups=[]),
            "Report": Report(
                summary="A summary.",
                findings=[Finding(statement="More reports.", evidence_ids=["FAERS-1"])],
                limitations=["Reports are voluntary."],
                next_step="Discuss it.",
            ),
            **answers,
        }

    async def ask(self, schema, instructions, content):
        self.asked.append((schema.__name__, instructions, content))
        answer = self.answers[schema.__name__]
        return (answer(instructions, content) if callable(answer) else answer).model_copy(deep=True)

    def count(self, name):
        return sum(1 for asked, *_ in self.asked if asked == name)


def statistics(prr=4.0, reports=50, high=5.0):
    return {
        "terms": ["LACTIC ACIDOSIS"],
        "reports": reports,
        "expected": 12.0,
        "prr": prr,
        "ror": prr,
        "ror_low": 1.0,
        "ror_high": high,
        "chi_squared": 90.0,
    }


def make_tools(stats=None, excerpts=(), fail=(), calls=None):
    """Tools that return prepared data. `fail` names tools that raise an error."""
    calls = [] if calls is None else calls

    def answer(name, args, value):
        calls.append((name, args))
        if name in fail:
            raise RuntimeError("service down")
        return json.dumps(value(args) if callable(value) else value)

    @tool
    def report_statistics(drug: str, reaction_terms: list[str]) -> str:
        """Compare reports."""
        return answer("report_statistics", drug, stats or statistics())

    @tool
    def search_label_safety(drug: str, terms: list[str]) -> str:
        """Search the label."""
        return answer("search_label_safety", drug, LABEL | {"excerpts": list(excerpts)})

    @tool
    def search_pubmed(query: str, limit: int = 6) -> str:
        """Search PubMed."""
        article = {
            "pmid": "1",
            "title": "A study",
            "types": ["Journal Article"],
            "year": "2020",
            "abstract": f"Methods. {QUOTE}.",
            "url": "https://pubmed.ncbi.nlm.nih.gov/1/",
        }
        return answer("search_pubmed", query, {"articles": [article]})

    @tool
    def confirm_drug(drug: str, asked_words: list[str]) -> str:
        """Confirm the drug."""
        known = [word for word in asked_words if word == "glucophage"]
        found = {"confirmed": bool(known), "asked_as": "".join(known)}
        return answer("confirm_drug", asked_words, found)

    return [confirm_drug, report_statistics, search_label_safety, search_pubmed]

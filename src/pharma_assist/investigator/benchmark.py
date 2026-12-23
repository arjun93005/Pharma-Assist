"""Scores the investigator on drug and reaction pairs whose answer is already known.

The label is hidden by default. It would simply give the answer away, and in real life the
interesting risks are the ones that are not on the label yet.
"""

import json
from pathlib import Path
from typing import Any, Literal

from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from pharma_assist.investigator.playbook import Playbook
from pharma_assist.investigator.workflow import evidence_graph, new_investigation

Split = Literal["dev", "holdout"]
POSITIVE = ("known risk", "possible signal")


class Case(BaseModel):
    drug: str
    reaction: str
    linked: bool
    split: Split
    # Set for the hard cases: why it is hard, and what the right answer rests on.
    trap: str = ""
    basis: str = ""
    source: str = ""

    @property
    def name(self) -> str:
        return f"{self.drug} and {self.reaction}"

    @property
    def names(self) -> tuple[str, str]:
        return self.drug, self.reaction


class CaseResult(BaseModel):
    case: Case
    verdict: str = ""
    correct: bool = False
    reports_correct: bool = False  # whether the FDA report counts alone would have been right
    points: float = 0
    evidence: str = ""
    explanation: list[str] = []
    error: str = ""


class Score(BaseModel):
    cases: int
    accuracy: float
    sensitivity: float  # share of real links that were found
    specificity: float  # share of false links that were ruled out
    errors: int


def load_cases(path: Path, split: Split | None = None) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    cases = [Case(**json.loads(line)) for line in lines if line.strip()]
    return [case for case in cases if split in (None, case.split)]


async def run_case(
    investigator: CompiledStateGraph, case: Case, playbook: Playbook, hide_label: bool
) -> CaseResult:
    question = f"Can {case.drug} cause {case.reaction}?"
    try:
        state: Any = await investigator.ainvoke(new_investigation(question, playbook, hide_label))
    except Exception as exc:
        return CaseResult(case=case, error=f"{type(exc).__name__}: {exc}"[:300])
    if "assessment" not in state:
        return CaseResult(case=case, verdict="refused", explanation=[state["message"]])
    verdict = state["assessment"]["verdict"]
    if verdict == "not enough data":
        # The data source failed, which says nothing about how good the investigator is.
        return CaseResult(case=case, verdict=verdict, error=state["steps"][-1])
    signal = any(
        e["source"] == "reports" and e["stance"] == "supports" for e in state["evidence"].values()
    )
    return CaseResult(
        case=case,
        verdict=verdict,
        reports_correct=signal == case.linked,
        correct=(verdict in POSITIVE) == case.linked,
        points=state["assessment"]["points"],
        evidence=evidence_graph(state).as_text(),
        explanation=state["assessment"]["explanation"],
    )


async def run_cases(
    investigator: CompiledStateGraph,
    cases: list[Case],
    playbook: Playbook,
    hide_label: bool = True,
    show: bool = True,
) -> list[CaseResult]:
    results = []
    # One at a time, because free model plans allow few requests a minute.
    for number, case in enumerate(cases, 1):
        result = await run_case(investigator, case, playbook, hide_label)
        results.append(result)
        if show:
            mark = "ERROR" if result.error else "right" if result.correct else "WRONG"
            detail = result.error or result.verdict
            print(f"  [{number}/{len(cases)}] {mark}  {case.name}: {detail}")
        if "RateLimitError" in result.error:
            # The daily limit is used up, so every other case would wait a long time and then fail.
            skipped = "not run, because the model provider's limit was reached"
            results += [CaseResult(case=c, error=skipped) for c in cases[number:]]
            break
    return results


def score(results: list[CaseResult]) -> Score:
    def rate(chosen: list[CaseResult]) -> float:
        return round(sum(r.correct for r in chosen) / len(chosen), 3) if chosen else 0.0

    done = [r for r in results if not r.error]
    return Score(
        cases=len(done),
        accuracy=rate(done),
        sensitivity=rate([r for r in done if r.case.linked]),
        specificity=rate([r for r in done if not r.case.linked]),
        errors=len(results) - len(done),
    )


def format_report(results: dict[str, list[CaseResult]], notes: list[str]) -> str:
    lines = ["# Drug safety benchmark", "", *notes, ""]
    lines += [
        "| Cases | Accuracy | Real links found | False links ruled out "
        "| FDA reports alone | Errors |"
    ]
    lines += ["| --- | --- | --- | --- | --- | --- |"]
    for name, group in results.items():
        s = score(group)
        right = sum(r.correct for r in group)
        alone = sum(r.reports_correct for r in group)
        lines.append(
            f"| {name} | {s.accuracy:.0%} ({right} of {s.cases}) | {s.sensitivity:.0%} "
            f"| {s.specificity:.0%} | {alone} of {s.cases} | {s.errors} |"
        )
    lines += ["", "| Pair | Linked? | Verdict | Result |", "| --- | --- | --- | --- |"]
    for result in (r for group in results.values() for r in group):
        outcome = "error" if result.error else "right" if result.correct else "**wrong**"
        linked = "yes" if result.case.linked else "no"
        lines.append(f"| {result.case.name} | {linked} | {result.verdict or '-'} | {outcome} |")
    return "\n".join(lines) + "\n"

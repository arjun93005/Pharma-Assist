"""The evidence graph: what the agents found, how it bears on the question, and what is missing.

Agents do not send each other messages. They add evidence to this graph, and the graph shows what
to do next. Everything in this file is plain code, so the verdict can always be explained.
"""

from typing import Literal

from pydantic import BaseModel, Field

from pharma_assist.investigator.playbook import Playbook

Source = Literal["reports", "label", "literature"]
Stance = Literal["supports", "contradicts", "unclear"]
Verdict = Literal["known risk", "possible signal", "weak evidence", "no signal", "not enough data"]

SOURCES: tuple[Source, ...] = ("reports", "label", "literature")

# A single patient's story is much weaker than a study that compares groups.
DESIGN_STRENGTH = {
    "meta-analysis": 1.0,
    "randomised trial": 1.0,
    "observational study": 0.8,
    "review": 0.3,
    "case report": 0.3,
    "other": 0.2,
}


class Evidence(BaseModel):
    """One finding: a node in the graph, linked to the claim by its stance."""

    id: str
    source: Source
    stance: Stance
    summary: str
    strength: float = Field(ge=0, le=1)
    quote: str = ""  # checked against the source text before it is stored
    url: str = ""
    confirmed: bool = True  # False if the model gave no real quote; such evidence is not used


class Gap(BaseModel):
    kind: Literal["missing", "conflict", "thin"]
    detail: str


class Assessment(BaseModel):
    verdict: Verdict
    points: float
    explanation: list[str]


class EvidenceGraph(BaseModel):
    drug: str
    reaction: str
    evidence: list[Evidence]
    failed_sources: list[Source] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)

    def _from(self, source: Source, *stances: Stance) -> list[Evidence]:
        return [e for e in self.evidence if e.source == source and (e.stance in stances)]

    def gaps(self) -> list[Gap]:
        """Find what is missing or contradictory. This decides whether to look further."""
        gaps = []
        for source in SOURCES:
            if source in self.failed_sources:
                gaps.append(Gap(kind="missing", detail=f"The {source} source could not be read."))
        supporting = {e.source for e in self.evidence if e.stance == "supports"}
        opposing = {e.source for e in self.evidence if e.stance == "contradicts"}
        if supporting and opposing:
            detail = (
                f"{_names(supporting)} support the claim, but {_names(opposing)} contradict it."
            )
            gaps.append(Gap(kind="conflict", detail=detail))
        if not self._from("literature", "supports", "contradicts"):
            gaps.append(Gap(kind="thin", detail="No study clearly supports or contradicts this."))
        elif len(supporting) == 1 and not opposing:
            gaps.append(Gap(kind="thin", detail=f"Only {_names(supporting)} support the claim."))
        return gaps

    def assess(self, playbook: Playbook) -> Assessment:
        """Turn the graph into a verdict with fixed rules, never with a model's opinion."""
        points, explanation = 0.0, []

        def add(value: float, reason: str) -> None:
            nonlocal points
            if value:
                points += value
                explanation.append(f"{value:+.1f}  {reason}")

        if self._from("reports", "supports"):
            add(playbook.reports_weight, "FDA reports mention this pair more often than expected")
        elif self._from("reports", "contradicts"):
            add(-playbook.reports_weight, "FDA reports mention this pair less often than expected")
        for stance, sign in (("supports", 1), ("contradicts", -1)):
            studies = self._from("literature", stance)  # type: ignore[arg-type]
            total = sum(e.strength for e in studies) * playbook.study_weight
            capped = min(total, playbook.max_study_points)
            add(sign * round(capped, 2), f"Published studies that {stance[:-1]} it: {len(studies)}")

        points = round(points, 2)
        if self._from("label", "supports"):
            # A regulator has already judged the evidence, so points are not needed.
            explanation.insert(0, "The official label already warns about it")
            return Assessment(verdict="known risk", points=points, explanation=explanation)
        if not self.evidence or "reports" in self.failed_sources:
            verdict: Verdict = "not enough data"
            explanation.append("FDA report counts are missing, so no conclusion is safe")
        elif points >= playbook.signal_threshold:
            verdict = "possible signal"
        else:
            verdict = "weak evidence" if points > 0 else "no signal"
        return Assessment(verdict=verdict, points=points, explanation=explanation)

    def to_network(self) -> dict[str, list[dict[str, str]]]:
        """Nodes and edges, ready to draw."""
        nodes = [
            {"id": "drug", "kind": "drug", "label": self.drug},
            {"id": "reaction", "kind": "reaction", "label": self.reaction},
        ]
        edges = []
        for item in self.evidence:
            nodes.append({"id": item.id, "kind": item.source, "label": item.summary})
            edges.append({"from": "drug", "to": item.id, "label": "studied in"})
            edges.append({"from": item.id, "to": "reaction", "label": item.stance})
        for number, text in enumerate(self.alternatives, 1):
            nodes.append({"id": f"ALT-{number}", "kind": "alternative", "label": text})
            edges.append({"from": f"ALT-{number}", "to": "reaction", "label": "could explain"})
        return {"nodes": nodes, "edges": edges}

    def as_text(self) -> str:
        """The graph as the agents read it."""
        lines = [f"Claim: {self.drug} may cause {self.reaction}."]
        for e in self.evidence:
            if not e.confirmed:
                continue
            quote = f' Quote: "{e.quote}"' if e.quote else ""
            lines.append(f"[{e.id}] {e.source}, {e.stance}: {e.summary}{quote}")
        lines += [f"Other explanation: {text}" for text in self.alternatives]
        lines += [f"Gap: {gap.detail}" for gap in self.gaps()]
        return "\n".join(lines)


def _names(sources: set[Source]) -> str:
    words = {"reports": "FDA reports", "label": "the label", "literature": "published studies"}
    return " and ".join(words[s] for s in SOURCES if s in sources)

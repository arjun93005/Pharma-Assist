"""The investigation as a LangGraph workflow.

    plan ─► reports ┐
        ├─► label    ├─► critique ─┬─► conclude ─► write ─► review (waits for a person) ─► end
        └─► literature ┘     ▲     │                            │
                             └─────┴── more searches ◄──────────┘ "look further"

The specialists run at the same time and write to one evidence graph. Gaps in that graph, not a
manager agent, decide whether another round is needed.
"""

import json
import re
from collections.abc import Sequence
from typing import Annotated, Any, Literal

from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from pharma_assist.investigator import prompts
from pharma_assist.investigator.evidence import (
    DESIGN_STRENGTH,
    Evidence,
    EvidenceGraph,
    Source,
    Stance,
)
from pharma_assist.investigator.playbook import Playbook
from pharma_assist.investigator.prompts import with_guidance
from pharma_assist.llm import Analyst, BadReplyError

REQUIRED_TOOLS = ("confirm_drug", "report_statistics", "search_label_safety", "search_pubmed")

NOT_A_SAFETY_QUESTION = (
    "I can only investigate whether a medicine may cause a side effect. "
    'Try something like "Can metformin cause lactic acidosis?"'
)

UNKNOWN_DRUG = (
    "I could not confirm which medicine you mean. My best guess was {drug}, which may be wrong, so "
    "I did not investigate it. Please ask again with the active ingredient, which is on the pack."
)
# Parts of drug names that do not tell one medicine from another.
SALTS = {"hydrochloride", "sodium", "calcium", "potassium", "magnesium", "acid", "acetate"}
COMMON_WORDS = {
    *("can", "does", "could", "may", "might", "will", "the", "and", "for", "from", "with", "have"),
    *("cause", "causes", "causing", "lead", "give", "taking", "take", "used", "use", "using"),
    *("medicine", "drug", "tablet", "tablets", "syrup", "risk", "side", "effect", "patients"),
}


def words_of(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:-[^\W_]+)*", text.lower())


def names_drug(question: str, drug: str) -> bool:
    """Whether the question itself names this drug, so that nothing was guessed."""
    words = set(words_of(drug))
    return (words - SALTS or words) <= set(words_of(question))


def possible_names(question: str, reaction: str) -> list[str]:
    """Words of the question that could be a medicine's name."""
    skip = COMMON_WORDS | set(words_of(reaction))
    return [w for w in dict.fromkeys(words_of(question)) if len(w) > 2 and w not in skip]


# --- What the model must return ---------------------------------------------------------------


class Plan(BaseModel):
    is_safety_question: bool
    drug: str
    reaction: str
    meddra_terms: list[str]
    label_terms: list[str]
    literature_query: str


class LabelReading(BaseModel):
    warns: bool
    quote: str


class StudyReading(BaseModel):
    pmid: str
    stance: Literal["supports", "contradicts", "unclear"]
    subject: Literal["this drug", "its drug class", "other"]
    same_reaction: bool
    ratio_low: float | None  # 95% confidence interval of the relative risk
    ratio_high: float | None
    design: Literal[
        "meta-analysis", "randomised trial", "observational study", "review", "case report", "other"
    ]
    quote: str
    finding: str


class StudyReadings(BaseModel):
    studies: list[StudyReading]


class FollowUp(BaseModel):
    agent: Literal["literature", "reports"]
    query: str
    reason: str


class Critique(BaseModel):
    alternative_explanations: list[str]
    follow_ups: list[FollowUp]


class Finding(BaseModel):
    statement: str
    evidence_ids: list[str]


class Report(BaseModel):
    summary: str
    findings: list[Finding]
    limitations: list[str]
    next_step: str


def plain_report(verdict: str, explanation: list[str], evidence: list[Evidence]) -> Report:
    """A report made by code from the evidence, for when the model cannot write one."""
    confirmed = [item for item in evidence if item.confirmed]
    # Unclear evidence is listed only when there is nothing better, as with most "no signal" cases.
    used = [item for item in confirmed if item.stance != "unclear"] or confirmed
    return Report(
        summary=f"Verdict: {verdict}. The model could not write this report, so it lists the "
        "evidence as it was collected.",
        findings=[
            Finding(
                statement=f"{item.stance.capitalize()}: {item.summary}",
                evidence_ids=[item.id],
            )
            for item in used
        ],
        limitations=[
            "FDA reports are voluntary and do not prove that a medicine caused a reaction.",
            "Studies were read from their abstracts only.",
        ],
        next_step="Read the evidence below before deciding"
        + (f". The verdict rests on: {'; '.join(explanation)}." if explanation else "."),
    )


class Review(BaseModel):
    """A person's decision."""

    decision: Literal["approve", "reject", "look further"]
    reviewer: str = Field(min_length=2, max_length=80)
    comment: str = Field(default="", max_length=1000)


# --- State ------------------------------------------------------------------------------------


def _merge(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    return {**old, **new}


def _append(old: list[Any], new: list[Any]) -> list[Any]:
    return [*old, *new]


class State(TypedDict, total=False):
    question: str
    playbook: dict[str, Any]
    hide_label: bool  # benchmarks can hide the label, which would give the answer away
    plan: dict[str, Any]
    round: int
    extra_rounds: int
    # Specialists run in parallel, so these fields say how to combine their updates.
    evidence: Annotated[dict[str, dict[str, Any]], _merge]
    source_status: Annotated[dict[str, bool], _merge]
    steps: Annotated[list[str], _append]
    searches: Annotated[list[str], _append]
    alternatives: list[str]
    follow_ups: list[dict[str, str]]
    assessment: dict[str, Any]
    report: dict[str, Any]
    reviews: Annotated[list[dict[str, Any]], _append]
    status: Literal["running", "approved", "rejected", "not_applicable", "concluded"]
    message: str


class Task(TypedDict):
    """One job for one specialist."""

    query: str
    round: int
    drug: str
    reaction: str
    playbook: dict[str, Any]


def new_investigation(question: str, playbook: Playbook, hide_label: bool = False) -> State:
    return State(
        question=question,
        playbook=playbook.model_dump(),
        hide_label=hide_label,
        round=1,
        extra_rounds=0,
        evidence={},
        source_status={},
        steps=[],
        searches=[],
        alternatives=[],
        follow_ups=[],
        reviews=[],
        status="running",
        message="",
    )


def evidence_graph(state: State) -> EvidenceGraph:
    plan, status = state["plan"], state["source_status"]
    failed: list[Source] = [s for s in ("reports", "label", "literature") if status.get(s) is False]  # type: ignore[misc]
    return EvidenceGraph(
        drug=plan["drug"],
        reaction=plan["reaction"],
        evidence=[Evidence(**item) for item in state["evidence"].values()],
        failed_sources=failed,
        alternatives=state["alternatives"],
    )


# --- Helpers ----------------------------------------------------------------------------------

# A study speaks against a risk only if its whole confidence interval lies below this ratio.
# 1.3 is the limit the FDA has used to rule out heart risks of diabetes medicines.
RULES_OUT_RISK = 1.3


def judge_study(study: StudyReading, source: str) -> tuple[Stance, float, str]:
    """Decide what a study counts for: its stance, its strength, and why it was marked down.

    The model reads the study, but "no difference was found" is easily mistaken for "it is safe".
    So the numbers decide where there are any, and safety must be shown rather than assumed.
    """
    strength = DESIGN_STRENGTH[study.design]
    if study.stance == "unclear":
        return "unclear", strength, ""
    if study.subject == "other" or not study.same_reaction:
        return "unclear", strength, "It is not about this drug and this reaction."

    low, high = study.ratio_low, study.ratio_high
    numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", source.replace("\u00b7", "."))}
    if low is None or high is None or not low < high or not {low, high} <= numbers:
        low = high = None  # no interval, or one that is not in the study

    if study.stance == "supports":
        if low is not None and low <= 1:
            return "unclear", strength, "Inconclusive: the result could be chance."
        if study.subject == "its drug class":
            return "supports", strength / 2, "This is about the drug class."
        return "supports", strength, ""
    if study.subject == "its drug class":
        return "unclear", strength, "It does not test this drug on its own."
    if high is None or high >= RULES_OUT_RISK:
        return "unclear", strength, "Inconclusive: it does not rule out a higher risk."
    return "contradicts", strength, ""


def simple_words(text: str) -> str:
    """Only words and numbers, so that case, spacing, dashes and quote marks do not matter."""
    return " ".join(re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", text.lower()))


def contains_quote(source: str, quote: str) -> bool:
    """Whether every word of the quote is really in the source, in the same order."""
    simple = simple_words(quote)
    return len(simple) >= 15 and f" {simple} " in f" {simple_words(source)} "


def contains_label_quote(source: str, quote: str, terms: Sequence[str]) -> bool:
    """Like contains_quote, but a label may be quoted by naming just the reaction.

    Labels list reactions by name, such as "TENDON RUPTURE" or "Angioedema". A short quote counts
    only if it is one of the terms searched for and stands in the label as whole words.
    """
    if contains_quote(source, quote):
        return True
    short = simple_words(quote)
    return bool(short) and (
        short in {simple_words(term) for term in terms}
        and f" {short} " in f" {simple_words(source)} "
    )


def split_terms(query: str) -> list[str]:
    """Split on semicolons. Medical terms can contain commas, such as "Rash, maculo-papular"."""
    terms = {term.strip().lower(): term.strip() for term in query.split(";") if term.strip()}
    return list(terms.values())


class ToolFailedError(Exception):
    pass


def build_investigator(
    analyst: Analyst,
    tools: Sequence[BaseTool],
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    with_report: bool = True,
) -> CompiledStateGraph:
    """Build the workflow. Benchmarks set with_report to False to stop at the verdict."""
    toolbox = {tool.name: tool for tool in tools}
    if missing := [name for name in REQUIRED_TOOLS if name not in toolbox]:
        raise ValueError(f"The investigator needs these tools: {', '.join(missing)}")

    async def use_tool(name: str, **args: Any) -> dict[str, Any]:
        call = {"name": name, "args": args, "id": name, "type": "tool_call"}
        try:
            result = await toolbox[name].ainvoke(call)
        except Exception as exc:
            raise ToolFailedError(str(exc)) from exc
        if result.status == "error":
            raise ToolFailedError(str(result.text))
        return json.loads(str(result.text))

    async def plan(state: State) -> State:
        guidance = state["playbook"]["planner_guidance"]
        result = await analyst.ask(
            Plan, with_guidance(prompts.PLANNER, guidance), state["question"]
        )
        if not (result.is_safety_question and result.drug and result.reaction):
            return State(status="not_applicable", message=NOT_A_SAFETY_QUESTION)
        step = f"Planned the investigation: {result.drug} and {result.reaction}"
        if not names_drug(state["question"], result.drug):
            # The model translated a name, such as a brand. A wrong guess would give a confident
            # report about another medicine.
            asked = possible_names(state["question"], result.reaction)
            try:
                found = await use_tool("confirm_drug", drug=result.drug, asked_words=asked)
            except ToolFailedError:
                found = {"confirmed": False}
            if not found["confirmed"]:
                return State(status="not_applicable", message=UNKNOWN_DRUG.format(drug=result.drug))
            step += f'. You wrote "{found["asked_as"]}", which is {result.drug}'
        # Searching for the plain name too makes an empty or odd term list harmless.
        result.meddra_terms = result.meddra_terms[:6] or [result.reaction]
        result.label_terms = [*result.label_terms[:8], result.reaction]
        result.literature_query = result.literature_query or f"{result.drug} AND {result.reaction}"
        return State(
            plan=result.model_dump(),
            steps=[step],
        )

    def start_specialists(state: State) -> list[Send] | str:
        if state["status"] == "not_applicable":
            return END
        plan = state["plan"]
        first = [
            ("reports", "; ".join(plan["meddra_terms"])),
            ("literature", plan["literature_query"]),
        ]
        if not state["hide_label"]:
            first.append(("label", "; ".join(plan["label_terms"])))
        return [Send(agent, _task(state, query)) for agent, query in first]

    def _task(state: State, query: str) -> Task:
        plan = state["plan"]
        return Task(
            query=query,
            round=state["round"],
            drug=plan["drug"],
            reaction=plan["reaction"],
            playbook=state["playbook"],
        )

    async def reports(task: Task) -> State:
        """Compare FDA report counts. This is arithmetic, so no model is involved."""
        playbook = Playbook(**task["playbook"])
        terms = split_terms(task["query"])
        searched = [f"reports: {task['query']}"]
        try:
            stats = await use_tool("report_statistics", drug=task["drug"], reaction_terms=terms)
        except ToolFailedError as exc:
            # A failed extra search must not undo a first search that worked.
            status = {"reports": False} if task["round"] == 1 else {}
            return State(
                source_status=status, searches=searched, steps=[f"FDA reports failed: {exc}"]
            )
        prr, low, high = stats["prr"], stats["ror_low"], stats["ror_high"]
        stance: Literal["supports", "contradicts", "unclear"] = "unclear"
        if (
            stats["reports"] >= playbook.min_reports
            and prr is not None
            and prr >= playbook.min_prr
            and stats["chi_squared"] >= playbook.min_chi_squared
        ):
            stance = "supports"
        elif high is not None and high < 1:
            stance = "contradicts"
        ratio = f"PRR {prr}, ROR {stats['ror']} (95% CI {low} to {high})" if low else "no ratio"
        summary = (
            f"{stats['reports']:,} FDA reports name both, "
            f"against {stats['expected']:,} expected if they were unrelated. "
            f"{ratio}, chi-squared {stats['chi_squared']:,}. Terms: {'; '.join(stats['terms'])}."
        )
        item = Evidence(
            id=f"FAERS-{task['round']}",
            source="reports",
            stance=stance,
            summary=summary,
            strength=1.0,
            url="https://open.fda.gov/apis/drug/event/",
        )
        return State(
            evidence={item.id: item.model_dump()},
            source_status={"reports": True},
            searches=searched,
            steps=[f"Compared FDA reports: {stance}"],
        )

    async def label(task: Task) -> State:
        """Check whether the official label already warns about the reaction."""
        searched = [f"label: {task['query']}"]
        terms = split_terms(task["query"])
        try:
            found = await use_tool("search_label_safety", drug=task["drug"], terms=terms)
        except ToolFailedError as exc:
            return State(
                source_status={"label": False}, searches=searched, steps=[f"Label failed: {exc}"]
            )
        warns, quote = False, ""
        labels = f"{found['labels']} {task['drug']} labels"
        summary = f"None of the {labels} mention it in a safety section."
        if found["excerpts"]:
            text = "\n\n".join(f"({e['section']}) {e['text']}" for e in found["excerpts"])
            reading = await analyst.ask(
                LabelReading,
                prompts.LABEL_READER,
                f"Drug: {task['drug']}\nReaction: {task['reaction']}\n\nPassages:\n{text}",
            )
            scope = (
                f"{found['labels_mentioning']} of {labels} mention it; read: {found['label_read']}"
            )
            summary = f"Related words appear, but the label does not warn about it ({scope})."
            if reading.warns and contains_label_quote(text, reading.quote, terms):
                quote = reading.quote
                # A label for several medicines does not say which of them causes the reaction.
                warns = not found.get("mixture", False)
                summary = f"Only labels of mixtures with other medicines warn about it ({scope})."
            if warns:
                summary = f"The official label warns about it ({scope})."
            elif reading.warns and not quote:
                summary = (
                    "A warning was claimed, but its quote is not in the label, so it is unused."
                )
        url = "https://dailymed.nlm.nih.gov/dailymed/"
        if found.get("label_id"):
            url += f"drugInfo.cfm?setid={found['label_id']}"
        item = Evidence(
            id="LABEL",
            source="label",
            stance="supports" if warns else "unclear",
            summary=summary,
            strength=1.0,
            quote=quote,
            url=url,
        )
        return State(
            evidence={item.id: item.model_dump()},
            source_status={"label": True},
            searches=searched,
            steps=["Read the label: " + ("it warns" if warns else "no warning found")],
        )

    async def literature(task: Task) -> State:
        """Find studies and judge what each one shows."""
        playbook = Playbook(**task["playbook"])
        searched = [f"literature: {task['query']}"]
        try:
            found = await use_tool("search_pubmed", query=task["query"], limit=playbook.max_studies)
        except ToolFailedError as exc:
            status = {"literature": False} if task["round"] == 1 else {}
            return State(source_status=status, searches=searched, steps=[f"PubMed failed: {exc}"])
        articles = {a["pmid"]: a for a in found["articles"]}
        items: dict[str, dict[str, Any]] = {}
        if articles:
            text = "\n\n".join(
                f"PMID {a['pmid']} ({', '.join(a['types'])})\n{a['title']}\n{a['abstract']}"
                for a in articles.values()
            )
            try:
                readings = await analyst.ask(
                    StudyReadings,
                    with_guidance(prompts.STUDY_READER, playbook.study_guidance),
                    f"Claim: {task['drug']} may cause {task['reaction']}.\n\n{text}",
                )
            except BadReplyError:
                if task["round"] == 1:
                    raise
                # An extra search is optional, so it must not undo the evidence already found.
                step = f"Skipped {len(articles)} extra studies: the model gave no valid reply"
                return State(searches=searched, steps=[step])
            for study in readings.studies:
                article = articles.get(study.pmid)
                if article is None:
                    continue  # the model named a study that was not in the search results
                source = f"{article['title']} {article['abstract']}"
                checked = contains_quote(source, study.quote)
                stance, strength, note = judge_study(study, source)
                summary = f"{study.finding} ({study.design}, {article['year'] or 'no year'})"
                item = Evidence(
                    id=f"PMID-{study.pmid}",
                    source="literature",
                    stance=stance if checked else "unclear",
                    summary=f"{summary} {note}".strip()
                    if checked
                    else "Not used: the result could not be confirmed with a quote.",
                    strength=strength if checked else 0,
                    confirmed=checked,
                    quote=study.quote if checked else "",
                    url=article["url"],
                )
                items[item.id] = item.model_dump()
        useful = sum(1 for i in items.values() if i["stance"] != "unclear")
        return State(
            evidence=items,
            source_status={"literature": True},
            searches=searched,
            steps=[f"Read {len(articles)} studies: {useful} bear on the claim"],
        )

    async def critique(state: State) -> State:
        """Challenge the evidence and ask for more where the graph has gaps."""
        graph = evidence_graph(state)
        gaps = graph.gaps()
        allowed = state["playbook"]["max_rounds"] + state["extra_rounds"]
        reviewer = state["reviews"][-1]["comment"] if state["reviews"] else ""
        request = f"{graph.as_text()}\n\nSearches already run:\n" + "\n".join(state["searches"])
        if reviewer:
            request += f"\n\nThe human reviewer asked: {reviewer}"
        guidance = state["playbook"]["critic_guidance"]
        try:
            result = await analyst.ask(Critique, with_guidance(prompts.CRITIC, guidance), request)
        except BadReplyError:
            # The critic only suggests more searches, so the evidence found so far still stands.
            step = "Skipped the critic, because the model gave no usable reply"
            if reviewer:
                step += ". The reviewer's request was not followed"
            return State(alternatives=[], follow_ups=[], steps=[step])
        follow_ups = []
        if state["round"] < allowed and (gaps or reviewer):
            done = {search.lower() for search in state["searches"]}
            follow_ups = [
                f.model_dump()
                for f in result.follow_ups[:2]
                if f.query.strip() and f"{f.agent}: {f.query}".lower() not in done
            ]
        steps = [f"Critic found {len(gaps)} gaps in the evidence"]
        steps += [f"Looking further in {f['agent']}: {f['reason']}" for f in follow_ups]
        return State(
            alternatives=result.alternative_explanations[:3],
            follow_ups=follow_ups,
            round=state["round"] + bool(follow_ups),
            steps=steps,
        )

    def after_critique(state: State) -> list[Send] | str:
        if not state["follow_ups"]:
            return "conclude"
        # Two follow-ups for one agent become one task each, except reports, which share an id.
        tasks = {(f["agent"], f["query"]): f for f in state["follow_ups"]}
        sends, seen_reports = [], False
        for agent, query in tasks:
            if agent == "reports" and seen_reports:
                continue
            seen_reports = seen_reports or agent == "reports"
            sends.append(Send(agent, _task(state, query)))
        return sends

    async def conclude(state: State) -> State:
        assessment = evidence_graph(state).assess(Playbook(**state["playbook"]))
        update = State(assessment=assessment.model_dump(), steps=[f"Verdict: {assessment.verdict}"])
        if not with_report:
            update["status"] = "concluded"
        return update

    async def write(state: State) -> State:
        graph = evidence_graph(state)
        assessment = state["assessment"]
        verdict, explanation = assessment["verdict"], assessment["explanation"]
        try:
            report = await analyst.ask(
                Report,
                prompts.WRITER,
                f"Verdict: {verdict}\nWhy: {'; '.join(explanation)}\n\n{graph.as_text()}",
            )
        except BadReplyError:
            # The verdict is already decided, so a badly written report must not lose the work.
            report = plain_report(verdict, explanation, graph.evidence)
            step = "Listed the evidence instead of a written report: the model gave no usable one"
            return State(report=report.model_dump(), steps=[step])
        # A statement that rests on no real evidence is removed, whatever the model says.
        known = {item.id for item in graph.evidence if item.confirmed}
        kept = []
        for finding in report.findings:
            ids = [i.strip("[] ") for i in finding.evidence_ids]
            if ids and set(ids) <= known:
                kept.append(Finding(statement=finding.statement, evidence_ids=ids))
        dropped = len(report.findings) - len(kept)
        report.findings = kept
        note = f", removed {dropped} without evidence" if dropped else ""
        return State(report=report.model_dump(), steps=[f"Wrote the report{note}"])

    async def review(state: State) -> State:
        """Stop until a person decides. The state is saved, so this can take days."""
        answer = Review(**interrupt({"verdict": state["assessment"]["verdict"]}))
        step = f"{answer.reviewer} chose: {answer.decision}"
        update = State(reviews=[answer.model_dump()], steps=[step])
        if answer.decision == "look further":
            update["extra_rounds"] = state["round"] + 1 - state["playbook"]["max_rounds"]
        else:
            update["status"] = "approved" if answer.decision == "approve" else "rejected"
        return update

    def after_review(state: State) -> str:
        return "critique" if state["reviews"][-1]["decision"] == "look further" else END

    graph = StateGraph(State)
    for node in (plan, reports, label, literature, critique, conclude):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", start_specialists, ["reports", "label", "literature", END])
    for specialist in ("reports", "label", "literature"):
        graph.add_edge(specialist, "critique")
    graph.add_conditional_edges("critique", after_critique, ["reports", "literature", "conclude"])
    if with_report:
        graph.add_node("write", write)
        graph.add_node("review", review)
        graph.add_edge("conclude", "write")
        graph.add_edge("write", "review")
        graph.add_conditional_edges("review", after_review, ["critique", END])
    else:
        graph.add_edge("conclude", END)
    return graph.compile(checkpointer=checkpointer)

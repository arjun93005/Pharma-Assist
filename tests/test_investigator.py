import asyncio

import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from investigator_fakes import LABEL, PLAN, STUDY, FakeAnalyst, make_tools, statistics
from pharma_assist.investigator.evidence import Evidence, EvidenceGraph
from pharma_assist.investigator.playbook import Playbook, PlaybookStore
from pharma_assist.investigator.service import ReviewError, open_investigations
from pharma_assist.investigator.statistics import disproportionality
from pharma_assist.investigator.workflow import (
    Critique,
    Finding,
    FollowUp,
    LabelReading,
    Report,
    Review,
    StudyReadings,
    build_investigator,
    contains_label_quote,
    contains_quote,
    judge_study,
    names_drug,
    new_investigation,
    split_terms,
)
from pharma_assist.llm import (
    GROQ_LONG_REPLY,
    Analyst,
    BadReplyError,
    create_chat_model,
    create_investigator_model,
)

QUESTION = "Can metformin cause lactic acidosis?"
WARNING = "Postmarketing cases of metformin-associated lactic acidosis"


async def run(analyst=None, tools=None, playbook=None, **options):
    graph = build_investigator(analyst or FakeAnalyst(), tools or make_tools(), with_report=False)
    return await graph.ainvoke(new_investigation(QUESTION, playbook or Playbook(), **options))


# --- Statistics -------------------------------------------------------------------------------


def test_disproportionality_by_hand():
    # a=20, b=980, c=480, d=98520
    result = disproportionality(both=20, drug=1000, reaction=500, total=100_000)
    assert result.expected == 5
    assert result.prr == pytest.approx((20 / 1000) / (480 / 99_000), abs=0.01)
    assert result.ror == pytest.approx((20 * 98_520) / (980 * 480), abs=0.01)
    assert result.ror_low < result.ror < result.ror_high
    assert result.chi_squared == pytest.approx(42.7, abs=0.1)


def test_unrelated_pair_has_a_ratio_of_one():
    result = disproportionality(both=100, drug=1000, reaction=10_000, total=100_000)
    assert result.prr == 1
    assert result.chi_squared == 0


def test_zero_reports_and_impossible_counts():
    assert disproportionality(0, 100, 50, 1000).prr is None
    with pytest.raises(ValueError):
        disproportionality(10, 5, 50, 1000)


# --- The evidence graph -----------------------------------------------------------------------


def item(source, stance, number=1, strength=1.0):
    return Evidence(
        id=f"{source}-{number}", source=source, stance=stance, summary="s", strength=strength
    )


def graph(*evidence, **options):
    return EvidenceGraph(drug="d", reaction="r", evidence=list(evidence), **options)


@pytest.mark.parametrize(
    ("evidence", "verdict"),
    [
        ([item("reports", "supports"), item("literature", "supports")], "possible signal"),
        ([item("reports", "supports")], "weak evidence"),
        ([item("reports", "unclear")], "no signal"),
        ([item("reports", "supports"), item("literature", "contradicts")], "weak evidence"),
        ([item("reports", "contradicts"), item("label", "supports")], "known risk"),
        ([], "not enough data"),
    ],
)
def test_verdicts(evidence, verdict):
    assert graph(*evidence).assess(Playbook()).verdict == verdict


def test_missing_report_counts_never_mean_safe():
    result = graph(item("literature", "contradicts"), failed_sources=["reports"])
    assert result.assess(Playbook()).verdict == "not enough data"


def test_many_weak_studies_cannot_outweigh_everything():
    cases = [item("literature", "supports", n, strength=0.3) for n in range(20)]
    assert graph(*cases).assess(Playbook()).points == Playbook().max_study_points


def test_gaps():
    conflict = graph(item("reports", "supports"), item("literature", "contradicts")).gaps()
    assert [g.kind for g in conflict] == ["conflict"]
    assert [g.kind for g in graph(item("reports", "supports")).gaps()] == ["thin"]
    assert graph(item("reports", "supports"), item("literature", "supports")).gaps() == []


def test_every_edge_joins_real_nodes():
    network = graph(item("reports", "supports"), alternatives=["Age"]).to_network()
    ids = {node["id"] for node in network["nodes"]}
    assert all({edge["from"], edge["to"]} <= ids for edge in network["edges"])


# --- The workflow -----------------------------------------------------------------------------


async def test_specialists_fill_the_graph():
    state = await run()
    assert set(state["evidence"]) == {"FAERS-1", "LABEL", "PMID-1"}
    assert state["assessment"]["verdict"] == "possible signal"
    assert state["alternatives"] == ["Kidney disease"]


async def test_specialists_run_at_the_same_time():
    together, running = 0, 0

    class SlowAnalyst(FakeAnalyst):
        async def ask(self, schema, instructions, content):
            nonlocal together, running
            running += 1
            together = max(together, running)
            await asyncio.sleep(0.05)
            running -= 1
            return await super().ask(schema, instructions, content)

    await run(SlowAnalyst(), make_tools(excerpts=[{"section": "warnings", "text": WARNING}]))
    assert together == 2  # the label and the study reader; the report counts need no model


@pytest.mark.parametrize(
    ("quote", "verdict"), [(WARNING, "known risk"), ("An invented warning text", "possible signal")]
)
async def test_label_warning_needs_a_real_quote(quote, verdict):
    analyst = FakeAnalyst(LabelReading=LabelReading(warns=True, quote=quote))
    excerpts = [{"section": "boxed_warning", "text": f"{WARNING} have been reported."}]
    state = await run(analyst, make_tools(excerpts=excerpts))
    assert state["assessment"]["verdict"] == verdict


async def test_label_warning_can_be_quoted_by_the_reaction_name():
    # The real ciprofloxacin label was ignored because "TENDON RUPTURE" is a short quote.
    plan = {"drug": "ciprofloxacin", "reaction": "tendon rupture", "label_terms": ["tendinitis"]}
    analyst = FakeAnalyst(
        Plan=PLAN.model_copy(update=plan),
        LabelReading=LabelReading(warns=True, quote="TENDON RUPTURE"),
    )
    text = "WARNING: SERIOUS ADVERSE REACTIONS INCLUDING TENDINITIS, TENDON RUPTURE, PERIPHERAL"
    tools = make_tools(excerpts=[{"section": "boxed_warning", "text": text}])
    graph = build_investigator(analyst, tools, with_report=False)
    question = "Can ciprofloxacin cause tendon rupture?"
    state = await graph.ainvoke(new_investigation(question, Playbook()))
    assert state["evidence"]["LABEL"]["quote"] == "TENDON RUPTURE"
    assert state["assessment"]["verdict"] == "known risk"


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("Tendon-rupture.", True),
        ("reactions including tendinitis", True),  # long quotes work as before
        ("tendinitis", False),  # in the label, but not a term that was searched for
        ("rash", False),  # searched for, but not in the label
        ("pain", False),  # only part of a longer word in the label
        ("", False),
    ],
)
def test_short_label_quotes(quote, found):
    label = "Serious reactions including TENDINITIS, TENDON RUPTURE and painful joints."
    assert contains_label_quote(label, quote, ["tendon rupture", "rash", "pain", "-"]) is found


async def test_invented_study_results_do_not_count():
    fake_quote = STUDY.model_copy(update={"quote": "Risk was ten times higher in this trial"})
    fake_study = STUDY.model_copy(update={"pmid": "999"})
    analyst = FakeAnalyst(StudyReadings=StudyReadings(studies=[fake_quote, fake_study]))
    state = await run(analyst)
    assert "PMID-999" not in state["evidence"]
    assert state["evidence"]["PMID-1"]["stance"] == "unclear"
    assert not state["evidence"]["PMID-1"]["confirmed"]
    assert state["assessment"]["verdict"] == "weak evidence"


async def test_terms_with_commas_stay_whole():
    calls = []
    terms = ["Rash, maculo-papular", "Rash", "rash"]
    analyst = FakeAnalyst(Plan=PLAN.model_copy(update={"meddra_terms": terms}))
    await run(analyst, make_tools(calls=calls))
    assert analyst.count("Plan") == 1
    assert split_terms("; ".join(terms)) == ["Rash, maculo-papular", "rash"]


async def test_hidden_label_is_never_read():
    calls = []
    state = await run(tools=make_tools(calls=calls), hide_label=True)
    assert "LABEL" not in state["evidence"]
    assert "search_label_safety" not in [name for name, _ in calls]


def looking_further(*queries):
    follow_ups = [FollowUp(agent="literature", query=q, reason="gap") for q in queries]
    return Critique(alternative_explanations=[], follow_ups=follow_ups)


async def test_gaps_lead_to_another_search_with_a_limit():
    unclear = STUDY.model_copy(update={"stance": "unclear"})
    numbers = iter(range(100))
    analyst = FakeAnalyst(
        StudyReadings=StudyReadings(studies=[unclear]),
        Critique=lambda *_: looking_further(f"new query {next(numbers)}"),
    )
    state = await run(analyst, playbook=Playbook(max_rounds=3))
    assert analyst.count("StudyReadings") == 3
    assert state["round"] == 3


async def test_no_extra_search_without_a_gap_or_a_new_query():
    analyst = FakeAnalyst(Critique=looking_further("something new"))
    await run(analyst)
    assert analyst.count("StudyReadings") == 1

    unclear = STUDY.model_copy(update={"stance": "unclear"})
    repeated = FakeAnalyst(
        StudyReadings=StudyReadings(studies=[unclear]),
        Critique=looking_further(PLAN.literature_query.upper()),
    )
    await run(repeated)
    assert repeated.count("StudyReadings") == 1


async def test_a_failed_source_is_reported():
    state = await run(tools=make_tools(fail=["report_statistics"]))
    assert state["assessment"]["verdict"] == "not enough data"
    assert any("FDA reports failed" in step for step in state["steps"])

    state = await run(tools=make_tools(fail=["search_pubmed"]))
    assert state["assessment"]["verdict"] == "weak evidence"


def failing_reader(error, first_works=True):
    """Finds nothing clear in the first search, which leads to a second one that fails."""
    unclear = StudyReadings(studies=[STUDY.model_copy(update={"stance": "unclear"})])
    readings = iter([unclear] if first_works else [])

    def read(*_):
        if (reading := next(readings, None)) is None:
            raise error
        return reading

    return FakeAnalyst(
        StudyReadings=read,
        Critique=looking_further("something new"),
        LabelReading=LabelReading(warns=True, quote=WARNING),
    )


async def test_a_bad_reply_in_an_extra_search_keeps_the_evidence():
    tools = make_tools(excerpts=[{"section": "boxed_warning", "text": WARNING}])
    analyst = failing_reader(BadReplyError("bad"))
    state = await run(analyst, tools)
    assert analyst.count("StudyReadings") == 2
    assert set(state["evidence"]) == {"FAERS-1", "LABEL", "PMID-1"}
    assert state["assessment"]["verdict"] == "known risk"
    assert any("Skipped 1 extra studies" in step for step in state["steps"])


def failing_critic(error):
    def fail(*_):
        raise error

    return FakeAnalyst(Critique=fail)


async def test_a_bad_reply_from_the_critic_keeps_the_evidence():
    state = await run(failing_critic(BadReplyError("bad")))
    usual = await run()
    assert state["evidence"] == usual["evidence"]
    assert state["assessment"] == usual["assessment"]
    assert any("Skipped the critic" in step for step in state["steps"])
    with pytest.raises(TimeoutError):  # not a bad reply, so it must not be hidden
        await run(failing_critic(TimeoutError()))


async def test_other_failures_still_stop_the_investigation():
    with pytest.raises(BadReplyError):  # the first search is not optional
        await run(failing_reader(BadReplyError("bad"), first_works=False))
    with pytest.raises(TimeoutError):  # not a bad reply, so it must not be hidden
        await run(failing_reader(TimeoutError()))


class ProviderError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.body = {"error": {"code": code}}


@pytest.mark.parametrize(
    ("code", "expected"),
    [("json_validate_failed", BadReplyError), ("rate_limit_exceeded", ProviderError)],
)
async def test_only_bad_replies_are_renamed(code, expected):
    class Model:
        def with_structured_output(self, *_, **__):
            def fail(_):
                raise ProviderError(code)

            return RunnableLambda(fail)

    with pytest.raises(expected):
        await Analyst(Model()).ask(LabelReading, "instructions", "content")


async def test_fewer_reports_than_expected_contradict_the_claim():
    state = await run(tools=make_tools(stats=statistics(prr=0.4, high=0.7)))
    assert state["evidence"]["FAERS-1"]["stance"] == "contradicts"


async def test_playbook_settings_and_guidance_are_used():
    analyst = FakeAnalyst()
    playbook = Playbook(min_prr=9, study_guidance="Prefer large studies.")
    state = await run(analyst, playbook=playbook)
    assert state["evidence"]["FAERS-1"]["stance"] == "unclear"
    prompts = [prompt for name, prompt, _ in analyst.asked if name == "StudyReadings"]
    assert "Prefer large studies." in prompts[0]


async def test_other_questions_are_turned_away():
    refusal = PLAN.model_copy(update={"is_safety_question": False})
    analyst = FakeAnalyst(Plan=refusal)
    state = await run(analyst)
    assert state["status"] == "not_applicable"
    assert len(analyst.asked) == 1


async def ask(question, calls):
    graph = build_investigator(FakeAnalyst(), make_tools(calls=calls), with_report=False)
    return await graph.ainvoke(new_investigation(question, Playbook()))


async def test_a_guessed_medicine_is_not_investigated():
    """Seen in a real run: Ascoril, a cough syrup, was investigated as acetylcysteine."""
    calls = []
    state = await ask("Can ascoril be used to cause lactic acidosis?", calls)
    assert state["status"] == "not_applicable"
    assert "metformin, which may be wrong" in state["message"]
    assert calls == [("confirm_drug", ["ascoril"])]


async def test_a_medicine_that_cannot_be_checked_is_not_investigated():
    graph = build_investigator(FakeAnalyst(), make_tools(fail=["confirm_drug"]), with_report=False)
    question = "Can ascoril cause lactic acidosis?"
    state = await graph.ainvoke(new_investigation(question, Playbook()))
    assert state["status"] == "not_applicable"


async def test_a_confirmed_brand_name_is_shown():
    calls = []
    state = await ask("Can Glucophage cause lactic acidosis?", calls)
    assert 'You wrote "glucophage", which is metformin' in state["steps"][0]
    assert state["assessment"]


@pytest.mark.parametrize(
    ("question", "drug", "named"),
    [
        ("Can Metformin cause rash?", "metformin hydrochloride", True),
        ("Can valproate cause rash?", "valproic acid", False),
        ("Can insulin aspart cause rash?", "insulin glargine", False),
        ("Can ascoril cause rash?", "acetylcysteine", False),
        ("Can calcium cause rash?", "calcium", True),
        ("Can ascoril cause rash?", "calcium", False),
    ],
)
def test_the_question_must_name_the_drug(question, drug, named):
    assert names_drug(question, drug) is named


async def test_findings_without_evidence_are_removed():
    report = Report(
        summary="s",
        findings=[
            Finding(statement="Real", evidence_ids=["[FAERS-1]"]),
            Finding(statement="Invented", evidence_ids=["PMID-404"]),
            Finding(statement="Bare", evidence_ids=[]),
        ],
        limitations=[],
        next_step="n",
    )
    graph = build_investigator(
        FakeAnalyst(Report=report), make_tools(), checkpointer=InMemorySaver()
    )
    config = {"configurable": {"thread_id": "1"}}
    state = await graph.ainvoke(new_investigation(QUESTION, Playbook()), config)
    assert [f["statement"] for f in state["report"]["findings"]] == ["Real"]
    assert "__interrupt__" in state

    done = await graph.ainvoke(
        Command(resume=Review(decision="approve", reviewer="Dr Rao").model_dump()), config
    )
    assert done["status"] == "approved"


@pytest.mark.parametrize(
    ("quote", "found"),
    [("the RISK  was two times higher.", True), ("risk", False), ("the risk was lower", False)],
)
def test_quote_check(quote, found):
    assert contains_quote("Overall, the risk was two times higher in users.", quote) is found


def test_quotes_may_differ_in_dashes_and_marks_but_not_in_words():
    source = "RESULTS: The odds ratio was 2.5 (95% CI, 1.2\u20134.1) in long\u2010term users."
    assert contains_quote(source, "the odds ratio was 2.5 (95% CI 1.2-4.1) in long-term users")
    assert not contains_quote(source, "the odds ratio was 3.5 (95% CI 1.2-4.1) in long-term users")
    assert not contains_quote(source, "odds ratio was 2.5 (95% CI 1.2-4.1) in long-term use")


@pytest.mark.parametrize(
    ("change", "stance"),
    [
        ({}, "supports"),  # a study without a ratio, such as a case report
        ({"ratio_low": 1.4, "ratio_high": 9.1}, "supports"),
        ({"ratio_low": 0.8, "ratio_high": 9.1}, "unclear"),  # could be chance
        ({"ratio_low": 0.7, "ratio_high": 8.8}, "supports"),  # not in the study, so not used
        ({"same_reaction": False}, "unclear"),
        ({"subject": "other"}, "unclear"),
        ({"stance": "contradicts"}, "unclear"),  # no numbers that show it is safe
        # Seen in a real run: "OR 0.81 (0.44 to 1.50)" was taken as proof that ibuprofen is safe.
        ({"stance": "contradicts", "ratio_low": 0.44, "ratio_high": 1.5}, "unclear"),
        ({"stance": "contradicts", "ratio_low": 0.8, "ratio_high": 1.1}, "contradicts"),
        (
            {
                "stance": "contradicts",
                "ratio_low": 0.8,
                "ratio_high": 1.1,
                "subject": "its drug class",
            },
            "unclear",
        ),
    ],
)
def test_what_a_study_counts_for(change, stance):
    source = "Ratios (95% CI): 1.4-9.1, 0.8-9.1, 0.44 to 1.50, and 0.8 to 1.1."
    assert judge_study(STUDY.model_copy(update=change), source)[0] == stance


def test_only_investigations_reserve_long_replies(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    investigator = create_investigator_model("groq:openai/gpt-oss-20b")
    assert (investigator.max_tokens, investigator.max_retries) == (GROQ_LONG_REPLY, 8)
    assert create_chat_model("groq:openai/gpt-oss-20b").max_tokens is None


def test_a_drug_class_result_counts_half():
    whole = judge_study(STUDY, "")[1]
    assert judge_study(STUDY.model_copy(update={"subject": "its drug class"}), "")[1] == whole / 2


# --- The service ------------------------------------------------------------------------------


def opened(tmp_path, analyst, **options):
    return open_investigations(
        tmp_path / "state" / "i.db",
        analyst,
        make_tools(),
        PlaybookStore(tmp_path / "playbooks"),
        **options,
    )


async def test_waiting_review_survives_a_restart(tmp_path):
    async with opened(tmp_path, FakeAnalyst()) as service:
        started = await service.start(QUESTION)
        assert started.status == "running"
        await service.wait(started.id)
        assert (await service.get(started.id)).status == "waiting"

    analyst = FakeAnalyst()
    async with opened(tmp_path, analyst) as service:
        found = await service.get(started.id)
        assert (found.status, found.verdict) == ("waiting", "possible signal")
        assert found.report["summary"] == "A summary."
        await service.review(started.id, Review(decision="approve", reviewer="Dr Rao"))
        await service.wait(started.id)
        assert (await service.get(started.id)).status == "approved"
        with pytest.raises(ReviewError):
            await service.review(started.id, Review(decision="reject", reviewer="Dr Rao"))
    assert analyst.asked == []  # nothing had to be done again


async def test_work_cut_off_by_a_shutdown_continues(tmp_path):
    reached = asyncio.Event()

    class StuckAnalyst(FakeAnalyst):
        async def ask(self, schema, instructions, content):
            if schema.__name__ == "Critique":
                reached.set()
                await asyncio.sleep(60)
            return await super().ask(schema, instructions, content)

    async with opened(tmp_path, StuckAnalyst()) as service:
        started = await service.start(QUESTION)
        await asyncio.wait_for(reached.wait(), 5)

    analyst = FakeAnalyst()
    async with opened(tmp_path, analyst) as service:
        await service.wait(started.id)
        assert (await service.get(started.id)).status == "waiting"
    assert analyst.count("Plan") == 0  # it continued from the last saved step
    assert analyst.count("Critique") == 1


async def test_reviewer_can_ask_for_more(tmp_path):
    analyst = FakeAnalyst(
        Critique=lambda _, content: looking_further(
            *(["kidney function"] if "human reviewer" in content else [])
        )
    )
    async with opened(tmp_path, analyst) as service:
        started = await service.start(QUESTION)
        await service.wait(started.id)
        review = Review(decision="look further", reviewer="Dr Rao", comment="Check kidney disease")
        await service.review(started.id, review)
        await service.wait(started.id)
        found = await service.get(started.id)
        assert found.status == "waiting"
        assert analyst.count("StudyReadings") == 2
        assert any("Check kidney disease" in content for *_, content in analyst.asked)


async def test_failure_has_a_safe_message(tmp_path):
    def broken(*_):
        raise RuntimeError("secret detail")

    async with opened(tmp_path, FakeAnalyst(Plan=broken)) as service:
        started = await service.start(QUESTION)
        await service.wait(started.id)
        found = await service.get(started.id)
        assert found.status == "failed"
        assert "secret" not in found.message
        assert [i.id for i in await service.recent()] == [started.id]


def failing_writer(error, **answers):
    def fail(*_):
        raise error

    return FakeAnalyst(Report=fail, **answers)


async def write_with(analyst, tools=None):
    graph = build_investigator(analyst, tools or make_tools(), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}
    return await graph.ainvoke(new_investigation(QUESTION, Playbook()), config)


async def test_an_unusable_report_is_replaced_by_the_evidence():
    """Seen in a real run: the model left out one field, and all the work was lost."""
    state = await write_with(failing_writer(BadReplyError("bad")))
    usual = await write_with(FakeAnalyst())
    assert state["assessment"] == usual["assessment"]
    assert "__interrupt__" in state  # a person still reviews it
    report = state["report"]
    assert report["summary"].startswith(f"Verdict: {state['assessment']['verdict']}.")
    assert {i for f in report["findings"] for i in f["evidence_ids"]} == {"FAERS-1", "PMID-1"}
    assert any("Listed the evidence" in step for step in state["steps"])


async def test_a_plain_report_is_never_empty():
    unclear = StudyReadings(studies=[STUDY.model_copy(update={"stance": "unclear"})])
    analyst = failing_writer(BadReplyError("bad"), StudyReadings=unclear)
    state = await write_with(analyst, make_tools(stats=statistics(prr=1.0)))
    assert state["assessment"]["verdict"] == "no signal"
    assert state["report"]["findings"]


async def test_other_writer_failures_are_not_hidden():
    with pytest.raises(TimeoutError):
        await write_with(failing_writer(TimeoutError()))


@pytest.mark.parametrize(("mixture", "stance"), [(True, "unclear"), (False, "supports")])
async def test_a_warning_for_a_mixture_is_not_a_warning_for_one_drug(monkeypatch, mixture, stance):
    """Seen in a real run: a label for three drugs made hair loss a known risk of amoxicillin."""
    monkeypatch.setitem(LABEL, "mixture", mixture)
    analyst = FakeAnalyst(LabelReading=LabelReading(warns=True, quote=WARNING))
    state = await run(analyst, make_tools(excerpts=[{"section": "warnings", "text": WARNING}]))
    assert state["evidence"]["LABEL"]["stance"] == stance
    assert ("mixtures" in state["evidence"]["LABEL"]["summary"]) == mixture
    assert (state["assessment"]["verdict"] == "known risk") != mixture

"""The improvement loop runs on the real workflow, in a pretend world with known answers."""

import pytest

from investigator_fakes import PLAN, STUDY, FakeAnalyst, make_tools, statistics
from pharma_assist.investigator.benchmark import (
    Case,
    CaseResult,
    format_report,
    load_cases,
    run_cases,
    score,
)
from pharma_assist.investigator.commands import CASES as CASE_FILES
from pharma_assist.investigator.improver import (
    Proposal,
    RejectedProposalError,
    UnfairComparisonError,
    apply_proposal,
    describe_mistakes,
    improve,
)
from pharma_assist.investigator.playbook import Playbook, PlaybookStore
from pharma_assist.investigator.workflow import StudyReadings, build_investigator

# In this world real links have a PRR of 1.6, below the usual limit of 2, and studies are unclear.
PRR = {"alpha": 1.6, "beta": 1.6, "gamma": 1.0, "delta": 1.0}


def case(drug, split="dev"):
    return Case(drug=drug, reaction="rash", linked=PRR.get(drug, 1.6) > 1.5, split=split)


CASES = [case("alpha"), case("gamma"), case("beta", "holdout"), case("delta", "holdout")]


def world(prr=PRR, fail=()):
    unclear = STUDY.model_copy(update={"stance": "unclear"})
    analyst = FakeAnalyst(
        Plan=lambda _, question: PLAN.model_copy(update={"drug": question.split()[1]}),
        StudyReadings=StudyReadings(studies=[unclear]),
    )
    tools = make_tools(stats=lambda drug: statistics(prr=prr[drug]), fail=fail)
    investigator = build_investigator(analyst, tools, with_report=False)

    async def evaluate(playbook, cases):
        return await run_cases(investigator, cases, playbook, show=False)

    return evaluate


def coach(*changes):
    proposals = iter(
        Proposal(root_cause="cause", field=f, new_value=v, reason="because") for f, v in changes
    )
    return FakeAnalyst(Proposal=lambda *_: next(proposals))


@pytest.fixture
def store(tmp_path):
    store = PlaybookStore(tmp_path)
    store.propose(Playbook(signal_threshold=1.0))
    store.activate(1)
    return store


async def test_a_real_improvement_is_saved_but_not_activated(store):
    learner = coach(("signal_threshold", "3"), ("min_prr", "1.5"))
    saved = await improve(learner, world(), store, CASES, say=lambda _: None)
    assert saved.version == 2
    assert saved.playbook.min_prr == 1.5
    assert saved.playbook.signal_threshold == 1.0  # the change that did not help was dropped
    assert saved.scores["dev"] == {"before": 0.5, "after": 1.0}
    assert saved.scores["holdout"] == {"before": 0.5, "after": 1.0}
    assert store.active().min_prr == 2.0
    store.activate(2)
    assert store.active().min_prr == 1.5


async def test_the_improver_never_sees_hidden_cases(store):
    learner = coach(("min_prr", "1.5"))
    await improve(learner, world(), store, CASES, say=lambda _: None)
    shown = " ".join(content for *_, content in learner.asked)
    assert "alpha" in shown
    assert "beta" not in shown
    assert "delta" not in shown


async def test_a_change_that_only_fits_the_examples_is_thrown_away(store):
    # "delta" is a false link with a PRR of 1.6, so a lower limit breaks a hidden case.
    prr = {**PRR, "delta": 1.6, "beta": 5.0}
    result = await improve(coach(("min_prr", "1.5")), world(prr), store, CASES, say=lambda _: None)
    assert result is None
    assert len(store.versions()) == 1


async def test_technical_failures_stop_the_comparison(store):
    with pytest.raises(UnfairComparisonError):
        await improve(coach(), world(fail=["report_statistics"]), store, CASES, say=lambda _: None)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("min_prr", "0.1", "greater than"),
        ("min_prr", "a lot", "valid number"),
        ("hide_label", "false", "no setting"),
        ("min_prr", "2.0", "nothing"),
        ("study_guidance", "Treat alpha as risky", "names test cases"),
        ("study_guidance", "x" * 601, "at most 600"),
    ],
)
def test_bad_proposals_are_refused(field, value, reason):
    proposal = Proposal(root_cause="", field=field, new_value=value, reason="")
    with pytest.raises(RejectedProposalError, match=reason):
        apply_proposal(Playbook(), proposal, CASES)


@pytest.mark.parametrize(("level", "size"), [("standard", 12), ("hard", 14)])
def test_benchmark_is_balanced_and_splits_do_not_overlap(level, size):
    cases = load_cases(CASE_FILES[level])
    dev = [c for c in cases if c.split == "dev"]
    holdout = [c for c in cases if c.split == "holdout"]
    assert len(dev) == len(holdout) == size
    assert sum(c.linked for c in dev) == sum(c.linked for c in holdout) == size / 2
    assert not {c.name for c in dev} & {c.name for c in holdout}


async def test_errors_are_not_counted_as_wrong_answers():
    results = await world(fail=["report_statistics"])(Playbook(), CASES)
    assert score(results).errors == 4
    assert score(results).cases == 0


def test_levels_share_no_case_and_every_hard_case_has_a_source():
    standard, hard = (load_cases(path) for path in CASE_FILES.values())
    assert not {c.name for c in standard} & {c.name for c in hard}
    assert all(c.trap and c.basis and c.source.startswith("https://doi.org/10.") for c in hard)


def test_ordinary_words_are_allowed_in_advice_but_case_names_are_not():
    cases = [
        Case(drug="empagliflozin", reaction="lower limb amputation", linked=False, split="dev"),
        Case(drug="saxagliptin", reaction="heart failure", linked=True, split="holdout"),
    ]

    def advise(text):
        proposal = Proposal(root_cause="", field="study_guidance", new_value=text, reason="")
        return apply_proposal(Playbook(), proposal, cases)

    assert advise("Treat a lower risk or a failure to show harm as unclear.").study_guidance
    for text in ("Watch for Heart  failure.", "Trust saxagliptin studies."):
        with pytest.raises(RejectedProposalError, match="names test cases"):
            advise(text)


def test_the_improver_request_fits_a_free_plan():
    """Free Groq plans allow 8,000 tokens a minute, and 4,096 of them are kept for the reply."""
    cases = [c for path in CASE_FILES.values() for c in load_cases(path, "dev")]
    results = [CaseResult(case=c, evidence="long " * 5000, explanation=["+1.5 x"]) for c in cases]
    text = describe_mistakes(Playbook(study_guidance="x" * 600), results, ["tried this"] * 5)
    assert len(text) / 4 < 3000
    assert "Real links missed: 13. False alarms: 13." in text
    assert "there is a real link" in text
    assert "there is no real link" in text


async def test_a_used_up_limit_stops_the_run_and_loses_nothing():
    class RateLimitError(Exception):
        pass

    class LimitedInvestigator:
        calls = 0

        async def ainvoke(self, _):
            self.calls += 1
            raise RateLimitError("429")

    investigator = LimitedInvestigator()
    results = await run_cases(investigator, CASES, Playbook(), show=False)
    assert investigator.calls == 1
    assert len(results) == len(CASES)
    assert all(r.error for r in results)


async def test_the_report_compares_with_fda_reports_alone():
    results = await world()(Playbook(min_prr=1.5, signal_threshold=1.0), CASES)
    assert all(r.reports_correct for r in results)
    assert "| 4 of 4 |" in format_report({"dev": results}, [])

"""The self-improvement loop.

    find mistakes ─► propose one change ─► test on the same cases ─► test on hidden cases ─► save
                                                                                            │
                                                           a person activates it ◄───────────┘

The improver sees only the "dev" cases. The "holdout" cases show whether a change is a real
improvement or only fits the examples it was made from.
"""

import json
import re
from collections.abc import Awaitable, Callable

from pydantic import BaseModel, ValidationError

from pharma_assist.investigator import prompts
from pharma_assist.investigator.benchmark import Case, CaseResult, score
from pharma_assist.investigator.playbook import Playbook, PlaybookStore, PlaybookVersion
from pharma_assist.llm import Analyst

Evaluate = Callable[[Playbook, list[Case]], Awaitable[list[CaseResult]]]
# Free model plans limit the size of one request, so the improver sees a sample of each kind.
MAX_MISTAKES_SHOWN = 4
MAX_EVIDENCE_CHARS = 1500


class Proposal(BaseModel):
    root_cause: str
    field: str
    new_value: str
    reason: str


class RejectedProposalError(ValueError):
    pass


class UnfairComparisonError(RuntimeError):
    """Some cases failed for technical reasons, so two versions cannot be compared."""


def apply_proposal(playbook: Playbook, proposal: Proposal, cases: list[Case]) -> Playbook:
    """Make the change, or refuse it if it breaks a rule."""
    if proposal.field not in Playbook.model_fields:
        raise RejectedProposalError(f"There is no setting called {proposal.field}.")
    if Playbook.model_fields[proposal.field].annotation is str:
        advice = f" {' '.join(re.findall(r'[a-z]+', proposal.new_value.lower()))} "
        # Whole names are compared, so ordinary words such as "lower" or "failure" stay allowed.
        names = {" ".join(re.findall(r"[a-z]+", n.lower())) for c in cases for n in c.names}
        if leaked := sorted(name for name in names if f" {name} " in advice):
            raise RejectedProposalError(f"The advice names test cases: {', '.join(leaked)}.")
    try:
        changed = Playbook(**{**playbook.model_dump(), proposal.field: proposal.new_value})
    except ValidationError as exc:
        raise RejectedProposalError(f"Not allowed: {exc.errors()[0]['msg']}.") from exc
    if changed == playbook:
        raise RejectedProposalError("This changes nothing.")
    return changed


def describe_mistakes(playbook: Playbook, results: list[CaseResult], tried: list[str]) -> str:
    settings = {
        name: {"value": getattr(playbook, name), "meaning": field.description}
        for name, field in Playbook.model_fields.items()
    }
    wrong = [r for r in results if not r.correct]
    missed = [r for r in wrong if r.case.linked]
    false_alarms = [r for r in wrong if not r.case.linked]
    half = MAX_MISTAKES_SHOWN // 2
    mistakes = [*missed[:half], *false_alarms[:half], *missed[half:], *false_alarms[half:]]
    parts = [
        f"Playbook:\n{json.dumps(settings)}",
        f"Real links missed: {len(missed)}. False alarms: {len(false_alarms)}. Examples:",
    ]
    for result in mistakes[:MAX_MISTAKES_SHOWN]:
        truth = "a real link" if result.case.linked else "no real link"
        parts.append(
            f"Verdict was '{result.verdict}', but there is {truth}.\n"
            f"Points: {'; '.join(result.explanation) or 'none'}\n"
            f"{result.evidence[:MAX_EVIDENCE_CHARS]}"
        )
    right = [f"{r.case.name}: {r.points:+.1f} points" for r in results if r.correct]
    parts.append("Already right, and must stay right:\n" + "\n".join(right))
    if tried:
        parts.append("Already tried:\n" + "\n".join(tried))
    return "\n\n".join(parts)


async def improve(
    analyst: Analyst,
    evaluate: Evaluate,
    store: PlaybookStore,
    cases: list[Case],
    rounds: int = 3,
    say: Callable[[str], None] = print,
) -> PlaybookVersion | None:
    """Try up to `rounds` changes. Returns a saved proposal, or None if nothing really helped."""
    dev = [c for c in cases if c.split == "dev"]
    holdout = [c for c in cases if c.split == "holdout"]

    async def measure(playbook: Playbook, group: list[Case]) -> list[CaseResult]:
        results = await evaluate(playbook, group)
        if failed := [r for r in results if r.error]:
            raise UnfairComparisonError(
                f"{len(failed)} cases could not be run, for example {failed[0].case.name}: "
                f"{failed[0].error}"
            )
        return results

    best = store.active()
    say("Scoring the current playbook on the dev cases")
    results = await measure(best, dev)
    start = score(results).accuracy
    changes: list[Proposal] = []
    tried: list[str] = []

    for number in range(1, rounds + 1):
        if all(r.correct for r in results):
            say("No mistakes left to learn from in the dev cases.")
            break
        before = score(results).accuracy
        proposal = await analyst.ask(
            Proposal, prompts.IMPROVER, describe_mistakes(best, results, tried)
        )
        change = f"{proposal.field} = {proposal.new_value}"
        say(f"\nRound {number}: {proposal.root_cause}\nProposed: {change}")
        try:
            candidate = apply_proposal(best, proposal, cases)
        except RejectedProposalError as exc:
            say(f"Refused: {exc}")
            tried.append(f"{change} (refused: {exc})")
            continue
        new_results = await measure(candidate, dev)
        after = score(new_results).accuracy
        say(f"Dev accuracy: {before:.0%} -> {after:.0%}")
        if after > before:
            best, results = candidate, new_results
            changes.append(proposal)
            tried.append(f"{change} (kept)")
        else:
            tried.append(f"{change} (dropped, accuracy {before:.0%} -> {after:.0%})")

    if not changes:
        say("\nNo change helped, so the playbook stays as it is.")
        return None

    # The hidden cases are used once, at the end, so they cannot steer the search.
    say("\nChecking the result on the hidden cases")
    old_hidden = score(await measure(store.active(), holdout)).accuracy
    new_hidden = score(await measure(best, holdout)).accuracy
    say(f"Hidden accuracy: {old_hidden:.0%} -> {new_hidden:.0%}")
    if new_hidden < old_hidden:
        say("It got worse on cases it had not seen, so the change is thrown away.")
        return None
    return store.propose(
        best,
        change="; ".join(f"{c.field} = {c.new_value}" for c in changes),
        reason=" ".join(c.reason for c in changes),
        scores={
            "dev": {"before": start, "after": score(results).accuracy},
            "holdout": {"before": old_hidden, "after": new_hidden},
        },
    )

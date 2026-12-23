"""Terminal commands for the investigator."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from pharma_assist.assistant import load_tools
from pharma_assist.config import PROJECT_ROOT, Settings, StartupError
from pharma_assist.disk_cache import DiskCache
from pharma_assist.investigator.benchmark import (
    Case,
    CaseResult,
    Split,
    format_report,
    load_cases,
    run_cases,
)
from pharma_assist.investigator.improver import UnfairComparisonError, improve
from pharma_assist.investigator.playbook import Playbook, PlaybookStore
from pharma_assist.investigator.service import open_investigations
from pharma_assist.investigator.workflow import REQUIRED_TOOLS, Review, build_investigator
from pharma_assist.llm import Analyst, create_investigator_model

CASES = {
    "standard": PROJECT_ROOT / "evals" / "safety.jsonl",
    "hard": PROJECT_ROOT / "evals" / "safety-hard.jsonl",
}
RESULTS = PROJECT_ROOT / "evals" / "results"


@asynccontextmanager
async def _tools(settings: Settings) -> AsyncIterator[list]:
    async with AsyncExitStack() as stack:
        tools = await load_tools(settings, stack)
        if not {tool.name for tool in tools} >= set(REQUIRED_TOOLS):
            raise StartupError(
                "The FDA server is not running. Remove APP_OPENFDA_MCP_URL to fix it."
            )
        yield tools


def _analyst(settings: Settings, model: str, sample: int = 0) -> Analyst:
    """An analyst for benchmarks: patient with rate limits, and never asks the same thing twice."""
    cache = DiskCache(settings.state_dir / "model_cache.db")
    return Analyst(create_investigator_model(model, settings.llm_timeout_s), model, cache, sample)


async def investigate(settings: Settings, question: str) -> None:
    analyst = Analyst(create_investigator_model(settings.llm_model, settings.llm_timeout_s))
    path = settings.state_dir / "investigations.db"
    store = PlaybookStore(settings.playbooks_dir)
    async with (
        _tools(settings) as tools,
        open_investigations(path, analyst, tools, store, resume=False) as service,
    ):
        investigation = await service.start(question)
        shown = 0
        while investigation.status == "running":
            await asyncio.sleep(0.5)
            investigation = await service.get(investigation.id) or investigation
            for step in investigation.steps[shown:]:
                print(f"  - {step}")
            shown = len(investigation.steps)
        if investigation.status != "waiting" or investigation.report is None:
            print(f"\n{investigation.message}")
            return

        print(f"\nVerdict: {investigation.verdict}\n\n{investigation.report['summary']}\n")
        for finding in investigation.report["findings"]:
            print(f"- {finding['statement']} [{', '.join(finding['evidence_ids'])}]")
        print("\nLimitations:")
        for limitation in investigation.report["limitations"]:
            print(f"- {limitation}")
        choice = await asyncio.to_thread(
            input, "\nApprove this report? (y/n, Enter to decide later) "
        )
        if choice.lower() in ("y", "n"):
            decision = "approve" if choice.lower() == "y" else "reject"
            await service.review(
                investigation.id, Review(decision=decision, reviewer="terminal user")
            )
            await service.wait(investigation.id)
            print("Saved your decision.")
        else:
            print("Saved. You can review it on the web page.")


async def benchmark(
    settings: Settings, level: str, split: str, with_label: bool, sample: int
) -> int:
    store = PlaybookStore(settings.playbooks_dir)
    levels = list(CASES) if level == "all" else [level]
    incomplete = 0
    async with _tools(settings) as tools:
        investigator = build_investigator(
            _analyst(settings, settings.llm_model, sample), tools, with_report=False
        )
        for name in levels:
            results: dict[str, list[CaseResult]] = {}
            splits: tuple[Split, ...] = ("dev", "holdout")
            for part in splits:
                if split in (part, "all"):
                    print(f"{name} {part} cases")
                    results[part] = await run_cases(
                        investigator,
                        load_cases(CASES[name], part),
                        store.active(),
                        hide_label=not with_label,
                    )
            notes = [
                f"{name.capitalize()} cases, playbook version {store.active_version}, "
                f"model `{settings.llm_model}`. "
                f"The drug label was {'visible' if with_label else 'hidden'}."
            ]
            report = format_report(results, notes)
            print(f"\n{report}")
            if failed := sum(bool(r.error) for group in results.values() for r in group):
                incomplete += failed
                print(
                    f"Not saved: {failed} cases could not be run. Finished answers are kept, so "
                    "run the same command again later to complete them.\n"
                )
                continue
            stem = "safety" if name == "standard" else "safety-hard"
            stem += "" if split == "all" else f"-{split}"
            path = RESULTS / f"{stem}{'-with-label' if with_label else ''}.md"
            RESULTS.mkdir(parents=True, exist_ok=True)
            path.write_text(report, encoding="utf-8")
            print(f"Saved to {path}\n")
    return int(incomplete > 0)


async def run_improvement(settings: Settings, rounds: int) -> int:
    store = PlaybookStore(settings.playbooks_dir)
    if not store.versions():
        store.propose(Playbook())
    async with _tools(settings) as tools:
        investigator = build_investigator(
            _analyst(settings, settings.llm_model), tools, with_report=False
        )

        async def evaluate(playbook: Playbook, cases: list[Case]) -> list[CaseResult]:
            return await run_cases(investigator, cases, playbook)

        # Finding a root cause is harder than reading one study, so it gets the larger model.
        # The standard cases are included, so learning from hard ones cannot break easy ones.
        cases = [case for path in CASES.values() for case in load_cases(path)]
        coach = _analyst(settings, settings.judge_model)
        try:
            proposal = await improve(coach, evaluate, store, cases, rounds)
        except UnfairComparisonError as exc:
            print(f"\nStopped: {exc}\nFinished cases are saved, so run the same command again.")
            return 1
    if proposal:
        print(
            f"\nSaved as version {proposal.version}: {proposal.change}\n"
            f"It is NOT in use yet. Read playbooks/v{proposal.version:03}.json, then run:\n"
            f"  uv run pharma-assist playbook --use {proposal.version}"
        )
    return 0


def playbook(settings: Settings, use: int | None) -> None:
    store = PlaybookStore(settings.playbooks_dir)
    if use is not None:
        try:
            store.activate(use)
        except ValueError as exc:
            raise StartupError(str(exc)) from exc
    for entry in store.versions():
        mark = "*" if entry.version == store.active_version else " "
        scores = ", ".join(
            f"{name} {s['before']:.0%} -> {s['after']:.0%}" for name, s in entry.scores.items()
        )
        print(f"{mark} v{entry.version}  {entry.change}" + (f"  ({scores})" if scores else ""))
    print("\n* is in use. Restart the app after a change.")

"""Evaluation: retrieval metrics that need no LLM, and an LLM judge for complete answers.

Results are written to `evals/results/`.
"""

import json
import math
import time
from pathlib import Path
from statistics import mean
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from pharma_assist.assistant import Answer, open_assistant
from pharma_assist.config import PROJECT_ROOT, Settings
from pharma_assist.database import ensure_database, run_query
from pharma_assist.llm import create_chat_model, structured
from pharma_assist.rag.chunking import load_sources
from pharma_assist.rag.embeddings import create_embeddings
from pharma_assist.rag.index import DocumentIndex

EVALS_DIR = PROJECT_ROOT / "evals"
MODES = ("keyword", "dense", "hybrid")
CHUNK_SIZES = (150, 700)  # splitting inside sections against keeping them whole
K = 5
MIN_HIT_RATE = 0.85  # CI fails when hybrid search drops below this


def load_cases(name: str) -> list[dict[str, Any]]:
    lines = (EVALS_DIR / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


# --- Retrieval -------------------------------------------------------------------------------


def score_ranking(found: list[str], relevant: set[str], k: int = K) -> dict[str, float]:
    """Score one ranked list of sections, counting each section once at its best position."""
    ranked = list(dict.fromkeys(found))[:k]
    hits = [position for position, item in enumerate(ranked, 1) if item in relevant]
    ideal = sum(1 / math.log2(p + 1) for p in range(1, min(len(relevant), k) + 1))
    return {
        f"hit@{k}": float(bool(hits)),
        "hit@1": float(1 in hits),
        "mrr": 1 / hits[0] if hits else 0.0,
        f"ndcg@{k}": sum(1 / math.log2(p + 1) for p in hits) / ideal,
    }


def run_retrieval(settings: Settings) -> int:
    """Compare search modes and chunk sizes. Returns 1 if quality is below the CI threshold."""
    cases = load_cases("retrieval")
    embeddings = create_embeddings(settings.embedding_model)
    sources = load_sources(settings.corpus_dir)  # uploads would change the benchmark
    rows, misses = [], []
    for size in CHUNK_SIZES:
        client = QdrantClient(":memory:")
        index = DocumentIndex(client, embeddings, "eval", size, size // 8)
        index.sync(sources)
        for mode in MODES:
            scores = []
            for case in cases:
                chunks = index.search(case["question"], K, mode)
                found = [f"{c.metadata['doc_id']}/{c.metadata['section']}" for c in chunks]
                scores.append(score_ranking(found, set(case["relevant"])))
                if mode == "hybrid" and size == CHUNK_SIZES[-1] and not scores[-1][f"hit@{K}"]:
                    misses.append(case["question"])
            average = {name: round(mean(s[name] for s in scores), 3) for name in scores[0]}
            rows.append({"chunk_size": size, "mode": mode, **average})

    lines = [
        "# Retrieval evaluation",
        "",
        f"{len(cases)} questions, embedding model `{settings.embedding_model}`.",
        "",
        _table(rows),
        "",
        f"Missed by hybrid search at chunk size {CHUNK_SIZES[-1]}: "
        + ("; ".join(misses) or "none"),
    ]
    _save("retrieval", "\n".join(lines), {"embedding": settings.embedding_model, "rows": rows})
    best = max(row[f"hit@{K}"] for row in rows if row["mode"] == "hybrid")
    return int(best < MIN_HIT_RATE)


# --- Answers ---------------------------------------------------------------------------------


class Claim(BaseModel):
    claim: str
    supported: bool


class Judgement(BaseModel):
    claims: list[Claim] = Field(description="Every factual claim, checked against the evidence")
    relevance: int = Field(description="1 (does not address the question) to 5 (fully answers it)")
    correct: bool = Field(description="Whether the answer agrees with the reference")
    reason: str


JUDGE = """\
You grade answers from a question-answering system. Be strict.
1. Split the answer into factual claims. A claim is supported only if the evidence states it.
2. Rate from 1 to 5 how well the answer addresses the question.
3. Mark it correct if it agrees with the reference. Rounding, different wording and additional \
supported detail are fine. A wrong number, or a missing part of the reference, is not.
"""


async def judge_answer(
    model: BaseChatModel, question: str, reference: str, answer: Answer
) -> Judgement:
    evidence = [f"{s.title} - {s.section}: {s.text}" for s in answer.sources]
    evidence += [f"{call['name']} {call['args']}: {call['output']}" for call in answer.tool_calls]
    request = (
        f"Question: {question}\n\nReference: {reference}\n\n"
        f"Evidence:\n{chr(10).join(evidence)}\n\nAnswer:\n{answer.answer}"
    )
    return await structured(model, Judgement).ainvoke([SystemMessage(JUDGE), HumanMessage(request)])


async def run_answers(settings: Settings, limit: int | None = None) -> int:
    """Run the whole workflow on each case and grade routing, tool use and answer quality."""
    # Free plans allow few tokens per minute, so wait out rate limits instead of failing the case.
    settings = settings.model_copy(update={"llm_max_retries": 8})
    cases = load_cases("answers")[:limit]
    database = ensure_database(settings.database_path)
    judge = create_chat_model(
        settings.judge_model, settings.llm_timeout_s, settings.llm_max_retries
    )
    rows: list[dict[str, Any]] = []
    async with open_assistant(settings) as assistant:
        for number, case in enumerate(cases, 1):
            row = await _run_case(assistant, judge, database, case)
            rows.append(row)
            print(
                f"[{number}/{len(cases)}] {'pass' if row['passed'] else 'FAIL'}  {row['question']}"
            )

    finished = [r for r in rows if not r["error"]]
    summary = [
        {"metric": label, "score": _average(finished, key), "cases": _count(finished, key)}
        for label, key in [
            ("Correct route", "route_ok"),
            ("Expected tools used", "tools_ok"),
            ("Refused when it should", "status_ok"),
            ("Faithfulness (claims supported)", "faithfulness"),
            ("Relevance (1 to 5)", "relevance"),
            ("Correct against reference", "correct"),
        ]
    ]
    lines = [
        "# Answer evaluation",
        "",
        f"{len(rows)} questions, {len(rows) - len(finished)} errors. "
        f"Model `{settings.llm_model}`, judge `{settings.judge_model}`, "
        f"embedding model `{settings.embedding_model}`.",
        "",
        _table(summary),
        "",
        "## Failed cases",
        "",
        *([f"- {r['question']} - {r['reason']}" for r in rows if not r["passed"]] or ["None"]),
    ]
    _save("answers", "\n".join(lines), {"summary": summary, "cases": rows})
    return int(len(finished) < len(rows))


async def _run_case(
    assistant: Any, judge: BaseChatModel, database: Path, case: dict[str, Any]
) -> dict[str, Any]:
    row: dict[str, Any] = {"question": case["question"], "error": False, "reason": ""}
    row |= dict.fromkeys(["tools_ok", "status_ok", "faithfulness", "relevance", "correct"])
    started = time.perf_counter()
    try:
        answer = await assistant.ask(case["question"], use_cache=False)
        row |= {"answer": answer.answer, "route_ok": answer.route == case["route"]}
        if "tools" in case:
            used = {call["name"] for call in answer.tool_calls if call["ok"]}
            row["tools_ok"] = set(case["tools"]) <= used
        if "status" in case:
            row["status_ok"] = answer.status == case["status"]
        else:
            reference = case.get("reference") or str(
                run_query(database, case["reference_sql"])["rows"][0][0]
            )
            grade = await judge_answer(judge, case["question"], reference, answer)
            supported = [claim.supported for claim in grade.claims]
            row |= {
                # A refusal makes no claims, so it has no faithfulness score.
                "faithfulness": mean(supported) if supported else None,
                "relevance": grade.relevance,
                "correct": grade.correct,
                "reason": grade.reason,
            }
    except Exception as exc:
        row |= {"error": True, "reason": f"{type(exc).__name__}: {exc}"[:300]}
    checks = {
        "wrong route": row.get("route_ok"),
        "expected tool not used": row["tools_ok"],
        "did not refuse": row["status_ok"],
        "wrong answer": row["correct"],
    }
    failed = [name for name, passed in checks.items() if passed is False]
    row["passed"] = not failed and not row["error"]
    row["reason"] = ": ".join(filter(None, [", ".join(failed), row["reason"]]))
    row["seconds"] = round(time.perf_counter() - started, 1)
    return row


def _values(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [float(row[key]) for row in rows if row.get(key) is not None]


def _average(rows: list[dict[str, Any]], key: str) -> float | str:
    values = _values(rows, key)
    return round(mean(values), 3) if values else "n/a"


def _count(rows: list[dict[str, Any]], key: str) -> int:
    return len(_values(rows, key))


def _table(rows: list[dict[str, Any]]) -> str:
    header = list(rows[0])
    body = [[str(row[column]) for column in header] for row in rows]
    lines = [header, ["---"] * len(header), *body]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _save(name: str, report: str, data: dict[str, Any]) -> None:
    folder = EVALS_DIR / "results"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.md").write_text(report + "\n", encoding="utf-8")
    text = json.dumps(data, indent=2, ensure_ascii=False)
    (folder / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    print(f"\n{report}\n\nSaved to {folder}")

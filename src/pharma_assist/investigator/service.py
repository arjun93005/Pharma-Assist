"""Runs investigations in the background and keeps them safe across restarts."""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiosqlite
from langchain_core.tools import BaseTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic import BaseModel

from pharma_assist.investigator.playbook import PlaybookStore
from pharma_assist.investigator.workflow import (
    Review,
    State,
    build_investigator,
    evidence_graph,
    new_investigation,
)
from pharma_assist.llm import Analyst

logger = logging.getLogger(__name__)

MAX_RUNNING = 2  # each one makes several model calls, and free plans allow few per minute


class ReviewError(ValueError):
    """The review cannot be accepted. The message is safe to show to the caller."""


class Investigation(BaseModel):
    id: str
    question: str
    status: str  # running, waiting, approved, rejected, not_applicable or failed
    message: str = ""
    created: str
    playbook_version: int
    drug: str = ""
    reaction: str = ""
    verdict: str = ""
    steps: list[str] = []
    assessment: dict[str, Any] | None = None
    report: dict[str, Any] | None = None
    evidence: list[dict[str, Any]] = []
    gaps: list[str] = []
    network: dict[str, list[dict[str, str]]] | None = None
    reviews: list[dict[str, Any]] = []


class InvestigationService:
    def __init__(
        self,
        db: aiosqlite.Connection,
        saver: AsyncSqliteSaver,
        analyst: Analyst,
        tools: list[BaseTool],
        playbooks: PlaybookStore,
    ) -> None:
        self._db = db
        self._graph = build_investigator(analyst, tools, checkpointer=saver)
        self._playbooks = playbooks
        self._slots = asyncio.Semaphore(MAX_RUNNING)
        self._tasks: dict[str, asyncio.Task[None]] = {}

    async def start(self, question: str) -> Investigation:
        investigation_id = uuid.uuid4().hex
        await self._db.execute(
            "INSERT INTO investigations (id, question, status, playbook) "
            "VALUES (?, ?, 'running', ?)",
            (investigation_id, question, self._playbooks.active_version),
        )
        await self._db.commit()
        self._run(investigation_id, new_investigation(question, self._playbooks.active()))
        return await self._load(investigation_id, State())

    async def get(self, investigation_id: str) -> Investigation | None:
        rows = await self._rows("WHERE id = ?", investigation_id)
        if not rows:
            return None
        snapshot = await self._graph.aget_state(self._config(investigation_id))
        return self._describe(rows[0], State(**snapshot.values))

    async def recent(self, limit: int = 20) -> list[Investigation]:
        rows = await self._rows("ORDER BY created DESC, rowid DESC LIMIT ?", limit)
        return [self._describe(row, State()) for row in rows]

    async def review(self, investigation_id: str, review: Review) -> Investigation:
        # The status changes in one step, so two people cannot both decide.
        cursor = await self._db.execute(
            "UPDATE investigations SET status = 'running' WHERE id = ? AND status = 'waiting'",
            (investigation_id,),
        )
        await self._db.commit()
        if cursor.rowcount != 1:
            raise ReviewError("This investigation is not waiting for a review.")
        self._run(investigation_id, Command(resume=review.model_dump()))
        found = await self.get(investigation_id)
        assert found is not None  # it was updated just above
        return found

    async def resume_unfinished(self) -> int:
        """Continue investigations that were cut off when the app last stopped."""
        rows = await self._rows("WHERE status = 'running'")
        for row in rows:
            snapshot = await self._graph.aget_state(self._config(row["id"]))
            if snapshot.interrupts:
                # It stopped at the review, or just before a review was applied.
                await self._set_status(row["id"], "waiting")
            elif snapshot.values:
                self._run(row["id"], None)  # None continues from the last saved step
            else:
                self._run(row["id"], new_investigation(row["question"], self._playbooks.active()))
        return len(rows)

    async def close(self) -> None:
        for task in self._tasks.values():
            task.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    async def wait(self, investigation_id: str) -> None:
        """Wait until it finishes or needs a review."""
        if task := self._tasks.get(investigation_id):
            await asyncio.wait([task])

    @staticmethod
    def _config(investigation_id: str) -> Any:
        return {"configurable": {"thread_id": investigation_id}, "run_name": "investigation"}

    def _run(self, investigation_id: str, start: Any) -> None:
        task = asyncio.create_task(self._work(investigation_id, start))
        self._tasks[investigation_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(investigation_id, None))

    async def _work(self, investigation_id: str, start: Any) -> None:
        try:
            async with self._slots:
                result = await self._graph.ainvoke(start, self._config(investigation_id))
            status = "waiting" if "__interrupt__" in result else result["status"]
            plan, verdict = result.get("plan", {}), result.get("assessment", {}).get("verdict", "")
            await self._db.execute(
                "UPDATE investigations SET status = ?, drug = ?, reaction = ?, verdict = ?, "
                "message = ? WHERE id = ?",
                (
                    status,
                    plan.get("drug", ""),
                    plan.get("reaction", ""),
                    verdict,
                    result.get("message", ""),
                    investigation_id,
                ),
            )
            await self._db.commit()
        except Exception as exc:
            logger.exception("Investigation %s failed", investigation_id)
            await self._set_status(investigation_id, "failed", _explain(exc))

    async def _set_status(self, investigation_id: str, status: str, message: str = "") -> None:
        await self._db.execute(
            "UPDATE investigations SET status = ?, message = ? WHERE id = ?",
            (status, message, investigation_id),
        )
        await self._db.commit()

    async def _rows(self, clause: str, *values: Any) -> list[aiosqlite.Row]:
        # `clause` always comes from this file. Values from outside are bound as parameters.
        cursor = await self._db.execute(f"SELECT * FROM investigations {clause}", values)  # noqa: S608
        return list(await cursor.fetchall())

    async def _load(self, investigation_id: str, state: State) -> Investigation:
        return self._describe((await self._rows("WHERE id = ?", investigation_id))[0], state)

    @staticmethod
    def _describe(row: aiosqlite.Row, state: State) -> Investigation:
        result = Investigation(
            id=row["id"],
            question=row["question"],
            status=row["status"],
            message=row["message"],
            created=row["created"],
            playbook_version=row["playbook"],
            drug=row["drug"],
            reaction=row["reaction"],
            verdict=row["verdict"],
            steps=state.get("steps", []),
            assessment=state.get("assessment"),
            report=state.get("report"),
            reviews=state.get("reviews", []),
        )
        if state.get("plan"):
            graph = evidence_graph(state)
            result.drug, result.reaction = graph.drug, graph.reaction
            result.evidence = [item.model_dump() for item in graph.evidence]
            result.gaps = [gap.detail for gap in graph.gaps()] if graph.evidence else []
            result.network = graph.to_network()
        return result


def _explain(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if status == 429:
        return "The model provider's rate limit was reached. Wait a few minutes and start again."
    if status in (401, 403):
        return "The model provider rejected the API key."
    return "Something went wrong. The server log has the details."


@asynccontextmanager
async def open_investigations(
    path: Path,
    analyst: Analyst,
    tools: list[BaseTool],
    playbooks: PlaybookStore,
    resume: bool = True,
) -> AsyncIterator[InvestigationService]:
    """Set resume to False in a second program, or both would continue the same work."""
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(path) as db, aiosqlite.connect(path) as saver_db:
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA journal_mode = WAL")
        await db.execute(
            """CREATE TABLE IF NOT EXISTS investigations (
                id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                status TEXT NOT NULL,
                message TEXT NOT NULL DEFAULT '',
                created TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                playbook INTEGER NOT NULL,
                drug TEXT NOT NULL DEFAULT '',
                reaction TEXT NOT NULL DEFAULT '',
                verdict TEXT NOT NULL DEFAULT ''
            )"""
        )
        await db.commit()
        saver = AsyncSqliteSaver(saver_db)
        await saver.setup()
        service = InvestigationService(db, saver, analyst, tools, playbooks)
        if resume and (resumed := await service.resume_unfinished()):
            logger.info("Continuing %d unfinished investigations", resumed)
        try:
            yield service
        finally:
            await service.close()

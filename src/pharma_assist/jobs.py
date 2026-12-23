"""Background extraction jobs on a Redis Stream.

A batch of safety reports would hold API requests open for minutes. Instead the API queues each
report and returns at once, and any number of workers process the queue.
"""

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError

from pharma_assist.config import Settings, StartupError
from pharma_assist.extraction import ExtractionResult, extract_adverse_event
from pharma_assist.llm import create_chat_model

logger = logging.getLogger(__name__)

STREAM = "pharma-assist:extractions"
GROUP = "workers"
MAX_ATTEMPTS = 3
RECLAIM_AFTER_MS = 120_000  # a job held this long belongs to a worker that crashed
KEEP_RESULT_S = 86_400

Extract = Callable[[str], Awaitable[ExtractionResult]]


class Job(BaseModel):
    job_id: str
    status: Literal["queued", "done", "failed"]
    result: ExtractionResult | None = None
    error: str | None = None


class JobQueue:
    def __init__(self, redis: Any) -> None:
        self._redis = redis

    @staticmethod
    def _key(job_id: str) -> str:
        return f"pharma-assist:job:{job_id}"

    async def _save(self, job: Job) -> Job:
        await self._redis.set(self._key(job.job_id), job.model_dump_json(), ex=KEEP_RESULT_S)
        return job

    async def submit(self, text: str) -> Job:
        job = await self._save(Job(job_id=uuid.uuid4().hex, status="queued"))
        await self._redis.xadd(STREAM, {"job_id": job.job_id, "text": text})
        return job

    async def get(self, job_id: str) -> Job | None:
        data = await self._redis.get(self._key(job_id))
        return Job.model_validate_json(data) if data else None

    async def prepare(self) -> None:
        try:
            await self._redis.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):  # the group already exists
                raise

    async def work_once(self, worker: str, extract: Extract, block_ms: int = 5000) -> bool:
        """Process one job. Returns False if there was none.

        A message is removed only after its result is saved. If a worker dies first, another one
        picks the job up, so every job runs at least once.
        """
        claimed = await self._redis.xautoclaim(
            STREAM, GROUP, worker, min_idle_time=RECLAIM_AFTER_MS, count=1
        )
        messages = claimed[1]
        if not messages:
            batch = await self._redis.xreadgroup(
                GROUP, worker, {STREAM: ">"}, count=1, block=block_ms
            )
            messages = batch[0][1] if batch else []
        if not messages:
            return False
        message_id, fields = messages[0]
        job = await self._run(fields["job_id"], fields["text"], extract)
        await self._save(job)
        # Reports can hold patient details, so the text is deleted, not just acknowledged.
        await self._redis.xack(STREAM, GROUP, message_id)
        await self._redis.xdel(STREAM, message_id)
        return True

    async def _run(self, job_id: str, text: str, extract: Extract) -> Job:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                return Job(job_id=job_id, status="done", result=await extract(text))
            except Exception as exc:
                # Log the type only: the message could repeat patient details.
                logger.warning("Job %s attempt %d: %s", job_id, attempt, type(exc).__name__)
                if attempt < MAX_ATTEMPTS:
                    await asyncio.sleep(2**attempt)
        return Job(job_id=job_id, status="failed", error="The report could not be processed.")


async def run_worker(settings: Settings) -> None:
    if not settings.redis_url:
        raise StartupError("The worker needs Redis. Set APP_REDIS_URL.")
    from redis.asyncio import Redis

    model = create_chat_model(settings.llm_model, settings.llm_timeout_s, settings.llm_max_retries)
    worker = f"worker-{uuid.uuid4().hex[:8]}"
    async with Redis.from_url(settings.redis_url, decode_responses=True) as redis:
        queue = JobQueue(redis)
        ready = False
        while True:
            try:
                if not ready:
                    await queue.prepare()
                    ready = True
                    logger.info("%s is waiting for jobs", worker)
                await queue.work_once(worker, lambda text: extract_adverse_event(model, text))
            except RedisConnectionError:
                logger.warning("Redis is not reachable. Trying again in 5 seconds.")
                ready = False
                await asyncio.sleep(5)

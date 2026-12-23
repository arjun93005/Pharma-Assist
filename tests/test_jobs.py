import fakeredis
import pytest

from pharma_assist import jobs
from pharma_assist.extraction import AdverseEvent, check_event
from pharma_assist.jobs import STREAM, JobQueue


async def extract(text):
    event = AdverseEvent(
        product="Velortin", patient_age_years=None, patient_sex=None, reporter="nurse",
        onset=None, outcome=None, serious=False, reactions=[],
    )  # fmt: skip
    return check_event(event, text)


@pytest.fixture
async def redis():
    return fakeredis.FakeAsyncRedis(decode_responses=True)


@pytest.fixture
async def queue(redis, monkeypatch):
    async def no_wait(_):
        return None

    monkeypatch.setattr(jobs.asyncio, "sleep", no_wait)
    queue = JobQueue(redis)
    await queue.prepare()
    await queue.prepare()  # a second worker starting must not fail
    return queue


async def test_job_runs_and_its_text_is_deleted(queue, redis):
    job = await queue.submit("A nurse reported something.")
    assert (await queue.get(job.job_id)).status == "queued"
    assert await queue.work_once("one", extract, block_ms=1)
    done = await queue.get(job.job_id)
    assert done.status == "done"
    assert done.result.event.product == "Velortin"
    assert await redis.xlen(STREAM) == 0
    assert not await queue.work_once("one", extract, block_ms=1)


async def test_failing_job_is_retried_then_marked_failed(queue):
    attempts = []

    async def broken(text):
        attempts.append(text)
        raise RuntimeError("patient details")

    job = await queue.submit("text")
    await queue.work_once("one", broken, block_ms=1)
    failed = await queue.get(job.job_id)
    assert (failed.status, len(attempts)) == ("failed", 3)
    assert "patient details" not in failed.error


async def test_job_of_a_crashed_worker_is_taken_over(queue, redis, monkeypatch):
    job = await queue.submit("text")
    await redis.xreadgroup(jobs.GROUP, "crashed", {STREAM: ">"}, count=1)
    assert not await queue.work_once("two", extract, block_ms=1)
    monkeypatch.setattr(jobs, "RECLAIM_AFTER_MS", 0)
    assert await queue.work_once("two", extract, block_ms=1)
    assert (await queue.get(job.job_id)).status == "done"

import fakeredis
import pytest

from pharma_assist.cache import AnswerCache, MemoryStore, RedisStore, critical_terms

NAMES = frozenset({"velortin", "corvantel"})
ANSWER = {"answer": "2 mg"}


@pytest.fixture(params=["memory", "redis"])
def cache(request):
    if request.param == "memory":
        store = MemoryStore()
    else:
        store = RedisStore(fakeredis.FakeAsyncRedis(decode_responses=True))
    return AnswerCache(store, ttl_s=60, threshold=0.95)


async def test_exact_match_ignores_case_and_spacing(cache):
    await cache.set("ns", "What is the dose?", [1, 0], frozenset(), ANSWER)
    assert await cache.get_exact("ns", "  what is THE dose ") == ANSWER
    assert await cache.get_exact("other", "What is the dose?") is None


async def test_similar_match_needs_both_similarity_and_terms(cache):
    terms = frozenset({"velortin"})
    await cache.set("ns", "q", [1, 0], terms, ANSWER)
    assert await cache.get_similar("ns", [0.99, 0.05], terms) == ANSWER
    assert await cache.get_similar("ns", [0.5, 0.9], terms) is None
    assert await cache.get_similar("ns", [1, 0], frozenset({"corvantel"})) is None


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Maximum dose of Velortin", "Maximum dose of Corvantel"),
        ("Maximum dose of Velortin", "Minimum dose of Velortin"),
        ("Dose at eGFR 25", "Dose at eGFR 45"),
        ("Can I take it with food", "Can I take it without food"),
    ],
)
def test_near_identical_questions_with_different_answers(one, other):
    assert critical_terms(one, NAMES) != critical_terms(other, NAMES)


async def test_entries_expire_and_old_ones_are_dropped():
    store = MemoryStore(max_items=2)
    await store.set("gone", "x", ttl_s=-1)
    assert await store.get("gone") is None
    for key in "abc":
        await store.set(key, key, ttl_s=60)
    assert await store.get("a") is None
    assert await store.values("") == ["b", "c"]


async def test_broken_store_does_not_break_requests():
    class Broken:
        async def get(self, key):
            raise ConnectionError

        set = values = get

    cache = AnswerCache(Broken(), 60, 0.95)
    assert await cache.get_exact("ns", "q") is None
    assert await cache.get_similar("ns", [1], frozenset()) is None
    await cache.set("ns", "q", [1], frozenset(), ANSWER)

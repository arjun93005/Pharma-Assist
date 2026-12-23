from pharma_assist.rag.chunking import chunk_source, parse_markdown
from pharma_assist.rag.index import HybridRetriever, fuse_rankings


def test_chunks_never_mix_sections():
    source = parse_markdown("# Guide\n\n## One\nalpha\n\n## Two\nbeta", "guide")
    chunks = chunk_source(source, 700, 80)
    assert [(c.metadata["section"], c.page_content) for c in chunks] == [
        ("One", "alpha"),
        ("Two", "beta"),
    ]


def test_long_sections_are_split():
    source = parse_markdown("# Guide\n\n## One\n" + "word " * 400, "guide")
    chunks = chunk_source(source, 300, 40)
    assert len(chunks) > 5
    assert all(len(c.page_content) <= 300 for c in chunks)


def test_fusion_rewards_agreement():
    # "b" is second in both lists and beats items that are first in only one.
    assert fuse_rankings([["a", "b"], ["c", "b"]])[0] == "b"


def test_hybrid_search_finds_the_section(index):
    top = index.search("Velortin storage refrigerator pens", k=1)[0]
    assert top.metadata["chunk_id"].startswith("velortin-monograph")
    assert top.metadata["section"] == "Storage and Handling"


def test_keyword_search_without_a_match_returns_nothing(index):
    assert index.search("zzzz qqqq", k=5, mode="keyword") == []


def test_sync_only_touches_what_changed(index):
    one, two = parse_markdown("# One\n\nfirst", "one"), parse_markdown("# Two\n\nsecond", "two")
    assert index.sync([one, two])["added"] == 2
    before = index.version
    assert index.sync([one, two]) == {"added": 0, "removed": 0, "chunks": 2}
    assert index.version == before

    changed = parse_markdown("# Two\n\nsecond, edited", "two")
    assert index.sync([one, changed])["added"] == 1
    assert index.version != before


def test_replacing_a_document_removes_old_chunks(index):
    long = parse_markdown("# Memo\n\n## A\nzebra\n\n## B\ngiraffe", "memo")
    short = parse_markdown("# Memo\n\n## A\nzebra", "memo")
    assert index.upsert(long) == 2
    assert index.upsert(short) == 1
    assert index.search("giraffe", k=5, mode="keyword") == []


def test_works_as_a_langchain_retriever(index):
    documents = HybridRetriever(index=index, k=3).invoke("Cefavane ketoconazole")
    assert len(documents) == 3
    assert documents[0].metadata["section"] == "Drug Interactions"

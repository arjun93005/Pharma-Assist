import pytest

from conftest import CORPUS
from pharma_assist.database import create_database, run_query
from pharma_assist.evaluation import load_cases, score_ranking
from pharma_assist.rag.chunking import chunk_source, load_sources


def test_perfect_and_empty_rankings():
    assert set(score_ranking(["a", "b"], {"a", "b"}).values()) == {1.0}
    assert set(score_ranking(["x"], {"a"}).values()) == {0.0}


def test_second_place():
    scores = score_ranking(["x", "x", "a"], {"a"})  # a repeated section counts once
    assert scores["mrr"] == 0.5
    assert scores["hit@1"] == 0
    assert scores["ndcg@5"] == pytest.approx(0.631, abs=0.001)


def test_every_expected_section_exists():
    known = {
        f"{c.metadata['doc_id']}/{c.metadata['section']}"
        for source in load_sources(CORPUS)
        for c in chunk_source(source, 700, 80)
    }
    expected = {section for case in load_cases("retrieval") for section in case["relevant"]}
    assert expected <= known


def test_every_reference_query_returns_a_value(tmp_path):
    create_database(tmp_path / "db")
    for case in load_cases("answers"):
        if "reference_sql" in case:
            assert run_query(tmp_path / "db", case["reference_sql"])["rows"][0][0]

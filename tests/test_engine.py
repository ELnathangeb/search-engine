import pytest

from search_engine.engine import SearchEngine, SearchResponse


def test_search_returns_expected_structure(sample_engine):
    response = sample_engine.search("quicksort", ranker="bm25", limit=5)
    assert isinstance(response, SearchResponse)
    assert response.query == "quicksort"
    assert response.ranker == "bm25"
    assert response.query_type == "one_word"
    assert response.total_candidates == 2
    assert response.latency_ms >= 0
    assert {r.doc_id for r in response.results} == {"3", "8"}
    for r in response.results:
        assert r.title
        assert r.url
        assert isinstance(r.score, float)
        assert isinstance(r.snippet, str) and r.snippet


def test_search_limit_is_respected(sample_engine):
    response = sample_engine.search("algorithm", ranker="tfidf", limit=1)
    assert len(response.results) == 1


def test_search_unknown_ranker_raises(sample_engine):
    with pytest.raises(ValueError):
        sample_engine.search("quicksort", ranker="not_a_real_ranker")


def test_search_snippet_is_nonempty_for_every_result(sample_engine):
    response = sample_engine.search("machine learning", ranker="bm25", limit=10)
    assert response.results  # sanity: query actually matches something
    for r in response.results:
        assert len(r.snippet) > 0


def test_cache_hit_returns_identical_object(sample_engine):
    first = sample_engine.search("recursion", ranker="bm25", limit=3)
    second = sample_engine.search("recursion", ranker="bm25", limit=3)
    assert first is second
    info = sample_engine.cache_info()
    assert info is not None
    assert info.hits >= 1


def test_cache_miss_on_different_args(sample_engine):
    sample_engine.search("recursion", ranker="bm25", limit=3)
    before = sample_engine.cache_info().misses
    sample_engine.search("recursion", ranker="tfidf", limit=3)  # different ranker
    after = sample_engine.cache_info().misses
    assert after == before + 1


def test_cache_can_be_disabled(sample_index, sample_corpus):
    engine = SearchEngine(sample_index, sample_corpus, cache_size=0)
    assert engine.cache_info() is None
    response = engine.search("recursion")
    assert response.results  # still works without caching


def test_snippet_fallback_when_no_term_matches(sample_engine):
    text = "This document text does not contain any of the query terms at all here."
    snippet = sample_engine._make_snippet(text, ["nonexistentterm"])
    assert snippet.startswith("This document text")

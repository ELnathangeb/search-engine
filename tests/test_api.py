"""API tests use the fixture corpus, not the real index files, so they run
hermetically regardless of whether `scripts/build_index.py` has been run."""

import pytest
from fastapi.testclient import TestClient

from search_engine import api as api_module


@pytest.fixture
def client(sample_engine):
    with TestClient(api_module.app) as test_client:
        api_module._state["engine"] = sample_engine
        api_module._state["load_error"] = None
        yield test_client


def test_frontend_serves_html(client):
    resp = client.get("/app")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "fetch(`/search" in resp.text  # calls the real /search endpoint, not separate logic
    assert "Search" in resp.text


def test_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "endpoints" in resp.json()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["index_loaded"] is True
    assert body["documents"] == 8


def test_stats(client):
    resp = client.get("/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert body["num_documents"] == 8
    assert body["vocabulary_size"] > 0
    assert body["average_document_length"] > 0


def test_search_one_word(client):
    resp = client.get("/search", params={"q": "quicksort", "ranker": "bm25"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query_type"] == "one_word"
    doc_ids = {r["doc_id"] for r in body["results"]}
    assert doc_ids == {"3", "8"}
    assert "latency_ms" in body


def test_search_free_text_tfidf(client):
    resp = client.get("/search", params={"q": "quicksort database", "ranker": "tfidf"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ranker"] == "tfidf"
    assert body["query_type"] == "free_text"
    assert len(body["results"]) == 3


def test_search_phrase(client):
    resp = client.get("/search", params={"q": '"turing machine"'})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query_type"] == "phrase"
    assert [r["doc_id"] for r in body["results"]] == ["5"]


def test_search_invalid_ranker(client):
    resp = client.get("/search", params={"q": "quicksort", "ranker": "not_a_ranker"})
    assert resp.status_code == 400


def test_search_result_has_expected_fields(client):
    resp = client.get("/search", params={"q": "graph"})
    result = resp.json()["results"][0]
    for field in ("doc_id", "title", "url", "score", "snippet"):
        assert field in result

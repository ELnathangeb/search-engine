"""Tests for the local relevance-judgment tool's API (scripts/judge_relevance.py).

`scripts/` isn't a package, so the module is loaded directly from its file
path, same approach as tests/test_evaluate_rankers.py.
"""

import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "judge_relevance.py"
_spec = importlib.util.spec_from_file_location("judge_relevance", SCRIPT_PATH)
judge_relevance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(judge_relevance)


@pytest.fixture
def temp_queries_file(tmp_path, monkeypatch):
    data = [
        {
            "query": "quicksort",
            "candidates": [
                {"doc_id": "1", "title": "T1", "url": "http://x/1", "snippet": "s1", "relevant": None},
                {"doc_id": "2", "title": "T2", "url": "http://x/2", "snippet": "s2", "relevant": None},
            ],
        },
        {
            "query": "recursion",
            "candidates": [
                {"doc_id": "3", "title": "T3", "url": "http://x/3", "snippet": "s3", "relevant": None},
            ],
        },
    ]
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(judge_relevance, "QUERIES_PATH", path)
    return path


@pytest.fixture
def client():
    return TestClient(judge_relevance.app)


def test_next_returns_first_unjudged(client, temp_queries_file):
    resp = client.get("/api/next")
    body = resp.json()
    assert body["done"] is False
    assert body["doc_id"] == "1"
    assert body["query"] == "quicksort"
    assert body["judged"] == 0
    assert body["total"] == 3


def test_judge_persists_and_advances(client, temp_queries_file):
    resp = client.post("/api/judge", json={"query_index": 0, "doc_id": "1", "relevant": True})
    body = resp.json()
    assert body["doc_id"] == "2"  # advanced to next unjudged candidate
    assert body["judged"] == 1

    saved = json.loads(temp_queries_file.read_text())
    assert saved[0]["candidates"][0]["relevant"] is True
    assert saved[0]["candidates"][1]["relevant"] is None  # untouched


def test_undo_reverts_judgment(client, temp_queries_file):
    client.post("/api/judge", json={"query_index": 0, "doc_id": "1", "relevant": False})
    resp = client.post("/api/undo", json={"query_index": 0, "doc_id": "1"})
    body = resp.json()
    assert body["doc_id"] == "1"  # back to the undone candidate
    assert body["judged"] == 0

    saved = json.loads(temp_queries_file.read_text())
    assert saved[0]["candidates"][0]["relevant"] is None


def test_done_when_all_judged(client, temp_queries_file):
    for query_index, doc_id in [(0, "1"), (0, "2"), (1, "3")]:
        client.post("/api/judge", json={"query_index": query_index, "doc_id": doc_id, "relevant": True})

    resp = client.get("/api/next")
    body = resp.json()
    assert body["done"] is True
    assert body["judged"] == 3
    assert body["total"] == 3


def test_judge_unknown_doc_id_errors(client, temp_queries_file):
    resp = client.post("/api/judge", json={"query_index": 0, "doc_id": "nonexistent", "relevant": True})
    assert resp.status_code == 400


def test_index_page_serves_html(client, temp_queries_file):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Relevant" in resp.text

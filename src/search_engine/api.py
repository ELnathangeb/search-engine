"""FastAPI REST API for the search engine.

    uvicorn search_engine.api:app --reload

Endpoints: GET /, /health, /stats, /search. Interactive docs at /docs.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from search_engine.engine import RANKERS, SearchEngine

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
INDEX_PATH = REPO_ROOT / "data" / "processed" / "index.pkl"
CORPUS_PATH = REPO_ROOT / "data" / "processed" / "corpus.jsonl"

_state = {"engine": None, "load_error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _state["engine"] = SearchEngine.load(INDEX_PATH, CORPUS_PATH)
    except Exception as exc:  # index/corpus not built yet, or corrupted
        _state["engine"] = None
        _state["load_error"] = str(exc)
    yield
    _state["engine"] = None


app = FastAPI(
    title="Search Engine API",
    description="A from-scratch full-text search engine over a Stack Exchange corpus.",
    version="0.1.0",
    lifespan=lifespan,
)


def get_engine() -> SearchEngine:
    engine = _state["engine"]
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail=f"Search index not loaded: {_state['load_error']}. "
            "Run `python scripts/build_index.py` first.",
        )
    return engine


class SearchResultModel(BaseModel):
    model_config = {"from_attributes": True}

    doc_id: str
    title: str
    url: str
    score: float
    snippet: str


class SearchResponseModel(BaseModel):
    model_config = {"from_attributes": True}

    query: str
    ranker: str
    query_type: str
    total_candidates: int
    latency_ms: float
    results: List[SearchResultModel]


class StatsResponseModel(BaseModel):
    num_documents: int
    vocabulary_size: int
    total_tokens: int
    average_document_length: float
    most_frequent_terms: List[Tuple[str, int]]


class HealthResponseModel(BaseModel):
    status: str
    index_loaded: bool
    documents: Optional[int] = None
    detail: Optional[str] = None


@app.get("/", tags=["meta"])
def root():
    return {
        "name": "Search Engine API",
        "description": "A from-scratch full-text search engine over a Stack Exchange corpus.",
        "endpoints": ["/health", "/stats", "/search", "/docs"],
    }


@app.get("/health", response_model=HealthResponseModel, tags=["meta"])
def health():
    engine = _state["engine"]
    if engine is None:
        return HealthResponseModel(status="unhealthy", index_loaded=False, detail=_state["load_error"])
    return HealthResponseModel(status="ok", index_loaded=True, documents=engine.index.doc_count)


@app.get("/stats", response_model=StatsResponseModel, tags=["meta"])
def stats():
    engine = get_engine()
    return engine.stats.as_dict()


@app.get("/search", response_model=SearchResponseModel, tags=["search"])
def search(
    q: str = Query(..., min_length=1, description="Search query; wrap in quotes for a phrase query"),
    ranker: str = Query("bm25", description="Ranking algorithm: 'tfidf' or 'bm25'"),
    limit: int = Query(10, ge=1, le=50, description="Max results to return"),
):
    if ranker not in RANKERS:
        raise HTTPException(status_code=400, detail=f"ranker must be one of {RANKERS}")
    engine = get_engine()
    response = engine.search(q, ranker=ranker, limit=limit)
    return response

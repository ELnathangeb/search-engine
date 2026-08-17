"""FastAPI REST API for the search engine.

    uvicorn search_engine.api:app --reload

Endpoints: GET /, /health, /stats, /search. Interactive docs at /docs.
A minimal search frontend (search bar, ranker choice, ranked results) is
served at GET /app -- it calls this same /search endpoint via `fetch`
(same-origin, no separate server or search logic of its own).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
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
        "endpoints": ["/health", "/stats", "/search", "/app", "/docs"],
    }


@app.get("/app", response_class=HTMLResponse, tags=["meta"])
def frontend() -> str:
    return SEARCH_UI_HTML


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


SEARCH_UI_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Search</title>
<style>
  :root { color-scheme: light dark; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    max-width: 720px; margin: 40px auto; padding: 0 20px;
    color: #1a1a1a; background: #fafafa;
  }
  @media (prefers-color-scheme: dark) {
    body { color: #eee; background: #181818; }
    .card { background: #242424 !important; border-color: #383838 !important; }
    .snippet { background: #1c1c1c !important; }
    input[type=text] { background: #242424 !important; color: #eee !important; border-color: #444 !important; }
    .muted { color: #999 !important; }
  }
  h1 { font-size: 22px; margin-bottom: 20px; }
  .search-row { display: flex; gap: 8px; margin-bottom: 8px; }
  input[type=text] {
    flex: 1; padding: 12px 14px; font-size: 16px; border-radius: 8px;
    border: 1px solid #ccc; background: #fff; color: #1a1a1a;
  }
  select {
    padding: 12px 10px; font-size: 14px; border-radius: 8px; border: 1px solid #ccc;
  }
  button#search-btn {
    padding: 12px 20px; font-size: 15px; font-weight: 600; border-radius: 8px;
    border: none; background: #4a7dff; color: white; cursor: pointer;
  }
  button#search-btn:active { transform: scale(0.98); }
  .meta { font-size: 13px; color: #777; margin-bottom: 20px; }
  .card {
    background: #fff; border: 1px solid #e2e2e2; border-radius: 10px;
    padding: 16px 20px; margin-bottom: 14px;
  }
  .card-top { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
  .title { font-size: 17px; font-weight: 600; }
  .title a { color: inherit; text-decoration: none; }
  .title a:hover { text-decoration: underline; }
  .score { font-size: 13px; color: #888; white-space: nowrap; }
  .snippet { background: #f2f2f2; border-radius: 6px; padding: 10px 12px; font-size: 14px; line-height: 1.5; margin: 10px 0; }
  .url { font-size: 12px; color: #888; word-break: break-all; }
  .muted { color: #777; font-size: 14px; }
  #status { margin: 10px 0; font-size: 14px; }
  #status.error { color: #d64545; }
</style>
</head>
<body>

<h1>Search Engine</h1>

<div class="search-row">
  <input type="text" id="q" placeholder='Try: quicksort, "turing machine", machine learning' autofocus>
  <select id="ranker">
    <option value="bm25" selected>BM25</option>
    <option value="tfidf">TF-IDF</option>
  </select>
  <button id="search-btn">Search</button>
</div>

<div id="status"></div>
<div id="results"></div>

<script>
function esc(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

async function runSearch() {
  const q = document.getElementById('q').value.trim();
  const ranker = document.getElementById('ranker').value;
  const statusEl = document.getElementById('status');
  const resultsEl = document.getElementById('results');

  if (!q) {
    statusEl.textContent = '';
    resultsEl.innerHTML = '';
    return;
  }

  statusEl.className = '';
  statusEl.textContent = 'Searching...';
  resultsEl.innerHTML = '';

  let res;
  try {
    res = await fetch(`/search?q=${encodeURIComponent(q)}&ranker=${ranker}&limit=10`);
  } catch (err) {
    statusEl.className = 'error';
    statusEl.textContent = 'Request failed: ' + err;
    return;
  }

  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    statusEl.className = 'error';
    statusEl.textContent = `Error ${res.status}: ${body.detail || res.statusText}`;
    return;
  }

  const data = await res.json();
  statusEl.className = '';
  statusEl.textContent =
    `${data.total_candidates} candidate${data.total_candidates === 1 ? '' : 's'} ` +
    `(${data.query_type.replace('_', '-')} query) -- ${data.results.length} shown -- ` +
    `${data.latency_ms} ms [${data.ranker.toUpperCase()}]`;

  if (data.results.length === 0) {
    resultsEl.innerHTML = '<p class="muted">No results.</p>';
    return;
  }

  resultsEl.innerHTML = data.results.map(r => `
    <div class="card">
      <div class="card-top">
        <div class="title"><a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title)}</a></div>
        <div class="score">score ${r.score}</div>
      </div>
      <div class="snippet">${esc(r.snippet)}</div>
      <div class="url">${esc(r.url)}</div>
    </div>
  `).join('');
}

document.getElementById('search-btn').onclick = runSearch;
document.getElementById('q').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') runSearch();
});
</script>
</body>
</html>
"""

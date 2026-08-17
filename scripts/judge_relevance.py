#!/usr/bin/env python
"""Local relevance-judgment UI for data/evaluation/queries.json.

    python scripts/judge_relevance.py

Opens http://127.0.0.1:8500 in your browser: one candidate document at a
time (query, title, snippet, URL), with Relevant / Not Relevant buttons
(and Y/N or Left/Right arrow key shortcuts, plus Undo).

Every click writes straight to data/evaluation/queries.json -- there is no
in-memory judging session to lose. Stop anytime (Ctrl+C or close the tab)
and resume later by re-running this script; it always resumes at the first
unjudged candidate on disk.

This is a local-only tool (127.0.0.1) with no auth -- do not expose it on a
shared network.
"""

from __future__ import annotations

import webbrowser
from pathlib import Path
from threading import Timer
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from search_engine.storage import load_json, save_json

REPO_ROOT = Path(__file__).resolve().parent.parent
QUERIES_PATH = REPO_ROOT / "data" / "evaluation" / "queries.json"
HOST, PORT = "127.0.0.1", 8500

app = FastAPI(title="Relevance Judgment Tool")


class JudgmentPayload(BaseModel):
    query_index: int
    doc_id: str
    relevant: bool


class UndoPayload(BaseModel):
    query_index: int
    doc_id: str


def _load() -> List[Dict[str, Any]]:
    if not QUERIES_PATH.exists():
        raise HTTPException(
            404,
            "data/evaluation/queries.json not found -- run "
            "`python scripts/evaluate_rankers.py` first to generate it.",
        )
    return load_json(QUERIES_PATH)


def _status(data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Find the first unjudged candidate (resumable, stateless: always
    re-scans the file from disk) and report overall progress."""
    total = sum(len(e["candidates"]) for e in data)
    judged = sum(1 for e in data for c in e["candidates"] if c["relevant"] is not None)

    for qi, entry in enumerate(data):
        for candidate in entry["candidates"]:
            if candidate["relevant"] is None:
                return {
                    "done": False,
                    "query_index": qi,
                    "query_number": qi + 1,
                    "total_queries": len(data),
                    "query": entry["query"],
                    "doc_id": candidate["doc_id"],
                    "title": candidate["title"],
                    "url": candidate["url"],
                    "snippet": candidate["snippet"],
                    "judged": judged,
                    "total": total,
                }
    return {"done": True, "judged": judged, "total": total}


def _find_candidate(data: List[Dict[str, Any]], query_index: int, doc_id: str) -> Dict[str, Any]:
    if query_index < 0 or query_index >= len(data):
        raise HTTPException(400, "invalid query_index")
    for candidate in data[query_index]["candidates"]:
        if candidate["doc_id"] == doc_id:
            return candidate
    raise HTTPException(400, "doc_id not found for that query")


@app.get("/api/next")
def api_next() -> Dict[str, Any]:
    return _status(_load())


@app.post("/api/judge")
def api_judge(payload: JudgmentPayload) -> Dict[str, Any]:
    data = _load()
    candidate = _find_candidate(data, payload.query_index, payload.doc_id)
    candidate["relevant"] = payload.relevant
    save_json(data, QUERIES_PATH)
    return _status(data)


@app.post("/api/undo")
def api_undo(payload: UndoPayload) -> Dict[str, Any]:
    data = _load()
    candidate = _find_candidate(data, payload.query_index, payload.doc_id)
    candidate["relevant"] = None
    save_json(data, QUERIES_PATH)
    return _status(data)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


HTML_PAGE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Relevance Judgment</title>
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
    .muted { color: #999 !important; }
  }
  #progress { font-size: 14px; color: #666; margin-bottom: 4px; }
  #bar-outer { background: #ddd; border-radius: 6px; height: 8px; overflow: hidden; margin-bottom: 24px; }
  #bar-inner { background: #4a7dff; height: 100%; width: 0%; transition: width .2s; }
  .query-label { font-size: 13px; text-transform: uppercase; letter-spacing: .04em; color: #888; margin-bottom: 4px; }
  .query-text { font-size: 22px; font-weight: 600; margin-bottom: 24px; }
  .card {
    background: #fff; border: 1px solid #e2e2e2; border-radius: 10px;
    padding: 20px 24px; margin-bottom: 20px;
  }
  .title { font-size: 18px; font-weight: 600; margin-bottom: 8px; }
  .title a { color: inherit; text-decoration: none; }
  .title a:hover { text-decoration: underline; }
  .snippet { background: #f2f2f2; border-radius: 6px; padding: 12px 14px; font-size: 14px; line-height: 1.5; margin-bottom: 12px; }
  .url { font-size: 12px; color: #888; word-break: break-all; }
  .buttons { display: flex; gap: 12px; margin-top: 24px; }
  button {
    flex: 1; padding: 16px; font-size: 16px; font-weight: 600; border-radius: 8px;
    border: none; cursor: pointer; transition: transform .05s;
  }
  button:active { transform: scale(0.97); }
  #btn-relevant { background: #1f9d55; color: white; }
  #btn-not-relevant { background: #d64545; color: white; }
  #btn-undo { flex: 0 0 auto; background: #888; color: white; padding: 16px 20px; }
  #btn-undo:disabled { opacity: 0.35; cursor: default; }
  .muted { color: #777; font-size: 13px; margin-top: 10px; }
  #done-screen { text-align: center; padding: 60px 0; }
  #done-screen h1 { font-size: 28px; }
  code { background: #eee; padding: 2px 6px; border-radius: 4px; }
</style>
</head>
<body>

<div id="progress"></div>
<div id="bar-outer"><div id="bar-inner"></div></div>

<div id="content"></div>

<script>
let current = null;
let lastJudged = null;

function esc(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

function render(data) {
  const progressEl = document.getElementById('progress');
  const barEl = document.getElementById('bar-inner');
  const contentEl = document.getElementById('content');

  progressEl.textContent = `${data.judged} / ${data.total} candidates judged`;
  barEl.style.width = data.total ? (100 * data.judged / data.total) + '%' : '0%';

  if (data.done) {
    contentEl.innerHTML = `
      <div id="done-screen">
        <h1>All done</h1>
        <p>${data.judged} / ${data.total} candidates judged.</p>
        <p class="muted">Run <code>python scripts/evaluate_rankers.py</code> to compute
        Precision@5 / Precision@10 for TF-IDF vs BM25 from these judgments.</p>
      </div>`;
    current = null;
    return;
  }

  current = { query_index: data.query_index, doc_id: data.doc_id };

  contentEl.innerHTML = `
    <div class="query-label">Query ${data.query_number} of ${data.total_queries}</div>
    <div class="query-text">${esc(data.query)}</div>
    <div class="card">
      <div class="title"><a href="${esc(data.url)}" target="_blank" rel="noopener">${esc(data.title)}</a></div>
      <div class="snippet">${esc(data.snippet)}</div>
      <div class="url">${esc(data.url)}</div>
    </div>
    <div class="buttons">
      <button id="btn-not-relevant">✗ Not Relevant <span style="opacity:.6">(N / ←)</span></button>
      <button id="btn-relevant">✓ Relevant <span style="opacity:.6">(Y / →)</span></button>
      <button id="btn-undo" ${lastJudged ? '' : 'disabled'}>↺ Undo</button>
    </div>
    <div class="muted">Is this document a good result for the query above? Judge based on the
    title, snippet, and (if needed) the linked page.</div>
  `;

  document.getElementById('btn-relevant').onclick = () => judge(true);
  document.getElementById('btn-not-relevant').onclick = () => judge(false);
  document.getElementById('btn-undo').onclick = undo;
}

async function loadNext() {
  const res = await fetch('/api/next');
  render(await res.json());
}

async function judge(relevant) {
  if (!current) return;
  const body = { ...current, relevant };
  lastJudged = { ...current };
  const res = await fetch('/api/judge', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
  });
  render(await res.json());
}

async function undo() {
  if (!lastJudged) return;
  const res = await fetch('/api/undo', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(lastJudged)
  });
  lastJudged = null;
  render(await res.json());
}

document.addEventListener('keydown', (e) => {
  if (!current) return;
  if (e.key === 'y' || e.key === 'Y' || e.key === 'ArrowRight') judge(true);
  else if (e.key === 'n' || e.key === 'N' || e.key === 'ArrowLeft') judge(false);
  else if (e.key === 'u' || e.key === 'U' || e.key === 'Backspace') undo();
});

loadNext();
</script>
</body>
</html>
"""


def main() -> None:
    if not QUERIES_PATH.exists():
        print(
            "data/evaluation/queries.json not found. Run "
            "`python scripts/evaluate_rankers.py` first to generate the "
            "judgment template, then re-run this script."
        )
        return

    url = f"http://{HOST}:{PORT}"
    print(f"Relevance judgment tool running at {url}")
    print("Each click saves immediately to data/evaluation/queries.json.")
    print("Press Ctrl+C here to stop; progress is never lost.")
    Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()

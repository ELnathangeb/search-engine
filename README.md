# Search Engine

A full-text search engine built from scratch in Python: a positional inverted
index, one-word / free-text / phrase queries, TF-IDF and BM25 ranking,
sequential and parallel (multiprocessing) index construction, a ranking
evaluation harness, and a FastAPI REST API — over a self-collected corpus of
2,000 real Stack Exchange questions.

No Elasticsearch, Whoosh, Solr, or other external search engine is used
anywhere. The index, tokenizer, and both ranking algorithms are implemented
directly on top of Python's standard library (plus `nltk` for Porter
stemming, `requests`/`beautifulsoup4` for corpus collection, and
`fastapi`/`uvicorn` for the API).

Conceptually grounded in Arden Dertat's "How to Implement a Search Engine"
series ([part 1][p1], [part 2][p2], [part 3][p3]), but built independently:
different corpus, different project structure, added phrase queries with
positional verification, added BM25 alongside TF-IDF, added parallel
indexing with a benchmark, added a pluggable ranking interface, an
evaluation harness with pooled human relevance judgments, a REST API, and a
test suite.

[p1]: https://www.ardendertat.com/2011/05/30/how-to-implement-a-search-engine-part-1-create-index/
[p2]: https://www.ardendertat.com/2011/05/31/how-to-implement-a-search-engine-part-2-query-index/
[p3]: https://www.ardendertat.com/2011/07/17/how-to-implement-a-search-engine-part-3-ranking-tf-idf/

## Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline: build once"]
        SE["Stack Exchange API<br/>(cs.stackexchange.com)"] -->|collect_corpus.py| RAW["data/raw/questions_raw.jsonl"]
        RAW --> CLEAN["clean, dedupe,<br/>strip HTML"]
        CLEAN --> CORPUS["data/processed/corpus.jsonl<br/>{id, title, text, url}"]
        CORPUS -->|build_index.py| PRE["TextPreprocessor<br/>(shared by docs + queries)"]
        PRE --> SEQ["sequential build_index()"]
        PRE --> PAR["parallel build_index_parallel()<br/>shard -> workers -> merge"]
        SEQ --> IDX["data/processed/index.pkl<br/>positional inverted index"]
        PAR --> IDX
    end

    subgraph Online["Online: per request"]
        Q["raw query string"] --> QP["QueryProcessor<br/>(same TextPreprocessor)"]
        IDX --> QP
        QP -->|one-word| C1["term lookup"]
        QP -->|free-text| C2["OR over terms"]
        QP -->|phrase query| C3["positional consecutive-match"]
        C1 --> CAND["candidate doc ids"]
        C2 --> CAND
        C3 --> CAND
        CAND --> RANK["TfidfRanker or Bm25Ranker"]
        CORPUS --> SNIP["snippet + metadata lookup"]
        RANK --> SNIP
        SNIP --> RESP["SearchResponse (JSON)"]
    end

    RESP --> API["FastAPI: GET /search"]
```

## Corpus

**Source: the [Stack Exchange API](https://api.stackexchange.com/docs)**,
`cs.stackexchange.com` (Computer Science Q&A) — public, documented, no
authentication required.

The spec's preferred source was Berkeley course descriptions. Investigation
found that Berkeley's public catalog (`undergraduate.catalog.berkeley.edu`)
runs on Coursedog, a JavaScript single-page app with no documented public
API — collecting it would mean reverse-engineering an internal endpoint not
meant for external use, which is exactly the "brittle scraping" this project
was told to avoid. The Stack Exchange API, by contrast, is stable, versioned
(`/2.3`), and explicitly public. `cs.stackexchange.com` was chosen over the
much larger `stackoverflow.com` because its content is topically coherent
CS material, which makes writing honest relevance judgments for evaluation
(below) realistic rather than arbitrary.

**Document definition** (`scripts/collect_corpus.py`), applied identically
to every document:
```
text = title + "\n\n" + question body + ("\n\n" + answer body, if included)
```
The included answer is the **accepted answer** when the question has one,
otherwise the **highest-scored answer**, otherwise no answer text is
appended. All HTML is stripped (`BeautifulSoup`), whitespace is normalized,
and documents missing required fields or exactly duplicating another
document's content are dropped.

**API etiquette**: requests are batched (up to 100 ids per call via
`;`-separated ids, e.g. fetching accepted-answer bodies), the API's
`backoff` field is honored (sleep before the next request), paging stops as
soon as `has_more` is false, and collection aborts early — keeping whatever
was already gathered — if `quota_remaining` drops below a safety margin.

**Collected corpus** (this run, top-voted questions):

| Metric | Value |
|---|---|
| Documents | 2,000 |
| Vocabulary size (post-stemming) | 11,295 |
| Total tokens | 344,166 |
| Average document length | 172.08 tokens |

Top terms include a mix of real CS vocabulary (`problem`, `algorithm`,
`use`, `time`, `comput`, `function`) and single-letter tokens (`n`, `x`,
`b`, `p`, `c`, `k`) — the latter is a genuine, unmassaged characteristic of
this corpus: cs.stackexchange.com questions are full of mathematical
variable names (`O(n log n)`, `x_1`, ...) which are legitimate alphanumeric
tokens under the tokenizer's rules. See [Limitations](#limitations).

Regenerate with:
```bash
python scripts/collect_corpus.py --site cs.stackexchange --target 2000
```

## Preprocessing

`search_engine.preprocessing.TextPreprocessor` is the single code path used
for **both** documents and queries — using two different pipelines is a
common source of subtle retrieval bugs (a stemmed doc term that never
matches an unstemmed query term).

```
lowercase -> alphanumeric tokenize (regex [a-z0-9]+) -> stopword removal -> Porter stem
```

- Stopwords: a static, hardcoded 179-word English list (`stopwords.py`) —
  NLTK's classic set, reproduced directly in-repo so tests and indexing
  never need a network call or `nltk.download()`.
- Stemming: `nltk.stem.porter.PorterStemmer`, a pure algorithm with no data
  download required.
- The processed token list's **index is used directly as the position** for
  positional postings — `process(text)[i]` is at position `i`. This means
  positions are counted over the content-word stream (after stopword
  removal), consistently for both documents and queries, which is what
  makes phrase queries work correctly.

```python
>>> TextPreprocessor().process("Machine Learning is a subfield of AI, running quickly!")
['machin', 'learn', 'subfield', 'ai', 'run', 'quickli']
```

## Positional inverted index

`search_engine.index.InvertedIndex`:

```
postings: term -> { doc_id -> [position1, position2, ...] }
doc_lengths: doc_id -> token count
```

Supports term lookup (`contains_term`), term frequency (`term_frequency`),
document frequency (`document_frequency`), positional postings
(`postings_for`), document lengths (`doc_length`), and total document count
(`doc_count`), plus corpus-wide stats (`stats()`: vocabulary size, total
tokens, average document length, most frequent terms).

Persisted with `pickle` to `data/processed/index.pkl` so the API doesn't
rebuild it on every startup; document metadata (title/url/text) stays in
`data/processed/corpus.jsonl` and is loaded separately, so the index file
doesn't duplicate document text.

## Query types

All three types share one `QueryProcessor` (`search_engine/query.py`):

| Type | Example | Retrieval |
|---|---|---|
| One-word | `recursion` | docs containing that term |
| Free-text | `machine learning systems` | union (OR) of docs containing any term; ranking rewards docs matching more terms |
| Phrase | `"machine learning"` | docs where the terms occur **consecutively and in order**, verified via positional postings |

Phrase matching is genuinely positional, not substring search: for query
terms `[t0, t1, ..., tn]`, a document matches if there is some position `p`
where `t0` occurs at `p`, `t1` occurs at `p+1`, ..., `tn` occurs at `p+n`.
`tests/test_query.py::test_phrase_query_rejects_non_consecutive_occurrence`
demonstrates this directly: a document containing both query terms, but not
adjacently, matches the free-text query but is correctly rejected by the
phrase query.

## Ranking

Both rankers implement `score(query_terms, candidate_doc_ids) -> List[(doc_id, score)]`
against the same `InvertedIndex`, so they're independently testable and
swappable:
```python
engine.search(query, ranker="tfidf")
engine.search(query, ranker="bm25")
```

**TF-IDF + cosine similarity** (`ranking/tfidf.py`), implemented from
scratch over a sparse dict-based vector-space model:
```
idf(t)      = ln(N / df(t))
tf_idf(t,d) = tf(t,d) * idf(t)
score(q,d)  = (query_vector . doc_vector) / (||query_vector|| * ||doc_vector||)
```
Document vector norms are precomputed once per index over each document's
**full** term set (not just the query terms), so cosine similarity is
mathematically correct rather than an approximation.

**BM25** (`ranking/bm25.py`), implemented from scratch:
```
idf(t)     = ln( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )
score(q,d) = sum over t in q of idf(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1 - b + b*|d|/avgdl))
```
Defaults `k1=1.5`, `b=0.75`. `k1` controls term-frequency saturation, `b`
controls document-length normalization strength.

Both are pure Python/stdlib — no ranking library is used.

## Sequential vs. parallel indexing

```
Corpus -> split into shards -> worker 1..N build partial indexes -> merge -> final index
```

`search_engine.parallel_index.build_index_parallel` shards the document
list into `N` contiguous chunks and runs `multiprocessing.Pool` over them;
each worker calls the **exact same** `build_index` function the sequential
path uses, so results are logically equivalent by construction, not by
coincidence. `tests/test_parallel_index.py` asserts the parallel and
sequential postings/doc_lengths dicts are byte-for-byte equal on the fixture
corpus, and the same check was run manually against the full 2,000-document
corpus during verification (see below).

```bash
python scripts/build_index.py                     # sequential
python scripts/build_index.py --parallel --workers 4
```

## Indexing benchmark

Measured on this machine (`python scripts/benchmark_indexing.py`), 2,000
documents, 8 CPUs available:

| Mode | Time | Speedup |
|---|---|---|
| Sequential | 4.92 s | 1.00x |
| Parallel (2 workers) | 2.98 s | 1.65x |
| Parallel (4 workers) | 1.66 s | 2.96x |
| Parallel (7 workers) | 1.86 s | 2.64x |

These are real measurements, not projected numbers. Note that speedup does
**not** keep climbing monotonically with worker count: 7 workers is slower
than 4 on this corpus size, because process-spawn and IPC overhead starts
to outweigh the benefit once each shard's work is small relative to
`multiprocessing.Pool`'s fixed costs. This is an honest characteristic of
process-based parallelism at this data scale, not a bug — see
[Limitations](#limitations).

## Ranking evaluation

`scripts/evaluate_rankers.py` computes Precision@5 and Precision@10 for
TF-IDF vs. BM25 over ~20 representative queries
(`data/evaluation/queries.json`), spanning all three query types.

**Relevance judgments are made by a human, not generated by this script or
an LLM.** The workflow:

1. Running the script with no existing judgment file generates one: for
   each query, it pools the top-10 results from *both* rankers (so whatever
   either ranker might place in its top 10 gets judged), deduplicates, and
   writes each candidate with `"relevant": null`.
2. A person judges each candidate `true`/`false` based on its
   title/snippet/url. Either edit `data/evaluation/queries.json` directly,
   or use the local judging UI (below) — same file, easier workflow.
3. Re-running `evaluate_rankers.py` computes P@5/P@10 for both rankers from
   those labels. Any query with an unjudged (`null`) candidate in a
   ranker's top-k is excluded from that ranker's table and reported as
   pending — the script never fabricates a label or a score.

### Local judging UI

```bash
python scripts/judge_relevance.py
```
Opens `http://127.0.0.1:8500` (local only, no auth) and walks through the
259 pooled candidates one at a time: query, title (linked), snippet, and
URL, with **Relevant** / **Not Relevant** buttons (`Y`/`N` or `←`/`→` also
work) and an **Undo** button. Every click writes straight to
`data/evaluation/queries.json` immediately — there's no in-memory session
to lose, so it's safe to stop anytime (`Ctrl+C` or close the tab) and
resume later by re-running the script; it always picks up at the first
unjudged candidate on disk.

### Results

All 259 pooled candidates across the 20 queries have been judged (142
marked relevant, 117 not relevant) using the local judging UI above. These
are real, human-judged Precision@5 / Precision@10 numbers from
`python scripts/evaluate_rankers.py` — not projected or invented:

| Ranker | P@5 | P@10 | Queries scored |
|---|---|---|---|
| TF-IDF | 0.570 | 0.570 | 20 / 20 |
| BM25 | 0.600 | 0.550 | 20 / 20 |

BM25 has a higher P@5 (0.600 vs. 0.570) — its term-frequency saturation and
document-length normalization push the most on-topic short answers to the
very top more often. TF-IDF holds its precision steadier from top-5 to
top-10 (flat at 0.570) while BM25's drops slightly (0.600 to 0.550),
suggesting BM25's ranking advantage here is concentrated in the highest
few results rather than sustained across the full top-10. With 20 queries
this is a real but small-sample comparison — see
[Limitations](#limitations).

Raw per-ranker numbers are also saved to `data/evaluation/results.json`
alongside the [query latency benchmark](#query-latency-benchmark).

To re-judge or judge a freshly regenerated template:
```bash
python scripts/judge_relevance.py    # judge them (UI above)
python scripts/evaluate_rankers.py   # then compute the real P@5/P@10 table
```

## Search result structure

```json
{
  "query": "distributed systems",
  "ranker": "bm25",
  "query_type": "free_text",
  "total_candidates": 375,
  "latency_ms": 1.28,
  "results": [
    {
      "doc_id": "71473",
      "title": "What does being Turing complete mean?",
      "url": "https://cs.stackexchange.com/questions/71473/...",
      "score": 0.7261,
      "snippet": "... What does being Turing complete mean? I see that most definitions ..."
    }
  ]
}
```
Snippets are generated by finding the first word in the document whose
stemmed form matches a query term and returning a window of surrounding
words (falling back to the document's opening words if no term matches
verbatim, e.g. very short documents).

## API

```bash
uvicorn search_engine.api:app --reload
```

| Endpoint | Description |
|---|---|
| `GET /` | API metadata and endpoint list |
| `GET /health` | `{"status": "ok", "index_loaded": true, "documents": 2000}` |
| `GET /stats` | document count, vocabulary size, total tokens, avg doc length, top terms |
| `GET /search?q=...&ranker=bm25&limit=10` | search; `q` supports `"phrase"` quoting |
| `GET /app` | minimal browser search UI (below) |

Interactive docs (Swagger UI) at `/docs`.

### Web frontend

`GET /app` serves a single search bar + ranker dropdown + results list. It
is a plain HTML/JS page with **no separate search logic** — clicking
"Search" just calls the same `GET /search` endpoint above via `fetch()`
(same-origin, served by this same FastAPI app), and renders whatever JSON
comes back: title (linked to the source URL), snippet, score, and a
candidate-count/latency/ranker summary line. Open it at
`http://127.0.0.1:8000/app` once `uvicorn` is running.

```bash
curl "http://127.0.0.1:8000/search?q=recursion&ranker=bm25&limit=3"
curl 'http://127.0.0.1:8000/search?q=%22turing+machine%22&ranker=tfidf'
curl "http://127.0.0.1:8000/stats"
```

Every `/search` response includes `latency_ms`, measured server-side around
query processing + ranking + snippet generation (excludes HTTP/serialization
overhead). An optional in-process LRU cache (`functools.lru_cache`,
`SearchEngine(..., cache_size=256)`, default on) short-circuits repeated
`(query, ranker, limit)` lookups; disable with `cache_size=0`.

### Query latency benchmark

`scripts/evaluate_rankers.py` also measures average query latency over the
same 20-query set (3 cold passes each, cache disabled so every measurement
is a genuine fresh lookup) — independent of relevance judgments, so this
part runs and reports real numbers regardless of whether the evaluation
labels below are filled in yet. Measured on this machine:

| Ranker | Avg | Min | Max |
|---|---|---|---|
| TF-IDF | 2.16 ms | 0.88 ms | 5.11 ms |
| BM25 | 2.82 ms | 1.03 ms | 7.42 ms |

BM25 is consistently a bit slower than TF-IDF here because BM25's score
computation runs its own per-term formula (with document-length
normalization) at query time, whereas TF-IDF's most expensive step (document
vector norms) is precomputed once when the ranker is constructed, not per
query.

## Local setup

Requires Python 3.9+.

```bash
git clone https://github.com/ELnathangeb/search-engine.git
cd search-engine
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/collect_corpus.py       # ~2,000 docs from cs.stackexchange.com
python scripts/build_index.py          # builds + persists data/processed/index.pkl
uvicorn search_engine.api:app --reload # http://127.0.0.1:8000/docs
```

## Running tests

```bash
pytest -v
```
64 tests, all using a tiny deterministic 8-document fixture corpus
(`tests/conftest.py`) — no network access or pre-built real index required.
Covers preprocessing/stemming/stopwords, index construction and positional
postings, all three query types (including the phrase-vs-free-text
positional distinction above), TF-IDF and BM25 ranking, sequential vs.
parallel index equivalence (also verified manually against the full
2,000-document corpus, both via direct calls and via
`python scripts/build_index.py --parallel` as a real subprocess), the
`SearchEngine` facade (result structure, snippets, LRU cache hits/misses),
persistence roundtrips, the evaluation harness's `precision_at_k` scoring
logic (including the pooled-candidate edge cases), the local judging UI's
API (judge/undo/resume), and the main API's endpoints (via `TestClient`,
with the real per-request engine swapped for the fixture engine).

## Project structure

```
search-engine/
├── README.md
├── LICENSE
├── pyproject.toml
├── data/
│   ├── raw/            # untouched Stack Exchange API responses
│   ├── processed/      # corpus.jsonl, index.pkl, corpus_stats.json, benchmark_results.json
│   └── evaluation/     # queries.json (judgment template/labels), results.json
├── scripts/
│   ├── collect_corpus.py
│   ├── build_index.py
│   ├── benchmark_indexing.py
│   ├── evaluate_rankers.py
│   └── judge_relevance.py   # local UI for filling in relevance judgments
├── src/search_engine/
│   ├── preprocessing.py   # TextPreprocessor
│   ├── stopwords.py
│   ├── index.py           # InvertedIndex, build_index
│   ├── parallel_index.py  # build_index_parallel
│   ├── query.py           # QueryProcessor (one-word/free-text/phrase)
│   ├── ranking/
│   │   ├── tfidf.py
│   │   └── bm25.py
│   ├── engine.py           # SearchEngine facade
│   ├── storage.py          # pickle/JSONL persistence
│   └── api.py               # FastAPI app
└── tests/
```

## Limitations

- **Single-letter tokens**: the alphanumeric tokenizer indexes mathematical
  variable names (`n`, `x`, `k`, ...) as ordinary terms, which is why they
  appear among the "most frequent terms." A production system would likely
  special-case single-character tokens or math markup.
- **Porter stemmer quirks on proper nouns**: e.g. `"turing"` stems to
  `"ture"` (a well-documented Porter-algorithm artifact of its `-ing`
  suffix rule). Harmless for retrieval correctness, since documents and
  queries go through the identical pipeline, but it makes raw indexed terms
  less human-readable.
- **Free-text candidate retrieval is OR-based**: a query with 5 terms
  retrieves any document containing even 1 of them as a candidate; ranking
  (not retrieval) is what pushes multi-term matches to the top. This
  matches the classic tutorial's approach and keeps recall high, at the
  cost of a larger candidate set to score per query.
- **Phrase queries drop stopwords like everything else**: an all-stopword
  phrase (e.g. `"to be"`) would have no positions to match against. This is
  a direct consequence of positions being defined over the post-stopword
  token stream, which is what makes phrase matching over normal
  (content-word) phrases correct and fast.
- **Parallel indexing speedup plateaus, and can regress, at high worker
  counts** on a 2,000-document corpus (see benchmark table) — shard sizes
  get small enough that `multiprocessing.Pool` overhead dominates. Larger
  corpora would likely show speedup continuing further before plateauing.
- **Evaluation sample size is modest**: 20 queries / 259 judged candidates
  is enough to compare TF-IDF and BM25 directionally on this corpus, but
  too small to treat the 0.03-0.05 P@5/P@10 gaps between them as
  statistically robust — see [Ranking evaluation](#ranking-evaluation).

## Future improvements

- Query spelling correction / fuzzy matching.
- Stemmer upgrade (Snowball/Lancaster) or lemmatization, with A/B evaluation
  against the current Porter results using the same P@5/P@10 harness.
- Incremental index updates instead of full rebuilds.
- A results-highlighting UI on top of the existing `/search` API.
- Sharding the corpus by content type or expanding to a second Stack
  Exchange site to test cross-domain retrieval quality.

## License

[MIT](LICENSE)

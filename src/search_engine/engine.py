"""SearchEngine: the public facade tying together the index, query
processing, and pluggable ranking algorithms.

    engine.search(query, ranker="tfidf" | "bm25", limit=10)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from search_engine.index import InvertedIndex
from search_engine.preprocessing import TextPreprocessor
from search_engine.query import QueryProcessor
from search_engine.ranking.bm25 import Bm25Ranker
from search_engine.ranking.tfidf import TfidfRanker
from search_engine.storage import load_corpus, load_index

RANKERS = ("tfidf", "bm25")
SNIPPET_WINDOW = 10  # words on each side of the first matching term
SNIPPET_FALLBACK_WORDS = 40

_WORD_RE = re.compile(r"\S+")


@dataclass
class SearchResult:
    doc_id: str
    title: str
    url: str
    score: float
    snippet: str


@dataclass
class SearchResponse:
    query: str
    ranker: str
    query_type: str
    total_candidates: int
    latency_ms: float
    results: List[SearchResult] = field(default_factory=list)


class SearchEngine:
    def __init__(
        self,
        index: InvertedIndex,
        corpus: Dict[str, Dict],
        preprocessor: TextPreprocessor | None = None,
        cache_size: int = 256,
    ) -> None:
        self.index = index
        self.corpus = corpus
        self.preprocessor = preprocessor or TextPreprocessor()
        self.query_processor = QueryProcessor(index, self.preprocessor)
        self._rankers = {
            "tfidf": TfidfRanker(index),
            "bm25": Bm25Ranker(index),
        }
        # Optional LRU cache for repeated (query, ranker, limit) lookups.
        # Caching is bound per-instance (via a bound-method closure over
        # self), not shared across engines, and can be disabled with
        # cache_size=0.
        self._cached_search = lru_cache(maxsize=cache_size)(self._search_impl) if cache_size else None

    @classmethod
    def load(cls, index_path: Path, corpus_path: Path, cache_size: int = 256) -> "SearchEngine":
        index = load_index(index_path)
        corpus = load_corpus(corpus_path)
        return cls(index, corpus, cache_size=cache_size)

    def search(self, query: str, ranker: str = "bm25", limit: int = 10) -> SearchResponse:
        if ranker not in self._rankers:
            raise ValueError(f"Unknown ranker {ranker!r}; expected one of {RANKERS}")
        if self._cached_search is not None:
            return self._cached_search(query, ranker, limit)
        return self._search_impl(query, ranker, limit)

    def cache_info(self):
        """Cache hit/miss stats, or None if caching is disabled."""
        return self._cached_search.cache_info() if self._cached_search else None

    def _search_impl(self, query: str, ranker: str, limit: int) -> SearchResponse:
        start = time.perf_counter()
        query_result = self.query_processor.process(query)
        scored = self._rankers[ranker].score(query_result.terms, query_result.candidate_doc_ids)

        results = []
        for doc_id, score in scored[:limit]:
            doc = self.corpus.get(doc_id, {})
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    title=doc.get("title", ""),
                    url=doc.get("url", ""),
                    score=round(score, 4),
                    snippet=self._make_snippet(doc.get("text", ""), query_result.terms),
                )
            )
        latency_ms = (time.perf_counter() - start) * 1000

        return SearchResponse(
            query=query,
            ranker=ranker,
            query_type=query_result.query_type,
            total_candidates=len(query_result.candidate_doc_ids),
            latency_ms=round(latency_ms, 2),
            results=results,
        )

    def _make_snippet(self, text: str, terms: List[str]) -> str:
        words = _WORD_RE.findall(text)
        term_set = set(terms)

        match_idx = None
        for i, word in enumerate(words):
            if term_set & set(self.preprocessor.process(word)):
                match_idx = i
                break

        if match_idx is None:
            snippet = " ".join(words[:SNIPPET_FALLBACK_WORDS])
            return snippet + ("..." if len(words) > SNIPPET_FALLBACK_WORDS else "")

        start = max(0, match_idx - SNIPPET_WINDOW)
        end = min(len(words), match_idx + SNIPPET_WINDOW + 1)
        prefix = "... " if start > 0 else ""
        suffix = " ..." if end < len(words) else ""
        return prefix + " ".join(words[start:end]) + suffix

    @property
    def stats(self):
        return self.index.stats()

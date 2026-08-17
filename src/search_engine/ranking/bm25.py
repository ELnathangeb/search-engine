"""Okapi BM25 ranking, implemented from scratch.

    idf(t)     = ln( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )   [always >= 0]
    score(q,d) = sum over t in q of
                 idf(t) * tf(t,d) * (k1 + 1)
                 -----------------------------------------
                 tf(t,d) + k1 * (1 - b + b * |d| / avgdl)

k1 controls term-frequency saturation, b controls document-length
normalization strength; defaults (k1=1.5, b=0.75) match the values commonly
used in the literature and in production search engines.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Tuple

from search_engine.index import InvertedIndex


class Bm25Ranker:
    def __init__(self, index: InvertedIndex, k1: float = 1.5, b: float = 0.75) -> None:
        self.index = index
        self.k1 = k1
        self.b = b
        self.avgdl = index.average_document_length or 1.0

    def idf(self, term: str) -> float:
        df = self.index.document_frequency(term)
        n = self.index.doc_count
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def score(
        self, query_terms: List[str], candidate_doc_ids: Iterable[str]
    ) -> List[Tuple[str, float]]:
        unique_terms = set(query_terms)
        scores: List[Tuple[str, float]] = []

        for doc_id in candidate_doc_ids:
            doc_len = self.index.doc_length(doc_id)
            total = 0.0
            for term in unique_terms:
                tf = self.index.term_frequency(term, doc_id)
                if tf == 0:
                    continue
                idf = self.idf(term)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                total += idf * (numerator / denominator)
            scores.append((doc_id, total))

        scores.sort(key=lambda pair: pair[1], reverse=True)
        return scores

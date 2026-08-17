"""TF-IDF ranking with cosine similarity, implemented from scratch over a
sparse dict-based vector-space model (term -> weight per document/query).

    idf(t)      = ln(N / df(t))
    tf_idf(t,d) = tf(t,d) * idf(t)
    score(q,d)  = cosine(query_vector, doc_vector)
                = (q . d) / (||q|| * ||d||)

Document vector norms are computed once per index (over the document's FULL
term set, not just query terms) so cosine similarity is mathematically
correct rather than an approximation restricted to overlapping terms.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Tuple

from search_engine.index import InvertedIndex


class TfidfRanker:
    def __init__(self, index: InvertedIndex) -> None:
        self.index = index
        self._idf_cache: Dict[str, float] = {}
        self._doc_norms: Dict[str, float] = self._compute_doc_norms()

    def idf(self, term: str) -> float:
        if term not in self._idf_cache:
            df = self.index.document_frequency(term)
            self._idf_cache[term] = math.log(self.index.doc_count / df) if df else 0.0
        return self._idf_cache[term]

    def _compute_doc_norms(self) -> Dict[str, float]:
        sum_sq: Dict[str, float] = {}
        for term, postings in self.index.postings.items():
            term_idf = self.idf(term)
            for doc_id, positions in postings.items():
                weight = len(positions) * term_idf
                sum_sq[doc_id] = sum_sq.get(doc_id, 0.0) + weight * weight
        return {doc_id: math.sqrt(total) for doc_id, total in sum_sq.items()}

    def score(
        self, query_terms: List[str], candidate_doc_ids: Iterable[str]
    ) -> List[Tuple[str, float]]:
        query_tf = Counter(query_terms)
        query_weights = {term: tf * self.idf(term) for term, tf in query_tf.items()}
        query_norm = math.sqrt(sum(w * w for w in query_weights.values()))

        scores: List[Tuple[str, float]] = []
        for doc_id in candidate_doc_ids:
            doc_norm = self._doc_norms.get(doc_id, 0.0)
            if query_norm == 0 or doc_norm == 0:
                scores.append((doc_id, 0.0))
                continue
            dot = 0.0
            for term, qw in query_weights.items():
                tf_doc = self.index.term_frequency(term, doc_id)
                if tf_doc:
                    dot += qw * (tf_doc * self.idf(term))
            scores.append((doc_id, dot / (query_norm * doc_norm)))

        scores.sort(key=lambda pair: pair[1], reverse=True)
        return scores

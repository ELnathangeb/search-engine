"""Query parsing and candidate document retrieval.

Three query types, all built on the same positional inverted index:
    - one-word:  `machine`                 -> docs containing that term
    - free-text: `machine learning systems` -> docs containing ANY query term
                 (ranking, not this module, rewards docs matching more terms)
    - phrase:    `"machine learning"`      -> docs where the terms occur
                 CONSECUTIVELY and in order, verified via positional postings
                 (not substring search on raw text)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Set

from search_engine.index import InvertedIndex
from search_engine.preprocessing import TextPreprocessor

ONE_WORD = "one_word"
FREE_TEXT = "free_text"
PHRASE = "phrase"


@dataclass
class QueryResult:
    query_type: str
    raw_query: str
    terms: List[str]  # preprocessed query terms (stemmed, stopwords removed)
    candidate_doc_ids: Set[str]


def _strip_phrase_quotes(raw_query: str) -> str | None:
    """Return the inner text if `raw_query` is a `"..."` or `'...'` phrase
    query, else None."""
    q = raw_query.strip()
    if len(q) >= 2 and q[0] == q[-1] and q[0] in ("'", '"'):
        return q[1:-1]
    return None


def _phrase_matches_doc(index: InvertedIndex, terms: List[str], doc_id: str) -> bool:
    """True if `terms` occur consecutively, in order, in `doc_id`."""
    position_sets = [set(index.postings_for(t).get(doc_id, [])) for t in terms]
    if any(not s for s in position_sets):
        return False
    first_positions = position_sets[0]
    for start in first_positions:
        if all((start + offset) in position_sets[offset] for offset in range(1, len(terms))):
            return True
    return False


def retrieve_phrase(index: InvertedIndex, terms: List[str]) -> Set[str]:
    """Docs where `terms` appear as a consecutive, ordered phrase."""
    if not terms:
        return set()
    doc_sets = [set(index.postings_for(t).keys()) for t in terms]
    if any(not s for s in doc_sets):
        return set()
    candidates = set.intersection(*doc_sets)
    return {doc_id for doc_id in candidates if _phrase_matches_doc(index, terms, doc_id)}


def retrieve_one_word(index: InvertedIndex, term: str) -> Set[str]:
    return set(index.postings_for(term).keys())


def retrieve_free_text(index: InvertedIndex, terms: List[str]) -> Set[str]:
    """Docs containing at least one query term (OR retrieval); ranking
    downstream rewards documents that match more of the terms."""
    result: Set[str] = set()
    for term in terms:
        result |= set(index.postings_for(term).keys())
    return result


class QueryProcessor:
    """Parses a raw query string and retrieves candidate documents from an
    `InvertedIndex`, using the same `TextPreprocessor` that built the index."""

    def __init__(self, index: InvertedIndex, preprocessor: TextPreprocessor | None = None) -> None:
        self.index = index
        self.preprocessor = preprocessor or TextPreprocessor()

    def process(self, raw_query: str) -> QueryResult:
        phrase_text = _strip_phrase_quotes(raw_query)

        if phrase_text is not None:
            terms = self.preprocessor.process(phrase_text)
            candidates = retrieve_phrase(self.index, terms)
            return QueryResult(PHRASE, raw_query, terms, candidates)

        terms = self.preprocessor.process(raw_query)
        if len(terms) <= 1:
            candidates = retrieve_one_word(self.index, terms[0]) if terms else set()
            return QueryResult(ONE_WORD, raw_query, terms, candidates)

        candidates = retrieve_free_text(self.index, terms)
        return QueryResult(FREE_TEXT, raw_query, terms, candidates)

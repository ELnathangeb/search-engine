"""Positional inverted index.

Conceptually: term -> { doc_id -> [position1, position2, ...] }

Positions are indices into the preprocessed token stream (see
`search_engine.preprocessing.TextPreprocessor`), which is what lets phrase
queries verify consecutive occurrence instead of doing substring matching.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

from search_engine.preprocessing import TextPreprocessor


@dataclass
class CorpusStats:
    num_documents: int
    vocabulary_size: int
    total_tokens: int
    average_document_length: float
    most_frequent_terms: List[Tuple[str, int]]

    def as_dict(self) -> Dict:
        return {
            "num_documents": self.num_documents,
            "vocabulary_size": self.vocabulary_size,
            "total_tokens": self.total_tokens,
            "average_document_length": round(self.average_document_length, 2),
            "most_frequent_terms": self.most_frequent_terms,
        }


@dataclass
class InvertedIndex:
    # term -> doc_id -> sorted list of token positions
    postings: Dict[str, Dict[str, List[int]]] = field(default_factory=dict)
    # doc_id -> number of tokens in that document (post-preprocessing)
    doc_lengths: Dict[str, int] = field(default_factory=dict)

    @property
    def doc_count(self) -> int:
        return len(self.doc_lengths)

    @property
    def vocabulary_size(self) -> int:
        return len(self.postings)

    @property
    def total_tokens(self) -> int:
        return sum(self.doc_lengths.values())

    @property
    def average_document_length(self) -> float:
        if self.doc_count == 0:
            return 0.0
        return self.total_tokens / self.doc_count

    def doc_length(self, doc_id: str) -> int:
        return self.doc_lengths.get(doc_id, 0)

    def postings_for(self, term: str) -> Dict[str, List[int]]:
        """All doc_id -> positions for `term` (empty dict if unseen)."""
        return self.postings.get(term, {})

    def document_frequency(self, term: str) -> int:
        """Number of documents containing `term`."""
        return len(self.postings.get(term, {}))

    def term_frequency(self, term: str, doc_id: str) -> int:
        """Number of occurrences of `term` in `doc_id`."""
        return len(self.postings.get(term, {}).get(doc_id, []))

    def contains_term(self, term: str) -> bool:
        return term in self.postings

    def add_document(self, doc_id: str, tokens: List[str]) -> None:
        """Index one already-preprocessed token stream under `doc_id`."""
        for position, token in enumerate(tokens):
            self.postings.setdefault(token, {}).setdefault(doc_id, []).append(position)
        self.doc_lengths[doc_id] = len(tokens)

    def merge(self, other: "InvertedIndex") -> None:
        """Merge another index's postings/doc_lengths into this one in place.
        Used to combine partial indexes built by parallel workers over
        disjoint document shards."""
        for term, doc_postings in other.postings.items():
            target = self.postings.setdefault(term, {})
            for doc_id, positions in doc_postings.items():
                # shards are disjoint by doc_id, so this doc_id is new here
                target[doc_id] = positions
        self.doc_lengths.update(other.doc_lengths)

    def stats(self, top_n: int = 20) -> CorpusStats:
        term_totals = Counter(
            {term: sum(len(p) for p in postings.values()) for term, postings in self.postings.items()}
        )
        return CorpusStats(
            num_documents=self.doc_count,
            vocabulary_size=self.vocabulary_size,
            total_tokens=self.total_tokens,
            average_document_length=self.average_document_length,
            most_frequent_terms=term_totals.most_common(top_n),
        )


def preprocess_document(preprocessor: TextPreprocessor, doc: Dict[str, str]) -> Tuple[str, List[str]]:
    """Extract (doc_id, tokens) for one raw document record. Title and body
    are already concatenated into `text` by the corpus collector, so indexing
    `text` covers both."""
    doc_id = str(doc["id"])
    tokens = preprocessor.process(doc.get("text", ""))
    return doc_id, tokens


def build_index(
    documents: Iterable[Dict[str, str]], preprocessor: TextPreprocessor | None = None
) -> InvertedIndex:
    """Build a positional inverted index sequentially over `documents`."""
    preprocessor = preprocessor or TextPreprocessor()
    index = InvertedIndex()
    for doc in documents:
        doc_id, tokens = preprocess_document(preprocessor, doc)
        index.add_document(doc_id, tokens)
    return index

"""Tiny deterministic fixture corpus shared across the test suite -- tests
never depend on the real, network-collected corpus."""

from __future__ import annotations

import pytest

from search_engine.engine import SearchEngine
from search_engine.index import InvertedIndex, build_index
from search_engine.preprocessing import TextPreprocessor

SAMPLE_DOCUMENTS = [
    {
        "id": "1",
        "title": "Introduction to Machine Learning",
        "text": (
            "Introduction to Machine Learning. Machine learning is a subfield "
            "of artificial intelligence."
        ),
        "url": "http://example.com/1",
    },
    {
        "id": "2",
        "title": "Deep Learning Basics",
        "text": "Deep learning uses neural networks. Neural networks are inspired by the brain.",
        "url": "http://example.com/2",
    },
    {
        "id": "3",
        "title": "Sorting Algorithms",
        "text": (
            "Quicksort and mergesort are popular sorting algorithms. "
            "Sorting algorithms organize data."
        ),
        "url": "http://example.com/3",
    },
    {
        "id": "4",
        "title": "Graph Theory Basics",
        "text": (
            "Graph theory studies graphs made of nodes and edges. "
            "Graph algorithms solve graph problems."
        ),
        "url": "http://example.com/4",
    },
    {
        "id": "5",
        "title": "The Turing Machine",
        "text": (
            "A turing machine is an abstract computation model. "
            "The turing machine reads a tape."
        ),
        "url": "http://example.com/5",
    },
    {
        "id": "6",
        "title": "Python Programming",
        "text": "Python is a popular programming language for machine learning and data science.",
        "url": "http://example.com/6",
    },
    {
        "id": "7",
        "title": "Database Systems",
        "text": "A database stores structured data. Relational databases use tables and queries.",
        "url": "http://example.com/7",
    },
    {
        "id": "8",
        "title": "Recursion Explained",
        "text": (
            "Recursion is a function calling itself. Recursion is used in "
            "many sorting algorithms like quicksort."
        ),
        "url": "http://example.com/8",
    },
]


@pytest.fixture
def sample_documents():
    return [dict(doc) for doc in SAMPLE_DOCUMENTS]


@pytest.fixture
def preprocessor() -> TextPreprocessor:
    return TextPreprocessor()


@pytest.fixture
def sample_index(sample_documents) -> InvertedIndex:
    return build_index(sample_documents)


@pytest.fixture
def sample_corpus(sample_documents):
    return {doc["id"]: doc for doc in sample_documents}


@pytest.fixture
def sample_engine(sample_index, sample_corpus) -> SearchEngine:
    return SearchEngine(sample_index, sample_corpus)

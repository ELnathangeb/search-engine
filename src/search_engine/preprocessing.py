"""Shared text preprocessing for documents and queries.

Both indexing and querying must tokenize identically, or positional/phrase
matching silently breaks. `TextPreprocessor.process` is the single code path
both sides call.
"""

from __future__ import annotations

import re
from typing import List

from nltk.stem.porter import PorterStemmer

from search_engine.stopwords import ENGLISH_STOPWORDS

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class TextPreprocessor:
    """Lowercase -> alphanumeric tokenize -> stopword removal -> Porter stem.

    The returned token list's index *is* the position used for positional
    postings, so it must be produced by exactly this pipeline for both
    documents and queries.
    """

    def __init__(self, remove_stopwords: bool = True) -> None:
        self._stemmer = PorterStemmer()
        self._remove_stopwords = remove_stopwords

    def tokenize(self, text: str) -> List[str]:
        """Lowercase and split into alphanumeric tokens (no stemming/stopwords)."""
        return _TOKEN_RE.findall(text.lower())

    def process(self, text: str) -> List[str]:
        """Full pipeline: tokenize, drop stopwords, stem. Output positions are
        implicit in list order, e.g. `process(text)[i]` is at position `i`."""
        tokens = self.tokenize(text)
        if self._remove_stopwords:
            tokens = [t for t in tokens if t not in ENGLISH_STOPWORDS]
        return [self._stemmer.stem(t) for t in tokens]

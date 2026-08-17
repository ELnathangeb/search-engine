#!/usr/bin/env python
"""Build the positional inverted index from the processed corpus and persist
it to disk, so the API doesn't need to rebuild it on every startup.

    python scripts/build_index.py                  # sequential
    python scripts/build_index.py --parallel        # multiprocessing
    python scripts/build_index.py --parallel --workers 4
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from search_engine.index import build_index
from search_engine.parallel_index import build_index_parallel
from search_engine.storage import load_corpus_list, save_index, save_json

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = REPO_ROOT / "data" / "processed" / "corpus.jsonl"
DEFAULT_INDEX = REPO_ROOT / "data" / "processed" / "index.pkl"
DEFAULT_STATS = REPO_ROOT / "data" / "processed" / "corpus_stats.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--parallel", action="store_true", help="use multiprocessing")
    parser.add_argument("--workers", type=int, default=None, help="worker count (parallel only)")
    args = parser.parse_args()

    print(f"Loading corpus from {args.corpus}...")
    docs = load_corpus_list(args.corpus)
    print(f"Loaded {len(docs)} documents.")

    start = time.perf_counter()
    if args.parallel:
        index = build_index_parallel(docs, num_workers=args.workers)
        mode = f"parallel (workers={args.workers or 'auto'})"
    else:
        index = build_index(docs)
        mode = "sequential"
    elapsed = time.perf_counter() - start
    print(f"Built index [{mode}] in {elapsed:.2f}s")

    save_index(index, args.output)
    print(f"Saved index to {args.output}")

    stats = index.stats().as_dict()
    save_json(stats, DEFAULT_STATS)
    print("\nCorpus statistics:")
    print(f"  documents           : {stats['num_documents']}")
    print(f"  vocabulary size     : {stats['vocabulary_size']}")
    print(f"  total tokens        : {stats['total_tokens']}")
    print(f"  avg document length : {stats['average_document_length']}")
    print("  most frequent terms :")
    for term, count in stats["most_frequent_terms"][:10]:
        print(f"    {term:<15} {count}")
    print(f"\nSaved stats to {DEFAULT_STATS}")


if __name__ == "__main__":
    main()

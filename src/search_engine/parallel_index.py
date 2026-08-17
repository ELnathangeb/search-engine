"""Process-based parallel index construction.

    Corpus -> split into shards -> worker 1..N build partial indexes
    -> merge partial indexes -> final positional inverted index

Each worker runs the exact same `build_index` used by the sequential path
(`search_engine.index.build_index`) over its shard, so the parallel and
sequential builds are guaranteed to produce logically equivalent indexes --
see `tests/test_parallel_index.py`.
"""

from __future__ import annotations

import os
from multiprocessing import Pool
from typing import Dict, List, Optional

from search_engine.index import InvertedIndex, build_index
from search_engine.preprocessing import TextPreprocessor


def _shard(documents: List[Dict], num_shards: int) -> List[List[Dict]]:
    """Split `documents` into `num_shards` contiguous, disjoint chunks."""
    if num_shards <= 1 or len(documents) <= 1:
        return [documents]
    chunk_size = max(1, -(-len(documents) // num_shards))  # ceil division
    return [documents[i : i + chunk_size] for i in range(0, len(documents), chunk_size)]


def _build_shard_index(shard: List[Dict]) -> InvertedIndex:
    """Worker entry point: build one partial index for a document shard.
    Must be a top-level function so multiprocessing can pickle it."""
    return build_index(shard, TextPreprocessor())


def build_index_parallel(
    documents: List[Dict], num_workers: Optional[int] = None
) -> InvertedIndex:
    """Build a positional inverted index in parallel using process-based
    multiprocessing, then merge the partial indexes into one."""
    num_workers = num_workers or max(1, (os.cpu_count() or 2) - 1)
    num_workers = min(num_workers, max(1, len(documents)))

    shards = _shard(documents, num_workers)

    if len(shards) == 1:
        partials = [_build_shard_index(shards[0])]
    else:
        with Pool(processes=len(shards)) as pool:
            partials = pool.map(_build_shard_index, shards)

    final_index = InvertedIndex()
    for partial in partials:
        final_index.merge(partial)
    return final_index

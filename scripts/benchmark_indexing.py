#!/usr/bin/env python
"""Benchmark sequential vs. parallel index construction on the real corpus.

    python scripts/benchmark_indexing.py

Measures actual wall-clock time on this machine for the sequential build and
for parallel builds at several worker counts, and reports real speedup
(sequential_time / parallel_time). No numbers here are invented.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from search_engine.index import build_index
from search_engine.parallel_index import build_index_parallel
from search_engine.storage import load_corpus_list, save_json

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = REPO_ROOT / "data" / "processed" / "corpus.jsonl"
RESULTS_PATH = REPO_ROOT / "data" / "processed" / "benchmark_results.json"


def main() -> None:
    docs = load_corpus_list(CORPUS_PATH)
    n_docs = len(docs)
    cpu_count = os.cpu_count() or 4
    worker_counts = sorted({2, 4, max(2, cpu_count - 1)})
    worker_counts = [w for w in worker_counts if w <= max(2, cpu_count)]

    print(f"Documents: {n_docs}")
    print(f"CPUs available: {cpu_count}\n")

    print("Running sequential build...")
    start = time.perf_counter()
    build_index(docs)
    sequential_time = time.perf_counter() - start
    print(f"Sequential: {sequential_time:.2f}s\n")

    results = {
        "documents": n_docs,
        "cpu_count": cpu_count,
        "sequential_time_seconds": round(sequential_time, 3),
        "parallel_runs": [],
    }

    for workers in worker_counts:
        print(f"Running parallel build (workers={workers})...")
        start = time.perf_counter()
        build_index_parallel(docs, num_workers=workers)
        parallel_time = time.perf_counter() - start
        speedup = sequential_time / parallel_time if parallel_time else float("inf")
        print(f"Parallel ({workers} workers): {parallel_time:.2f}s -- speedup {speedup:.2f}x\n")
        results["parallel_runs"].append(
            {
                "workers": workers,
                "time_seconds": round(parallel_time, 3),
                "speedup": round(speedup, 2),
            }
        )

    print(f"{'Mode':<22}{'Time (s)':<12}{'Speedup':<10}")
    print(f"{'sequential':<22}{sequential_time:<12.2f}{'1.00x':<10}")
    for run in results["parallel_runs"]:
        label = f"parallel ({run['workers']}w)"
        print(f"{label:<22}{run['time_seconds']:<12.2f}{run['speedup']:.2f}x")

    save_json(results, RESULTS_PATH)
    print(f"\nSaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

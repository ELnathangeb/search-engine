from search_engine.index import build_index
from search_engine.parallel_index import build_index_parallel


def test_parallel_index_equals_sequential(sample_documents):
    sequential = build_index(sample_documents)
    parallel = build_index_parallel(sample_documents, num_workers=3)

    assert parallel.doc_count == sequential.doc_count
    assert parallel.vocabulary_size == sequential.vocabulary_size
    assert parallel.postings == sequential.postings
    assert parallel.doc_lengths == sequential.doc_lengths


def test_parallel_index_single_worker_matches_sequential(sample_documents):
    sequential = build_index(sample_documents)
    parallel = build_index_parallel(sample_documents, num_workers=1)
    assert parallel.postings == sequential.postings
    assert parallel.doc_lengths == sequential.doc_lengths

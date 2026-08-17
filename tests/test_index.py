from search_engine.index import InvertedIndex, build_index
from search_engine.preprocessing import TextPreprocessor


def test_doc_count(sample_index):
    assert sample_index.doc_count == 8


def test_vocabulary_contains_expected_terms(sample_index):
    assert sample_index.contains_term("machin")  # stemmed "machine"
    assert sample_index.contains_term("algorithm")
    assert not sample_index.contains_term("zzz_not_a_real_term")


def test_document_frequency(sample_index):
    # "machine" appears in doc 1 ("machine learning" x2), doc 5 ("turing
    # machine" x2), and doc 6 ("machine learning" once) -> 3 distinct docs
    assert sample_index.document_frequency("machin") == 3


def test_term_frequency(sample_index):
    # doc 5's text mentions "turing machine" twice
    assert sample_index.term_frequency("ture", "5") == 2


def test_positional_postings_are_consecutive_for_known_phrase(sample_index):
    # in doc 5, "turing machine" occurs twice, so "ture" and "machin"
    # positions should be adjacent (ture_pos + 1 == machin_pos) at least once
    ture_positions = sample_index.postings_for("ture").get("5", [])
    machin_positions = sample_index.postings_for("machin").get("5", [])
    assert any((p + 1) in machin_positions for p in ture_positions)


def test_doc_length_and_average(sample_index):
    for doc_id in ("1", "2", "3", "4", "5", "6", "7", "8"):
        assert sample_index.doc_length(doc_id) > 0
    assert sample_index.average_document_length == (
        sample_index.total_tokens / sample_index.doc_count
    )


def test_stats_most_frequent_terms(sample_index):
    stats = sample_index.stats(top_n=5)
    assert stats.num_documents == 8
    assert stats.vocabulary_size == sample_index.vocabulary_size
    assert len(stats.most_frequent_terms) <= 5
    # results must be sorted descending by count
    counts = [count for _, count in stats.most_frequent_terms]
    assert counts == sorted(counts, reverse=True)


def test_merge_equals_single_build(sample_documents):
    pp = TextPreprocessor()
    left = build_index(sample_documents[:4], pp)
    right = build_index(sample_documents[4:], pp)
    merged = InvertedIndex()
    merged.merge(left)
    merged.merge(right)

    whole = build_index(sample_documents, pp)

    assert merged.postings == whole.postings
    assert merged.doc_lengths == whole.doc_lengths

from search_engine.query import QueryProcessor
from search_engine.ranking.bm25 import Bm25Ranker
from search_engine.ranking.tfidf import TfidfRanker


def test_tfidf_ranks_relevant_docs_first(sample_index, preprocessor):
    qp = QueryProcessor(sample_index, preprocessor)
    ranker = TfidfRanker(sample_index)
    result = qp.process("quicksort sorting")
    scored = ranker.score(result.terms, result.candidate_doc_ids)
    ranked_ids = [doc_id for doc_id, _ in scored]
    # doc 3's title *is* "Sorting Algorithms" and mentions quicksort -- must outrank
    # doc 8, which only mentions quicksort once in passing.
    assert ranked_ids[0] == "3"


def test_tfidf_scores_are_nonnegative_and_sorted(sample_index, preprocessor):
    qp = QueryProcessor(sample_index, preprocessor)
    ranker = TfidfRanker(sample_index)
    result = qp.process("machine learning")
    scored = ranker.score(result.terms, result.candidate_doc_ids)
    scores = [s for _, s in scored]
    assert all(s >= 0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_bm25_ranks_relevant_docs_first(sample_index, preprocessor):
    qp = QueryProcessor(sample_index, preprocessor)
    ranker = Bm25Ranker(sample_index)
    result = qp.process("graph")
    scored = ranker.score(result.terms, result.candidate_doc_ids)
    ranked_ids = [doc_id for doc_id, _ in scored]
    assert ranked_ids[0] == "4"


def test_bm25_idf_favors_rare_terms(sample_index):
    ranker = Bm25Ranker(sample_index)
    # "ture" (turing) appears in 1 doc, "algorithm" appears in several ->
    # a rarer term must have a strictly higher idf weight.
    assert ranker.idf("ture") > ranker.idf("algorithm")


def test_bm25_defaults(sample_index):
    ranker = Bm25Ranker(sample_index)
    assert ranker.k1 == 1.5
    assert ranker.b == 0.75


def test_bm25_and_tfidf_agree_on_no_match(sample_index):
    tfidf = TfidfRanker(sample_index)
    bm25 = Bm25Ranker(sample_index)
    assert set(tfidf.score(["nonexistentterm"], {"1", "2"})) == {("1", 0.0), ("2", 0.0)}
    assert set(bm25.score(["nonexistentterm"], {"1", "2"})) == {("1", 0.0), ("2", 0.0)}

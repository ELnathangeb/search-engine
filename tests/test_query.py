from search_engine.query import QueryProcessor, FREE_TEXT, ONE_WORD, PHRASE


def test_one_word_query(sample_index, preprocessor):
    qp = QueryProcessor(sample_index, preprocessor)
    result = qp.process("quicksort")
    assert result.query_type == ONE_WORD
    assert result.candidate_doc_ids == {"3", "8"}


def test_free_text_query_is_union_of_terms(sample_index, preprocessor):
    qp = QueryProcessor(sample_index, preprocessor)
    result = qp.process("quicksort database")
    assert result.query_type == FREE_TEXT
    # docs with quicksort (3, 8) UNION docs with database (7)
    assert result.candidate_doc_ids == {"3", "7", "8"}


def test_phrase_query_matches_consecutive_terms(sample_index, preprocessor):
    qp = QueryProcessor(sample_index, preprocessor)
    result = qp.process('"turing machine"')
    assert result.query_type == PHRASE
    assert result.candidate_doc_ids == {"5"}


def test_phrase_query_rejects_non_consecutive_occurrence(sample_index, preprocessor):
    """Doc 1 contains both 'machine' and 'intelligence' but NOT adjacently
    ('machine learning is a subfield of artificial intelligence') -- a real
    phrase match must reject it, unlike substring/co-occurrence search."""
    qp = QueryProcessor(sample_index, preprocessor)

    free_text_result = qp.process("machine intelligence")
    assert "1" in free_text_result.candidate_doc_ids  # co-occurrence: yes

    phrase_result = qp.process('"machine intelligence"')
    assert "1" not in phrase_result.candidate_doc_ids  # not adjacent: no


def test_phrase_query_no_match_returns_empty(sample_index, preprocessor):
    qp = QueryProcessor(sample_index, preprocessor)
    result = qp.process('"database turing"')
    assert result.candidate_doc_ids == set()


def test_unknown_term_returns_no_candidates(sample_index, preprocessor):
    qp = QueryProcessor(sample_index, preprocessor)
    result = qp.process("nonexistentwordxyz")
    assert result.candidate_doc_ids == set()

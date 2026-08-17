from search_engine.preprocessing import TextPreprocessor


def test_lowercasing():
    pp = TextPreprocessor()
    assert pp.tokenize("MACHINE Learning") == ["machine", "learning"]


def test_alphanumeric_tokenization_strips_punctuation():
    pp = TextPreprocessor()
    tokens = pp.tokenize("Hello, world! Is this CS-101 (v2.0)?")
    assert "hello" in tokens
    assert "world" in tokens
    assert "101" in tokens or "cs" in tokens
    assert "," not in tokens and "!" not in tokens and "?" not in tokens


def test_stopword_removal():
    pp = TextPreprocessor()
    tokens = pp.process("the quick fox is in the box")
    assert "the" not in tokens
    assert "is" not in tokens
    assert "in" not in tokens


def test_stopwords_kept_when_disabled():
    pp = TextPreprocessor(remove_stopwords=False)
    tokens = pp.process("the quick fox")
    assert "the" in tokens


def test_porter_stemming():
    pp = TextPreprocessor()
    assert pp.process("running runs runner") == ["run", "run", "runner"]
    assert pp.process("algorithms")[0] == "algorithm"


def test_process_is_deterministic():
    pp = TextPreprocessor()
    text = "Machine Learning Algorithms are fascinating!"
    assert pp.process(text) == pp.process(text)


def test_documents_and_queries_share_pipeline():
    """Same text processed as a 'document' or a 'query' must produce identical
    tokens -- this is what makes positional matching correct."""
    pp = TextPreprocessor()
    text = "Binary Search Trees"
    assert pp.process(text) == pp.process(text.lower())

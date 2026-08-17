from search_engine.storage import (
    load_corpus,
    load_corpus_list,
    load_index,
    load_json,
    read_jsonl,
    save_index,
    save_json,
    write_jsonl,
)


def test_write_read_jsonl_roundtrip(tmp_path):
    records = [{"id": "1", "text": "hello"}, {"id": "2", "text": "world"}]
    path = tmp_path / "out.jsonl"
    count = write_jsonl(path, records)
    assert count == 2
    assert list(read_jsonl(path)) == records


def test_load_corpus_keys_by_string_id(tmp_path, sample_documents):
    path = tmp_path / "corpus.jsonl"
    write_jsonl(path, sample_documents)
    corpus = load_corpus(path)
    assert set(corpus.keys()) == {d["id"] for d in sample_documents}
    assert corpus["3"]["title"] == "Sorting Algorithms"


def test_load_corpus_list_preserves_order(tmp_path, sample_documents):
    path = tmp_path / "corpus.jsonl"
    write_jsonl(path, sample_documents)
    docs = load_corpus_list(path)
    assert [d["id"] for d in docs] == [d["id"] for d in sample_documents]


def test_save_load_index_roundtrip(tmp_path, sample_index):
    path = tmp_path / "index.pkl"
    save_index(sample_index, path)
    loaded = load_index(path)
    assert loaded.postings == sample_index.postings
    assert loaded.doc_lengths == sample_index.doc_lengths
    assert loaded.doc_count == sample_index.doc_count


def test_save_load_json_roundtrip(tmp_path):
    obj = {"a": 1, "b": [1, 2, 3], "c": {"nested": True}}
    path = tmp_path / "data.json"
    save_json(obj, path)
    assert load_json(path) == obj


def test_write_jsonl_creates_parent_dirs(tmp_path):
    path = tmp_path / "nested" / "dir" / "out.jsonl"
    write_jsonl(path, [{"x": 1}])
    assert path.exists()

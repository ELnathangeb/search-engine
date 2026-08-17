"""Persistence helpers: the corpus lives as JSONL (readable, diff-able), the
built index is pickled (fast to load, avoids re-tokenizing the corpus on
every API startup)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

from search_engine.index import InvertedIndex


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_corpus(path: Path) -> Dict[str, Dict[str, Any]]:
    """Load corpus.jsonl into {doc_id: {id, title, text, url}}."""
    return {str(doc["id"]): doc for doc in read_jsonl(path)}


def load_corpus_list(path: Path) -> List[Dict[str, Any]]:
    return list(read_jsonl(path))


def save_index(index: InvertedIndex, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_index(path: Path) -> InvertedIndex:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def save_json(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)

"""Unit tests for the pure scoring logic in scripts/evaluate_rankers.py.

`scripts/` isn't a package (it's a collection of CLI entry points, per the
project structure), so the module is loaded directly from its file path.
"""

import importlib.util
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "evaluate_rankers.py"
_spec = importlib.util.spec_from_file_location("evaluate_rankers", SCRIPT_PATH)
evaluate_rankers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate_rankers)

precision_at_k = evaluate_rankers.precision_at_k


def test_precision_at_k_all_relevant():
    judgments = {"a": True, "b": True, "c": True}
    assert precision_at_k(["a", "b", "c"], judgments, 3) == 1.0


def test_precision_at_k_none_relevant():
    judgments = {"a": False, "b": False}
    assert precision_at_k(["a", "b"], judgments, 2) == 0.0


def test_precision_at_k_partial():
    judgments = {"a": True, "b": False, "c": True, "d": False}
    # 2 relevant out of k=4
    assert precision_at_k(["a", "b", "c", "d"], judgments, 4) == pytest.approx(0.5)


def test_precision_at_k_denominator_is_k_not_len_results():
    # only 2 results retrieved but k=5 -> missing slots count as non-relevant
    judgments = {"a": True, "b": True}
    assert precision_at_k(["a", "b"], judgments, 5) == pytest.approx(2 / 5)


def test_precision_at_k_unjudged_candidate_returns_none():
    judgments = {"a": True, "b": None}
    assert precision_at_k(["a", "b"], judgments, 2) is None


def test_precision_at_k_doc_not_in_pool_counts_as_not_relevant():
    # doc "z" was never retrieved by either ranker during pooling, so it has
    # no entry in judgments at all -- must be treated as not relevant, not
    # as unjudged (that would make every ranker's own top-k unscoreable).
    judgments = {"a": True}
    assert precision_at_k(["a", "z"], judgments, 2) == pytest.approx(0.5)


def test_eval_queries_cover_all_three_query_types():
    queries = evaluate_rankers.EVAL_QUERIES
    assert any(q.startswith('"') and q.endswith('"') for q in queries)  # phrase
    assert any(len(q.split()) == 1 for q in queries)  # one-word
    assert any(len(q.split()) > 1 and not q.startswith('"') for q in queries)  # free-text
    assert 15 <= len(queries) <= 20

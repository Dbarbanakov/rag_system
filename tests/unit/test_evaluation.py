import importlib
import sys

import pytest

MODULE = "my_project.scripts.evaluation"


@pytest.fixture
def ev(tmp_path, monkeypatch):
    """Import fresh inside tmp_path, so the import-time mkdir leaves the repo alone."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    return importlib.import_module(MODULE)


def test_import_creates_evaluations_dir(ev, tmp_path):
    assert tmp_path / "data" / "evaluations" == ev.DIR_EVALUATIONS
    assert ev.DIR_EVALUATIONS.is_dir()


@pytest.mark.parametrize(
    "k, docs, gold, recall, precision, mrr",
    [
        pytest.param(3, [1, 2, 3], [1, 2, 3], 1, 1, 1, id="perfect"),
        pytest.param(3, [4, 5, 6], [1, 2], 0, 0, 0, id="no-hits"),
        pytest.param(4, [9, 1, 8, 2], [1, 2, 3], 2 / 3, 1 / 2, 1 / 2, id="partial"),
        pytest.param(2, [8, 9, 1], [1], 0, 0, 0, id="hit-beyond-k"),
        pytest.param(3, [8, 9, 1], [1], 1, 1 / 3, 1 / 3, id="hit-at-k"),
        pytest.param(5, [1, 2], [1, 2], 1, 2 / 5, 1, id="fewer-docs-than-k"),
        pytest.param(3, [], [1], 0, 0, 0, id="no-docs"),
        pytest.param(3, [1, 1, 1], [1, 2], 1 / 2, 1 / 3, 1, id="duplicate-retrieved"),
        pytest.param(3, ["a", "b"], ["b"], 1, 1 / 3, 1 / 2, id="string-ids"),
    ],
)
def test_metrics(ev, k, docs, gold, recall, precision, mrr):
    assert ev.recall_k(k, docs, gold) == pytest.approx(recall)
    assert ev.precision_k(k, docs, gold) == pytest.approx(precision)
    assert ev.mrr_k(k, docs, gold) == pytest.approx(mrr)


def test_duplicate_gold_ids_lower_recall(ev):
    # Current behavior: the denominator counts duplicates, the numerator does not.
    assert ev.recall_k(1, [1], [1, 1]) == 0.5


def test_empty_gold_raises(ev):
    with pytest.raises(ZeroDivisionError):
        ev.recall_k(3, [1], [])


def test_precision_with_k_zero_raises(ev):
    with pytest.raises(ZeroDivisionError):
        ev.precision_k(0, [1], [1])


def test_evaluate_averages_and_rounds(ev):
    rows = [
        {"query_id": "q1", "documents": [1, 2, 3]},
        {"query_id": "q2", "documents": [7, 4, 8]},
        {"query_id": "q3", "documents": [7, 8, 9]},
    ]
    golden = {"q1": [1], "q2": [4, 5], "q3": [6]}

    result = ev.evaluate_retrieval(rows, 3, golden)

    assert result == {
        "Recall": 0.5,  # (1 + 1/2 + 0) / 3
        "Precision": 0.222,  # (1/3 + 1/3 + 0) / 3
        "MRR": 0.5,  # (1 + 1/2 + 0) / 3
    }


def test_evaluate_applies_k(ev):
    rows = [{"query_id": "q", "documents": [9, 1]}]

    result = ev.evaluate_retrieval(rows, 1, {"q": [1]})

    assert result == {"Recall": 0, "Precision": 0, "MRR": 0}


def test_evaluate_empty_rows(ev):
    assert ev.evaluate_retrieval([], 3, {}) == {}


@pytest.mark.parametrize(
    "row, golden",
    [
        pytest.param({"query_id": "missing", "documents": [1]}, {}, id="unknown-query"),
        pytest.param({"documents": [1]}, {"q": [1]}, id="no-query-id"),
        pytest.param({"query_id": "q"}, {"q": [1]}, id="no-documents"),
    ],
)
def test_evaluate_bad_input_raises(ev, row, golden):
    with pytest.raises(KeyError):
        ev.evaluate_retrieval([row], 3, golden)

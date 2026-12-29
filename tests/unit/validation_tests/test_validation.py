import logging

import pytest

from my_project.scripts.validation import (
    CorpusDoc,
    Qrel,
    Query,
    filter_valid_rows,
    validate_dataset,
)


# Each test needs to choose its own values.
# A fixture takes no arguments from the test and is built once per test,
# but the duplicate tests need two objects with the same ID and different text:
def doc(id_: int, text: str = "doc text") -> CorpusDoc:
    return CorpusDoc(id=id_, title="title", text=text)


def query(id_: int, text: str = "query text") -> Query:
    return Query(id=id_, title="title", text=text)


def qrel(query_id: int, corpus_id: int, score: int = 1) -> Qrel:
    return Qrel(query_id=query_id, corpus_id=corpus_id, score=score)


def raw_doc(id_: int, text: str = "doc text") -> dict:
    return {"_id": id_, "title": "title", "text": text}


class TestFilterValidRows:
    def test_keeps_all_valid_rows_in_order(self, caplog):
        result = filter_valid_rows([raw_doc(2), raw_doc(1)], CorpusDoc)

        assert result == [doc(2), doc(1)]
        assert not caplog.records

    def test_skips_invalid_rows_and_logs_their_index(self, caplog):
        rows = [raw_doc(1), raw_doc(-1), raw_doc(2), raw_doc(3, text="   ")]

        result = filter_valid_rows(rows, CorpusDoc)

        assert [d.id for d in result] == [1, 2]
        assert [r.getMessage() for r in caplog.records] == [
            "Invalid row: 1.",
            "Invalid row: 3.",
        ]
        assert all(r.levelno == logging.WARNING for r in caplog.records)
        assert not any(r.exc_info for r in caplog.records)

    @pytest.mark.parametrize("rows", [[], [{}, {"unknown": 1}]])
    def test_returns_empty_list_when_nothing_is_valid(self, rows):
        assert filter_valid_rows(rows, CorpusDoc) == []

    def test_uses_the_given_model(self):
        row = {"query-id": 1, "corpus-id": 2, "score": 1}

        assert filter_valid_rows([row], Qrel) == [qrel(1, 2)]


class TestValidateDataset:
    def test_clean_dataset_is_unchanged(self, caplog):
        corpus = [doc(1), doc(2)]
        queries = [query(1), query(2)]
        qrels = [qrel(1, 1), qrel(1, 2), qrel(2, 1, score=0)]

        assert validate_dataset(corpus, queries, qrels) == (corpus, queries, qrels)
        assert not caplog.records

    def test_empty_inputs(self):
        assert validate_dataset([], [], []) == ([], [], [])

    def test_duplicate_documents_keep_first(self, caplog):
        corpus = [doc(1, "first"), doc(2), doc(1, "second")]

        result, _, _ = validate_dataset(corpus, [], [])

        assert result == [doc(1, "first"), doc(2)]
        assert "Dropped 1 rows" in caplog.text
        assert "from corpus" in caplog.text

    def test_duplicate_queries_keep_first(self, caplog):
        queries = [query(1, "first"), query(1, "second"), query(1, "third")]

        _, result, _ = validate_dataset([], queries, [])

        assert result == [query(1, "first")]
        assert "Dropped 2 rows" in caplog.text
        assert "from queries" in caplog.text

    def test_duplicate_pairs_keep_first_even_if_scores_differ(self, caplog):
        qrels = [qrel(1, 1, score=0), qrel(1, 1, score=1)]

        _, _, result = validate_dataset([doc(1)], [query(1)], qrels)

        assert result == [qrel(1, 1, score=0)]
        assert "from qrels" in caplog.text

    @pytest.mark.parametrize(
        "orphan",
        [qrel(99, 1), qrel(1, 99), qrel(99, 99)],
        ids=["missing-query", "missing-document", "missing-both"],
    )
    def test_drops_qrels_with_missing_references(self, orphan, caplog):
        _, _, result = validate_dataset([doc(1)], [query(1)], [qrel(1, 1), orphan])

        assert result == [qrel(1, 1)]
        assert "Dropped 1 qrels with missing query or document" in caplog.text

    def test_keeps_documents_and_queries_without_qrels(self):
        corpus, queries, qrels = validate_dataset([doc(1)], [query(1)], [])

        assert (corpus, queries, qrels) == ([doc(1)], [query(1)], [])

    def test_does_not_mutate_inputs(self):
        corpus = [doc(1), doc(1)]
        queries = [query(1), query(1)]
        qrels = [qrel(1, 1), qrel(9, 9)]

        validate_dataset(corpus, queries, qrels)

        assert corpus == [doc(1), doc(1)]
        assert queries == [query(1), query(1)]
        assert qrels == [qrel(1, 1), qrel(9, 9)]

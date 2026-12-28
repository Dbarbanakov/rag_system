import logging

from my_project.scripts.validation import (
    CorpusDoc,
    Qrel,
    Query,
    prepare_dataset,
    validate_dataset,
)


def test_validate_dataset_clean_data_drops_nothing(caplog):
    corpus = [CorpusDoc(id=1, title="title", text="text")]
    queries = [Query(id=2, title="title", text="text")]
    qrels = [Qrel(query_id=2, corpus_id=1, score=1)]

    with caplog.at_level(logging.WARNING):
        result = validate_dataset(corpus, queries, qrels)

    assert result == (corpus, queries, qrels)
    assert not caplog.records


def test_prepare_dataset():
    corpus = [
        {"_id": 1, "title": "title", "text": "text"},
        {"_id": 3, "title": "title", "text": ""},  # invalid: empty text
    ]
    queries = [{"_id": 2, "title": "title", "text": "text"}]
    qrels = [
        {"query-id": 2, "corpus-id": 1, "score": 1},
        {"query-id": 2, "corpus-id": 3, "score": 1},  # document gets dropped
    ]

    result = prepare_dataset((corpus, queries, qrels))

    assert result == (
        [CorpusDoc(id=1, title="title", text="text")],
        [Query(id=2, title="title", text="text")],
        [Qrel(query_id=2, corpus_id=1, score=1)],
    )

from my_project.scripts.validation import CorpusDoc, Qrel, Query, validate_dataset


def test_validate_dataset_drops_bad_rows(caplog):
    """
    Test different scenarios:
        - Drop duplicates from corpus, queries and qrels.
        - Logs if a qrel is missing a document or a query.
    """
    doc = CorpusDoc(id="1", title="t", text="x")
    query = Query(id="2", title="t", text="x")

    good = Qrel(query_id="2", corpus_id="1", score=1)

    missing_query = Qrel(query_id="3", corpus_id="1", score=1)
    missing_doc = Qrel(query_id="2", corpus_id="4", score=1)

    corpus, queries, qrels = validate_dataset(
        [doc] * 3, [query] * 4, [good, good, missing_query, missing_doc]
    )

    assert corpus == [doc]
    assert queries == [query]
    assert qrels == [good]
    assert "Dropped" in caplog.text

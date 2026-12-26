import logging
from operator import attrgetter

from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)

config = ConfigDict(
    populate_by_name=True,
    extra="forbid",
    str_strip_whitespace=True,
)


class CorpusDoc(BaseModel):
    model_config = config

    id: int = Field(alias="_id", ge=0)
    title: str
    text: str = Field(min_length=1)


class Query(BaseModel):
    model_config = config

    id: int = Field(alias="_id", ge=0)
    title: str
    text: str = Field(min_length=1)


class Qrel(BaseModel):
    model_config = config

    query_id: int = Field(alias="query-id", ge=0)
    corpus_id: int = Field(alias="corpus-id", ge=0)
    score: int = Field(ge=0, lt=2)


def filter_valid_rows[T: BaseModel](rows: list[dict], model: type[T]) -> list[T]:
    """
    Check each row if it matches the Pydantic model.
    Either appends if valid or logs the row number and continues.
    Returns only valid rows.
    """

    valid_rows = []

    for i, row in enumerate(rows):
        try:
            valid_rows.append(model.model_validate(row))
        except ValidationError:
            logger.exception(f"Invalid row: {i}.")

    return valid_rows


def validate_dataset(
    corpus: list[CorpusDoc], queries: list[Query], qrels: list[Qrel]
) -> tuple[list[CorpusDoc], list[Query], list[Qrel]]:
    """
    Remove rows that break the integrity of the dataset.

    Drops duplicate document IDs, query IDs and query-document pairs,
    then qrels that reference a missing query or document.
    """

    def drop_duplicates[T](rows: list[T], name: str, *fields: str) -> list[T]:
        """Keep the first row for each unique combination of fields."""
        get_key = attrgetter(*fields)
        unique = {}

        for row in rows:
            unique.setdefault(get_key(row), row)

        dropped = len(rows) - len(unique)
        if dropped:
            logging.warning(
                "Dropped %d rows with duplicates %s, from %s", dropped, fields, name
            )

        return list(unique.values())

    corpus_valid = drop_duplicates(corpus, "corpus", "id")
    queries_valid = drop_duplicates(queries, "queries", "id")
    qrels_unique = drop_duplicates(qrels, "qrels", "query_id", "corpus_id")

    query_ids = {q.id for q in queries_valid}
    doc_ids = {d.id for d in corpus_valid}

    qrels_valid = [
        r for r in qrels_unique if r.query_id in query_ids and r.corpus_id in doc_ids
    ]

    dropped = len(qrels_unique) - len(qrels_valid)
    if dropped:
        logging.warning("Dropped %d qrels with missing query or document", dropped)

    return corpus_valid, queries_valid, qrels_valid


def prepare_dataset(
    dataset: tuple[list[dict], list[dict], list[dict]],
) -> tuple[list[CorpusDoc], list[Query], list[Qrel]]:
    """
    Turn raw corpus, query and qrel rows into a clean dataset.

    Rows that don't match their Pydantic model are dropped first,
    then duplicates and qrels with missing references.
    """
    corpus_raw, queries_raw, qrels_raw = dataset

    return validate_dataset(
        filter_valid_rows(corpus_raw, CorpusDoc),
        filter_valid_rows(queries_raw, Query),
        filter_valid_rows(qrels_raw, Qrel),
    )

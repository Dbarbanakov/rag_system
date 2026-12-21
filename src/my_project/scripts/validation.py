import logging

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

config = ConfigDict(populate_by_name=True, extra="forbid")


class CorpusDoc(BaseModel):
    model_config = config

    id: int = Field(alias="_id", ge=0)
    title: str
    text: str = Field(min_length=1)

    @field_validator("title", "text")
    @classmethod
    def strip(cls, v: str) -> str:
        return v.strip()


class Query(BaseModel):
    model_config = config

    id: int = Field(alias="_id", ge=0)
    title: str
    text: str = Field(min_length=1)


class Qrel(BaseModel):
    model_config = config

    query_id: int = Field(alias="query-id", ge=0)
    corpus_id: int = Field(alias="corpus-id", ge=0)
    score: int = Field(ge=0)


def validate_rows(rows: list[dict], model: type[BaseModel]) -> list:
    valid_rows = []

    for i, row in enumerate(rows):
        try:
            valid_rows.append(model.model_validate(row))
        except ValidationError:
            logger.exception(f"Invalid row: {i}.")

    return valid_rows


def validate_dataset(
    corpus: list[CorpusDoc], queries: list[Query], qrels: list[Qrel]
) -> tuple:
    """
    - Every query has a unique ID.
    - Every document has a unique ID.
    - Every qrel references an existing query.
    - Every qrel references an existing document.
    - There are no duplicate query-document pairs.
    """

    # Unique docs
    doc_ids = [doc.id for doc in corpus]
    doc_ids_set = set(doc_ids)
    if len(doc_ids) > len(doc_ids_set):
        logging.error(
            f"Duplicates dropped from corpus: {len(doc_ids) - len(doc_ids_set)}"
        )
        corpus_valid = [doc for doc in corpus if doc.id in doc_ids_set]
    else:
        corpus_valid = corpus

    # Unique queries
    q_ids = [q.id for q in queries]
    q_ids_set = set(q_ids)
    if len(q_ids) > len(q_ids_set):
        logging.error(f"Duplicates dropped from queries: {len(q_ids) - len(q_ids_set)}")
        queries_valid = [q for q in queries if q.id in q_ids_set]
    else:
        queries_valid = queries

    # Unique relations
    qrel_ids = [(rel.query_id, rel.corpus_id) for rel in qrels]
    qrel_ids_set = set(qrel_ids)
    if len(qrel_ids) > len(qrel_ids_set):
        logging.error(
            f"Duplicates dropped from qrels: {len(qrel_ids) - len(qrel_ids_set)}"
        )
        qrels_unique = [qrel for qrel in qrels if qrel.query_id in qrel_ids_set]
    else:
        qrels_unique = qrels

    # Relation references existing queries and documents.
    qrels_valid = []
    for rel in qrels_unique:
        if rel.query_id not in q_ids_set:
            logging.error("relation not in queries", rel.query_id)
        elif rel.corpus_id not in doc_ids_set:
            logging.error("relation not in corpus", rel.corpus_id)
        else:
            qrels_valid.append(rel)

    return (corpus_valid, queries_valid, qrels_valid)


def valid_dataset(
    dataset: tuple[list, list, list],
) -> tuple[list[CorpusDoc], list[Query], list[Qrel]]:
    """
    Validate dataset:
     - each row is checked whether it matches a Pydantic model's data schema.
     - the dataset is checked as one - whether relations point to an existing ids
       and if there are duplicate rows.Both are dropped if present.
    """
    # 1. Load the data
    corpus_raw, queries_raw, qrels_raw = dataset

    # 2. Validate individual records
    corpus = validate_rows(corpus_raw, CorpusDoc)
    queries = validate_rows(queries_raw, Query)
    qrels = validate_rows(qrels_raw, Qrel)

    # 3. Validate relationships between datasets.
    return validate_dataset(corpus, queries, qrels)

from collections import defaultdict
from time import perf_counter

from datasets import load_dataset
from dotenv import load_dotenv

from my_project.config import DIR_DATASETS, read_json, to_json
from my_project.utils.validation import (
    CorpusDoc,
    Qrel,
    Query,
    validate_dataset,
    validate_rows,
)

load_dotenv()

start = perf_counter()

dataset_name = "scifact"
(DIR_DATASETS / dataset_name).mkdir(parents=True, exist_ok=True)


def get_corpus() -> list[dict]:
    corpus_file = DIR_DATASETS / dataset_name / "corpus.json"

    if corpus_file.is_file():
        corpus = read_json(corpus_file)
    else:
        corpus = list(load_dataset(f"BeIR/{dataset_name}", "corpus", split="corpus"))
        to_json(corpus, corpus_file)

    return corpus


def get_queries() -> list[dict]:
    queries_file = DIR_DATASETS / dataset_name / "queries.json"

    if queries_file.is_file():
        queries = read_json(queries_file)
    else:
        queries = list(load_dataset(f"BeIR/{dataset_name}", "queries", split="queries"))
        to_json(queries, queries_file)

    return queries


def get_relations() -> list[dict]:
    qrels_file = DIR_DATASETS / dataset_name / "qrels.json"

    # load the data
    if qrels_file.is_file():
        qrels = read_json(qrels_file)
    else:
        qrels = list(load_dataset(f"BeIR/{dataset_name}-qrels", split="test"))
        to_json(qrels, qrels_file)

    return qrels


def get_golden(relations: list[Qrel]) -> dict:
    """
    Maps query ids to relevant documents.

    Returns -> query_id: [doc1, doc2]
    """

    goldens = defaultdict(list)
    # append what is relevant
    for rel in relations:
        query_id, doc_id = rel.query_id, rel.corpus_id

        if rel.score == 1:
            goldens[str(query_id)].append(doc_id)

    return goldens


# 1. Load the data
corpus_raw = get_corpus()
qrels_raw = get_relations()
queries_raw = get_queries()


# 2. Validate individual records
corpus = validate_rows(corpus_raw, CorpusDoc)
queries = validate_rows(queries_raw, Query)
qrels = validate_rows(qrels_raw, Qrel)


# 3. Validate relationships between datasets.
# - Every query has a unique ID.
# - Every document has a unique ID.
# - Every qrel references an existing query.
# - Every qrel references an existing document.
# - There are no duplicate query-document pairs.


corpus_valid, queries_valid, qrels_valid = validate_dataset(corpus, queries, qrels)

CORPUS = corpus_valid

# Create Golden dataset from valid relations.
GOLDEN = get_golden(qrels_valid)

# Filter queries so they exist in the Golden dataset.
QUERIES = [q for q in queries_valid if q.id in GOLDEN]


if __name__ == "__main__":
    print("time to load the data: ", perf_counter() - start)
    print(f"Documents - {len(CORPUS)}")
    print(f"Queries - {len(QUERIES)}")
    print(f"Goldens - {len(GOLDEN)}")

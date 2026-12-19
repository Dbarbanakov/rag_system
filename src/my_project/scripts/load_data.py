from collections import defaultdict
from time import perf_counter
from typing import Any

from datasets import load_dataset
from dotenv import load_dotenv

from my_project.config import DIR_DATASETS, read_json, to_json

load_dotenv()

start = perf_counter()

dataset_name = "scifact"
(DIR_DATASETS / dataset_name).mkdir(parents=True, exist_ok=True)


def get_golden() -> dict:
    """
    Returns ->
        Query/Docs: mapping where each query id is mapped to a list of
        relevant document ids.
            -> query_id: [doc1, doc2]
    """
    qrels_file = DIR_DATASETS / dataset_name / "qrels.json"

    # load the data
    if qrels_file.is_file():
        qrels = read_json(qrels_file)
    else:
        qrels = list(load_dataset(f"BeIR/{dataset_name}-qrels")["test"])
        to_json(qrels, qrels_file)

    goldens = defaultdict(list)
    # append what is relevant
    for relation in qrels:
        query_id = str(relation["query-id"])
        corpus_id = relation["corpus-id"]
        score = relation["score"]

        if score == 1:
            goldens[query_id].append(corpus_id)

    return goldens


def get_corpus() -> list[dict[str, Any]]:
    corpus_file = DIR_DATASETS / dataset_name / "corpus.json"

    if corpus_file.is_file():
        corpus = read_json(corpus_file)
    else:
        corpus = list(load_dataset(f"BeIR/{dataset_name}", "corpus")["corpus"])
        to_json(corpus, corpus_file)

    if not isinstance(corpus, list):
        raise TypeError(
            f"Expected a list in {corpus_file}, got {type(corpus).__name__}"
        )

    return corpus


def get_queries() -> list[dict[str, Any]]:
    queries_file = DIR_DATASETS / dataset_name / "queries.json"

    if queries_file.is_file():
        queries = read_json(queries_file)
    else:
        queries = list(load_dataset(f"BeIR/{dataset_name}", "queries")["queries"])
        to_json(queries, queries_file)

    if not isinstance(queries, list):
        raise TypeError(
            f"Expected a list in {queries_file}, got {type(queries).__name__}"
        )

    # Return queries with relevant document mappings,
    # so they can be used for evaluation.
    return [q for q in queries if str(q["_id"]) in GOLDEN]


GOLDEN = get_golden()
CORPUS = get_corpus()
QUERIES = get_queries()

if __name__ == "__main__":
    print("time to load the data: ", perf_counter() - start)
    print(f"Number of queries - {len(QUERIES)}")
    print(f"Number of documents in the database - {len(CORPUS)}")

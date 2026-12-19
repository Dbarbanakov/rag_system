from collections import defaultdict
from time import perf_counter

import polars as pl
from datasets import load_dataset
from dotenv import load_dotenv

from my_project.config import DIR_DATASETS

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
        qrels = pl.read_json(qrels_file).to_dicts()
    else:
        qrels = list(load_dataset(f"BeIR/{dataset_name}-qrels")["test"])
        pl.DataFrame(list(qrels)).write_json(qrels_file)

    goldens = defaultdict(list)
    # append what is relevant
    for relation in qrels:
        query_id = str(relation["query-id"])
        corpus_id = relation["corpus-id"]
        score = relation["score"]

        if score == 1:
            goldens[query_id].append(corpus_id)

    return goldens


def get_corpus() -> list:
    corpus_file = DIR_DATASETS / dataset_name / "corpus.json"

    if corpus_file.is_file():
        corpus = pl.read_json(corpus_file).to_dicts()
    else:
        corpus = list(load_dataset(f"BeIR/{dataset_name}", "corpus")["corpus"])
        df_corpus = pl.DataFrame(list(corpus))
        df_corpus.write_json(corpus_file)

    return corpus


def get_queries() -> list:
    queries_file = DIR_DATASETS / dataset_name / "queries.json"

    if queries_file.is_file():
        queries = pl.read_json(queries_file).to_dicts()
    else:
        queries = list(load_dataset(f"BeIR/{dataset_name}", "queries")["queries"])
        pl.DataFrame(list(queries)).write_json(queries_file)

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

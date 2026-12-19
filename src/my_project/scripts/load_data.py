from collections import defaultdict
from time import perf_counter

from datasets import load_dataset
from dotenv import load_dotenv

from my_project.config import DIR_DATASETS, read_json, to_json
from my_project.utils.validation import CorpusDoc, Qrel, Query, validate_rows

load_dotenv()

start = perf_counter()

dataset_name = "scifact"
(DIR_DATASETS / dataset_name).mkdir(parents=True, exist_ok=True)


def get_corpus() -> list[dict]:
    corpus_file = DIR_DATASETS / dataset_name / "corpus.json"

    if corpus_file.is_file():
        corpus = read_json(corpus_file)
    else:
        corpus = list(load_dataset(f"BeIR/{dataset_name}", "corpus")["corpus"])
        to_json(corpus, corpus_file)

    return corpus


def get_queries() -> list[dict]:
    queries_file = DIR_DATASETS / dataset_name / "queries.json"

    if queries_file.is_file():
        queries = read_json(queries_file)
    else:
        queries = list(load_dataset(f"BeIR/{dataset_name}", "queries")["queries"])
        to_json(queries, queries_file)

    return queries


def get_relations() -> list[dict]:
    qrels_file = DIR_DATASETS / dataset_name / "qrels.json"

    # load the data
    if qrels_file.is_file():
        qrels = read_json(qrels_file)
    else:
        qrels = list(load_dataset(f"BeIR/{dataset_name}-qrels")["test"])
        to_json(qrels, qrels_file)

    return qrels


def get_golden(relations: list[Qrel]) -> dict:
    """
    Maps query ids to relevant documents.

    Returns -> query_id: [doc1, doc2]
    """

    goldens = defaultdict(list)
    # append what is relevant
    for relation in relations:
        query_id = str(relation.query_id)
        corpus_id = relation.corpus_id
        score = relation.score

        if score == 1:
            goldens[query_id].append(corpus_id)

    return goldens


# ----------
corpus_raw = get_corpus()

corpus_unique = []
for doc in corpus_raw:
    if doc not in corpus_unique:
        corpus_unique.append(doc)

CORPUS = validate_rows(corpus_unique, CorpusDoc)

print(
    f"Corpus - valid: {len(CORPUS)},",
    f"duplicates: {len(corpus_raw) - len(corpus_unique)}",
    f"invalid: {len(corpus_raw) - len(CORPUS)}",
)

# ----------
qrels_raw = get_relations()

qrels_unique = []
for qrel in qrels_raw:
    if qrel not in qrels_unique:
        qrels_unique.append(qrel)

qrels = validate_rows(qrels_unique, Qrel)
print(
    f"Relations - valid: {len(qrels)},",
    f"duplicates: {len(qrels_raw) - len(qrels_unique)}",
    f"invalid: {len(qrels_raw) - len(qrels)}",
)

# ----------
GOLDEN = get_golden(qrels)

# ----------
queries_raw = get_queries()

# Queries with relevant document mappings, will be used for evaluation.
queries_unique = [q for q in queries_raw if str(q["_id"]) in GOLDEN]

QUERIES = validate_rows(queries_unique, Query)

print(
    f"Queries - valid: {len(QUERIES)},",
    f"not in golden: {len(queries_raw) - len(queries_unique)}",
    f"invalid: {len(queries_unique) - len(QUERIES)}",
)

print(f"Goldens - {len(GOLDEN)}")

if __name__ == "__main__":
    print("time to load the data: ", perf_counter() - start)

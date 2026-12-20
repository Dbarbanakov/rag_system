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
        print(f"Duplicates dropped from corpus: {len(doc_ids) - len(doc_ids_set)}")
        corpus_valid = [doc for doc in corpus if doc.id in doc_ids_set]
    else:
        corpus_valid = corpus

    # Unique queries
    q_ids = [q.id for q in queries]
    q_ids_set = set(q_ids)
    if len(q_ids) > len(q_ids_set):
        print(f"Duplicates dropped from queries: {len(q_ids) - len(q_ids_set)}")
        queries_valid = [q for q in queries if q.id in q_ids_set]
    else:
        queries_valid = queries

    # Unique relations
    qrel_ids = [(rel.query_id, rel.corpus_id) for rel in qrels]
    qrel_ids_set = set(qrel_ids)
    if len(qrel_ids) > len(qrel_ids_set):
        print(f"Duplicates dropped from qrels: {len(qrel_ids) - len(qrel_ids_set)}")
        qrels_unique = [qrel for qrel in qrels if qrel.query_id in qrel_ids_set]
    else:
        qrels_unique = qrels

    # Relation references existing queries and documents.
    qrels_valid = []
    for rel in qrels_unique:
        if str(rel.query_id) not in q_ids_set:
            print("relation not in queries", rel.query_id)
        elif str(rel.corpus_id) not in doc_ids_set:
            print("relation not in corpus", rel.corpus_id)
        else:
            qrels_valid.append(rel)

    return (corpus_valid, queries_valid, qrels_valid)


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

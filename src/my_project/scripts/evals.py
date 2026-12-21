import logging
from collections import defaultdict
from pathlib import Path

DIR_EVALUATIONS = Path.cwd() / "data" / "evaluations"
DIR_EVALUATIONS.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)


def evaluate_retrieval(rows: list[dict], k: int, golden) -> dict:
    evals = defaultdict(float)

    # for row in df.iter_rows():
    for row in rows:
        query_id = row["query_id"]
        doc_ids = row["documents"]

        gold_doc_ids = golden[query_id]

        evals["Recall"] += recall_k(k, doc_ids, gold_doc_ids)
        evals["Precision"] += precision_k(k, doc_ids, gold_doc_ids)
        evals["MRR"] += mrr_k(k, doc_ids, gold_doc_ids)

    # convert each metric from sum to mean
    for k, v in evals.items():
        evals[k] = round(v / len(rows), 3)

    return evals


# metrics
def recall_k(k: int, docs: list[int], golden_docs: list[int]) -> float:
    return len(set(golden_docs) & set(docs[:k])) / len(golden_docs)


def precision_k(k: int, docs: list[int], golden_docs: list[int]) -> float:
    return len(set(golden_docs).intersection(set(docs[:k]))) / k


def mrr_k(k: int, docs: list[int], golden_docs: list[int]) -> float:
    for i, doc in enumerate(docs[:k], start=1):
        if doc in golden_docs:
            return 1 / i
    return 0

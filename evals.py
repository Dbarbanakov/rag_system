from collections import defaultdict

import polars as pl
from qdrant_client import QdrantClient

from load_data import GOLDEN
from main import dense_df, hybrid_df, sparse_df


def recall_k(k: int, docs: list, golden_docs: list) -> float:
    return len(set(golden_docs) & set(docs[:k])) / len(golden_docs)


def precision_k(k: int, docs: list, golden_docs: list) -> float:
    return len(set(golden_docs).intersection(set(docs[:k]))) / k


def mrr_k(k: int, docs: list, golden_docs: list) -> float:
    for i, doc in enumerate(docs[:k], start=1):
        if doc in golden_docs:
            return 1 / i
    return 0


def get_metrics_k(k: int, df: pl.DataFrame) -> defaultdict:
    metrics = defaultdict(float)

    for row in df.iter_rows():
        query_id = str(row[0])
        doc_ids = row[1]

        gold_doc_ids = GOLDEN[query_id]

        metrics["recall"] += recall_k(k, doc_ids, gold_doc_ids)
        metrics["precision"] += precision_k(k, doc_ids, gold_doc_ids)
        metrics["mrr"] += mrr_k(k, doc_ids, gold_doc_ids)

    for k, v in metrics.items():
        metrics[k] = round(v / df.height, 3)

    return metrics


def print_metrics(metrics_dics: dict) -> None:
    for metric, value in metrics_dics.items():
        print(f" - {metric.title()}: {value}")


def evaluate_results(k: int, df: pl.DataFrame, name: str) -> None:
    print(f"\n{name.title()} Retrieval Evaluation @ {k}:")

    evals = get_metrics_k(k, df)

    print_metrics(evals)


try:
    client = QdrantClient(path="db")

    dfs = {
        "dense": dense_df,
        "sparse": sparse_df,
        "hybrid": hybrid_df,
    }

    for k in [5, 10, 20]:
        for name, df in dfs.items():
            evaluate_results(k, df, name)


except Exception as e:
    print(f"Evaluations failed due to - {e}")

finally:
    client.close()

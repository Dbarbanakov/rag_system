from collections import defaultdict

import polars as pl
from qdrant_client import QdrantClient

from data.scifact.load_data import GOLDEN
from main import dense_df, hybrid_df, sparse_df


def recall_k(k: int, docs: list, gold: list) -> float:

    return len(set(gold) & set(docs[:k])) / len(gold)


def precision_k(k: int, docs: list, gold: list) -> float:

    return len(set(gold).intersection(set(docs[:k]))) / k


def mrr_k(k: int, docs: list, gold: list) -> float:
    for i, doc in enumerate(docs[:k], start=1):
        if doc in gold:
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
        print(f"    {metric} - {value}")


try:
    client = QdrantClient(path="db")

    k = 10
    for name, df in {
        "dense": dense_df,
        "sparse": sparse_df,
        "hybrid": hybrid_df,
    }.items():
        print(f"\n{name.title()} Retrieval Evaluation @ {k}:")
        evals = get_metrics_k(k, df)
        print_metrics(evals)

    # eval_dense_10 = get_metrics_k(k, dense_df)
    # eval_sparse_10 = get_metrics_k(k, sparse_df)
    # eval_hybrid_10 = get_metrics_k(k, hybrid_df)

    # print(f"\nDense Retrieval Evaluation @ {k}:")
    # print_metrics(eval_dense_10)

    # print(f"\nSparse Retrieval Evaluation @ {k}:")
    # print_metrics(eval_sparse_10)

    # print(f"\nHybrid Search Evaluation @ {k}:")
    # print_metrics(eval_hybrid_10)

    k = 5
    eval_dense_5 = get_metrics_k(k, dense_df)
    eval_sparse_5 = get_metrics_k(k, sparse_df)
    eval_hybrid_5 = get_metrics_k(k, hybrid_df)

    print(f"\nDense Retrieval Evaluation @ {k}:")
    print_metrics(eval_dense_5)

    print(f"\nSparse Retrieval Evaluation @ {k}:")
    print_metrics(eval_sparse_5)

    print(f"\nHybrid Search Evaluation @ {k}:")
    print_metrics(eval_hybrid_5)

except Exception as e:
    print(f"Evaluations failed due to - {e}")

finally:
    client.close()

import polars as pl
from qdrant_client import QdrantClient

from data.scifact.load_data import GOLDEN
from main import dense_df, hybrid_df, sparse_df


def recall_k(k: int, df: pl.DataFrame) -> float:
    total = 0

    for row in df.iter_rows():
        query_id = row[0]
        doc_ids = set(row[1][:k])

        gold_doc_ids = set(GOLDEN[str(query_id)])

        recall = len(gold_doc_ids.intersection(doc_ids)) / len(gold_doc_ids)
        total += recall

    return round(total / df.height, 3)


def precision_k(k: int, df: pl.DataFrame) -> float:
    total = 0

    for row in df.iter_rows():
        query_id = row[0]
        doc_ids = set(row[1][:k])

        gold_doc_ids = set(GOLDEN[str(query_id)])

        precision = len(gold_doc_ids.intersection(doc_ids)) / k
        total += precision

    return round(total / df.height, 3)


def mrr_k(k: int, df: pl.DataFrame) -> float:
    total = 0
    for row in df.iter_rows():
        query_id = row[0]
        doc_ids = row[1][:k]

        gold_doc_ids = GOLDEN[str(query_id)]

        mrr = 0
        for i, doc in enumerate(doc_ids, start=1):
            if doc in gold_doc_ids:
                mrr = 1 / i
                break

        total += mrr

    return round(total / df.height, 3)


try:
    client = QdrantClient(path="db")

    k = 10

    dense_recall = recall_k(k, dense_df)
    sparse_recall = recall_k(k, sparse_df)
    hybrid_recall = recall_k(k, hybrid_df)

    print(f"Recall@{k}: Dense Retrieval - {dense_recall:.3f}")
    print(f"Recall@{k}: Sparse Retrieval - {sparse_recall:.3f}")
    print(f"Recall@{k}: Hybrid Search - {hybrid_recall:.3f}")

    k = 5

    dense_precision = precision_k(k, dense_df)
    sparse_precision = precision_k(k, sparse_df)
    hybrid_precision = precision_k(k, hybrid_df)

    print(f"Precision@{k}: Dense Retrieval - {dense_precision:.3f}")
    print(f"Precision@{k}: Sparse Retrieval - {sparse_precision:.3f}")
    print(f"Precision@{k}: Hybrid Search - {hybrid_precision:.3f}")

    k = 10

    dense_mrr = recall_k(k, dense_df)
    sparse_mrr = recall_k(k, sparse_df)
    hybrid_mrr = recall_k(k, hybrid_df)

    print(f"MRR@{k}: Dense Retrieval - {dense_mrr:.3f}")
    print(f"MRR@{k}: Sparse Retrieval - {sparse_mrr:.3f}")
    print(f"MRR@{k}: Hybrid Search - {hybrid_mrr:.3f}")


except Exception as e:
    print(f"Evaluations failed due to - {e}")

finally:
    client.close()

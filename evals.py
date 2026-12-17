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


try:
    client = QdrantClient(path="db")

    k = 5

    dense_recall = recall_k(k, dense_df)
    sparse_recall = recall_k(k, sparse_df)
    hybrid_recall = recall_k(k, hybrid_df)

    print(f"Recall@{k}: Dense Retrieval - {dense_recall:.3f}")
    print(f"Recall@{k}: Sparse Retrieval - {sparse_recall:.3f}")
    print(f"Recall@{k}: Hybrid Search - {hybrid_recall:.3f}")


except Exception as e:
    print(f"Evaluations failed due to - {e}")

finally:
    client.close()

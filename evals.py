from collections.abc import Callable

from qdrant_client import QdrantClient
from tqdm import tqdm

from data.scifact.load_data import questions, relations
from searches import dense_retrieval, hybrid_search, sparse_retrieval


def recall_n(n: int, retrieval: Callable[[dict, QdrantClient, int], list]):
    total = 0

    for query in tqdm(questions):
        results = retrieval(query, client, n)

        ids = [p.payload["id"] for p in results]
        answers_ids = relations[str(query["_id"])]

        check = [a for a in answers_ids if a in ids]
        total += len(check) / len(answers_ids)

    return total / len(questions)


try:
    client = QdrantClient(path="db")

    recall_10_dense = recall_n(10, dense_retrieval)
    recall_20_dense = recall_n(20, dense_retrieval)

    print(f"\nRecall@10 Dense Retrieval: {recall_10_dense:.3f}")
    print(f"\nRecall@20 Dense Retrieval: {recall_20_dense:.3f}")

    recall_10_sparse = recall_n(10, sparse_retrieval)
    recall_20_sparse = recall_n(20, sparse_retrieval)

    print(f"\nRecall@10 Sparse Retrieval: {recall_10_sparse:.3f}")
    print(f"\nRecall@20 Sparse Retrieval: {recall_20_sparse:.3f}")

    recall_10_hybrid = recall_n(10, hybrid_search)
    recall_20_hybrid = recall_n(20, hybrid_search)

    print(f"\nRecall@10 Hybrid Search: {recall_10_hybrid:.3f}")
    print(f"\nRecall@20 Hybrid Search: {recall_20_hybrid:.3f}")


finally:
    client.close()

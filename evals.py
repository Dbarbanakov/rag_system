from collections.abc import Callable

from qdrant_client import QdrantClient
from tqdm import tqdm

from data.scifact.load_data import golden, queries
from searches import dense_retrieval, hybrid_search, sparse_retrieval


def recall_k(
    k: int,
    client: QdrantClient,
    retrieval: Callable[[dict, QdrantClient, int], list],
) -> float:
    """
    How it works:
    For each query -> Create two sets ->
     - one from document ids from the retrieval
     - one from relevant document ids from the golden set.
    Get the intersection of both sets, which length will represent the number of
    documents, which exist both in the retrieval and the golden.
    Divide that length with the length of ids from the golden dataset and that is
    the recall for that single query.
    """
    total = 0

    for query in tqdm(queries):
        docs = retrieval(query, client, k)

        doc_ids = set([doc.payload["id"] for doc in docs])
        golden_ids = set(golden[str(query["_id"])])

        #
        recall = len(golden_ids.intersection(doc_ids)) / len(golden_ids)
        total += recall

    return total / len(queries)


try:
    client = QdrantClient(path="db")

    recall_10_dense = recall_k(10, client, dense_retrieval)
    recall_20_dense = recall_k(20, client, dense_retrieval)

    print(f"\nRecall@10 Dense Retrieval: {recall_10_dense:.3f}")
    print(f"\nRecall@20 Dense Retrieval: {recall_20_dense:.3f}")

    recall_10_sparse = recall_k(10, client, sparse_retrieval)
    recall_20_sparse = recall_k(20, client, sparse_retrieval)

    print(f"\nRecall@10 Sparse Retrieval: {recall_10_sparse:.3f}")
    print(f"\nRecall@20 Sparse Retrieval: {recall_20_sparse:.3f}")

    recall_10_hybrid = recall_k(10, client, hybrid_search)
    recall_20_hybrid = recall_k(20, client, hybrid_search)

    print(f"\nRecall@10 Hybrid Search: {recall_10_hybrid:.3f}")
    print(f"\nRecall@20 Hybrid Search: {recall_20_hybrid:.3f}")

except Exception as e:
    print(f"Evaluations failed due to - {e}")

finally:
    client.close()

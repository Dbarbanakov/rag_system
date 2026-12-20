from collections.abc import Callable
from time import perf_counter

from qdrant_client import QdrantClient
from tqdm import tqdm

from my_project.utils.validation import Query


def get_results(
    queries: list[Query], retrieval: Callable[[Query, QdrantClient, int], list], k: int
) -> list[dict]:
    client = QdrantClient(path="data/db")

    rows = []
    for query in tqdm(queries):
        start = perf_counter()
        docs = retrieval(query, client, k)
        latency = int((perf_counter() - start) * 1000)

        rows.append(
            {
                "query_id": query.id,
                "documents": [int(doc.payload["id"]) for doc in docs],
                "latency": latency,
            }
        )

    client.close()

    return rows

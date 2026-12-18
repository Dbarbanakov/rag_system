from collections.abc import Callable
from time import perf_counter

from qdrant_client import QdrantClient
from tqdm import tqdm

from my_project.scripts.load_data import QUERIES


def get_results(
    retrieval: Callable[[dict, QdrantClient, int], list], k: int = 20
) -> list:
    client = QdrantClient(path="data/db")

    rows = []
    for query in tqdm(QUERIES):
        start = perf_counter()
        docs = retrieval(query, client, k)
        latency = int((perf_counter() - start) * 1000)

        rows.append(
            {
                "query_id": query["_id"],
                "documents": [doc.payload["id"] for doc in docs],
                "latency": latency,
            }
        )

    client.close()

    return rows


try:
    print(f"Started executing {__name__}.")

    # if __name__ == "__main__":
    # for name, retrieval in RETRIEVALS.items():
    #     print(results_to_df(retrieval, name))


except Exception as e:
    print(f"Main failed due to - {e}")

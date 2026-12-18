from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import polars as pl
from qdrant_client import QdrantClient
from tqdm import tqdm

from my_project.scripts.load_data import QUERIES
from my_project.utils.retrievals import RETRIEVALS

DF_SCHEMA = {
    "query_id": pl.UInt32,
    "documents": pl.List(pl.UInt32),
    "latency": pl.UInt32,
}


def results_to_df(retrieval: Callable[[dict, QdrantClient, int], list]) -> pl.DataFrame:

    # extract the name of the retrieval - dense_retrieval -> dense
    name = getattr(retrieval, "__name__", "default").split("_")[0]
    file = Path.cwd() / "data" / "retrievals" / f"{name}_20.parquet"
    file.parent.mkdir(parents=True, exist_ok=True)

    if file.exists():
        df = pl.read_parquet(file)
    else:
        rows = get_results(retrieval)
        df = pl.DataFrame(rows, schema=DF_SCHEMA)
        df.write_parquet(file)

    return df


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


def print_retrievals():
    for retrieval in RETRIEVALS.values():
        print(results_to_df(retrieval))


try:
    print(f"Started executing {__name__}.")

    if __name__ == "__main__":
        print_retrievals()


except Exception as e:
    print(f"Main failed due to - {e}")

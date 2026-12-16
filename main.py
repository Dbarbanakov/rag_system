from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import polars as pl
from qdrant_client import QdrantClient
from tqdm import tqdm

from data.scifact.load_data import QUERIES
from searches import dense_retrieval, hybrid_search, sparse_retrieval

RESULTS_DIR = Path(__file__).parent / "results"
SCHEMA = {
    "query_id": pl.UInt32,
    "documents": pl.List(pl.UInt32),
    "latency": pl.Float32,
}


def retrieve(
    retrieval: Callable[[dict, QdrantClient, int], list],
    client: QdrantClient,
    limit: int,
) -> list:
    """Extract the ids of the retrieved documents from a performed retrieval."""

    rows = []
    for query in tqdm(QUERIES):
        start = perf_counter()
        docs = retrieval(query, client, limit)
        latency = round((perf_counter() - start) * 1000)

        doc_ids = [doc.payload["id"] for doc in docs]

        rows.append(
            {"query_id": query["_id"], "documents": doc_ids, "latency": latency}
        )

    return rows


def to_parquet(retrieval):
    file = RESULTS_DIR / f"{retrieval.__name__}_20.parquet"

    if not file.exists():
        top_20 = retrieve(retrieval, client, 20)
        df = pl.DataFrame(top_20, schema=SCHEMA)
        df.write_parquet(file)

    else:
        df = pl.read_parquet(file)

    return df


try:
    client = QdrantClient(path="db")

    if not RESULTS_DIR.exists():
        RESULTS_DIR.mkdir()

    dense_df = to_parquet(dense_retrieval)
    sparse_df = to_parquet(sparse_retrieval)
    hybrid_df = to_parquet(hybrid_search)

    # print(dense_df.select(pl.col("latency")).mean())
    # print(sparse_df.select(pl.col("latency")).mean())
    # print(hybrid_df.select(pl.col("latency")).mean())

    print(dense_df)
    print(sparse_df)
    print(hybrid_df)


except Exception as e:
    print(f"Main failed due to - {e}")

finally:
    client.close()

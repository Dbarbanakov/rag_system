# /// script
# requires-python = ">=3.14"
# dependencies = []
# ///
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import polars as pl
from qdrant_client import QdrantClient
from tqdm import tqdm

from data.scifact.load_data import queries
from searches import dense_retrieval, hybrid_search, sparse_retrieval

results_dir = Path(__file__).parent / "results"


def get_df(retrieval: str, rows: list) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "query_id": pl.UInt32,
            retrieval: pl.List(pl.UInt32),
            "latency": pl.Float32,
        },
    )


def retrieve(
    retrieval: Callable[[dict, QdrantClient, int], list],
    client: QdrantClient,
    limit: int,
) -> list:
    """Extract the ids of the retrieved documents from a performed retrieval."""

    rows = []
    for query in tqdm(queries):
        start = perf_counter()
        docs = retrieval(query, client, limit)
        latency = (perf_counter() - start) * 1000

        doc_ids = [doc.payload["id"] for doc in docs]

        rows.append(
            {"query_id": query["_id"], retrieval.__name__: doc_ids, "latency": latency}
        )

    return rows


def to_parquet(retrieval):
    if not (results_dir / f"{retrieval.__name__}_20.parquet").exists():
        top_20 = retrieve(retrieval, client, 20)
        df = get_df(retrieval.__name__, top_20)
        df.write_parquet(results_dir / f"{retrieval.__name__}_20.parquet")
    else:
        df = pl.read_parquet(results_dir / f"{retrieval.__name__}_20.parquet")
    return df


try:
    client = QdrantClient(path="db")

    if not results_dir.exists():
        results_dir.mkdir()

    dense_df = to_parquet(dense_retrieval)
    sparse_df = to_parquet(sparse_retrieval)
    hybrid_df = to_parquet(hybrid_search)

    print(dense_df.select(pl.col("latency")).mean())
    print(sparse_df.select(pl.col("latency")).mean())
    print(hybrid_df.select(pl.col("latency")).mean())


except Exception as e:
    print(f"Main failed due to - {e}")

finally:
    client.close()

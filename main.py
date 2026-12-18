from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import polars as pl
from qdrant_client import QdrantClient
from tqdm import tqdm

from load_data import QUERIES
from utils.config import DF_SCHEMA
from utils.searches import dense_retrieval, hybrid_search, sparse_retrieval


def get_df(
    retrieval: Callable[[dict, QdrantClient, int], list],
    k: int = 20,
):
    """
    How it works:
    Create the filename, where the dataframe should exist based on the retrieval,
    each retrieval lives in different file.
    Check if that file exists,
        if it does:
            load it into a df -> return that df
        else:
            Run the retrieval for each query, store the result in a list, create a df
            from that list, save to file -> return the df.

    Idea: Store the results from the retrieval in a file for calculating metrics,
          that way both can be done separately.
    """
    retrieval_name = getattr(retrieval, "__name__", "default").split("_")[0]
    file = Path.cwd() / "results" / "retrievals" / f"{retrieval_name}_20.parquet"

    if file.exists():
        df = pl.read_parquet(file)
    else:
        rows = []
        client = QdrantClient(path="db")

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

        df = pl.DataFrame(rows, schema=DF_SCHEMA)
        df.write_parquet(file, mkdir=True)

    return df


try:
    dense_df = get_df(dense_retrieval)
    sparse_df = get_df(sparse_retrieval)
    hybrid_df = get_df(hybrid_search)

    if __name__ == "__main__":
        print(dense_df)
        print(sparse_df)
        print(hybrid_df)


except Exception as e:
    print(f"Main failed due to - {e}")

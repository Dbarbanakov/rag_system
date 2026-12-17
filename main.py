from collections.abc import Callable
from time import perf_counter

import polars as pl
from qdrant_client import QdrantClient
from tqdm import tqdm

from load_data import QUERIES
from searches import dense_retrieval, hybrid_search, sparse_retrieval
from utils import DF_SCHEMA, RESULTS_DIR


def get_df(
    retrieval: Callable[[dict, QdrantClient, int], list],
    client: QdrantClient,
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

    def get_rows() -> list[dict]:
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
        return rows

    file = RESULTS_DIR / f"{getattr(retrieval, '__name__', 'retrieval')}_20.parquet"

    if file.exists():
        df = pl.read_parquet(file)
    else:
        rows = get_rows()
        df = pl.DataFrame(rows, schema=DF_SCHEMA)
        df.write_parquet(file, mkdir=True)

    return df


try:
    client = QdrantClient(path="db")

    dense_df = get_df(dense_retrieval, client)
    sparse_df = get_df(sparse_retrieval, client)
    hybrid_df = get_df(hybrid_search, client)

    if __name__ == "__main__":
        print(dense_df)
        print(sparse_df)
        print(hybrid_df)


except Exception as e:
    print(f"Main failed due to - {e}")

finally:
    client.close()

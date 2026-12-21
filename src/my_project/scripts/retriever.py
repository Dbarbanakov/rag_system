import logging
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

from qdrant_client import QdrantClient
from tqdm import tqdm

from my_project.db_scripts.retrievals import RETRIEVALS
from my_project.scripts.validation import Query
from my_project.utils.helpers import to_json

DIR_RETRIEVALS = Path.cwd() / "data" / "retrievals"
DIR_RETRIEVALS.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)


def query_db(
    queries: list[Query],
    retrieval: Callable[[Query, QdrantClient, int], list],
    k: int = 20,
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


def retrieve(queries: list[Query]):
    """
    Check the files in the directory with saved results from querying the database,
    if one of the following records *** dense, sparse, hybrid *** is missing ->
    query the database -> save the results in JSON format.
    """

    # list comprehension turns eg: ...dir/to/file/dense_20.py -> dense
    dir_filenames = [file.stem.split("_")[0] for file in DIR_RETRIEVALS.iterdir()]

    for name, retrieval in RETRIEVALS.items():
        if name not in dir_filenames:
            result = query_db(queries, retrieval)
            to_json(result, DIR_RETRIEVALS / f"{name}_20.json")

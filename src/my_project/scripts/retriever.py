import logging
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

from qdrant_client import QdrantClient
from tqdm import tqdm

from my_project.db_scripts.retrievals import RETRIEVALS
from my_project.scripts.validation import Query
from my_project.utils.helpers import read_json, to_json

DIR_RETRIEVALS = Path.cwd() / "data" / "retrievals"
DIR_RETRIEVALS.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)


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


def check_retrieval(name: str, k: int) -> str:
    for file in DIR_RETRIEVALS.iterdir():
        file_name, top_k = file.stem.split("_")
        if k > int(top_k):
            # Trying to get top k elements from a table with less rows than k.
            logger.warning(
                "k used for evaluation is greater than k used for retrieval."
            )
        if file_name == name:
            return "success"

    # When there is no file pointing to such retrieve
    # and the number of retrieved results is greater than or equal to k.
    return "retrieve"


def do_stuff(queries: list[Query], k: int) -> list[tuple[str, list[dict]]]:

    rows_list = []

    for name, retrieval in RETRIEVALS.items():
        retriever_file = DIR_RETRIEVALS / f"{name}_20.json"

        retrieval_status = check_retrieval(name, k)

        if retrieval_status == "retrieve":
            rows = get_results(queries, retrieval, 20)
            to_json(rows, retriever_file)

        else:
            rows = read_json(retriever_file)

        rows_list.append((name, rows))

    return rows_list

from functools import wraps

from qdrant_client import QdrantClient
from qdrant_client.models import Document, Fusion, FusionQuery, Prefetch
from tqdm import tqdm

dense_model = "BAAI/bge-small-en-v1.5"
sparse_model = "Qdrant/bm25"


def evaluate_queries(desc: str = "Processing", reducer=sum):
    """
    How the decorator works:
    Loop over queries -> call the retrieve function on each query.
    Trim the retrieved points to the number of expected answers, that way we can sort
    both lists of ids and compare for an exact match,
    then append the bool to a list and return the sum of it.
    So we can get the number of times there is an exact match between output and
    expected result.

    sum([True, True, False, False, True]) = 2

    The idea behind the reducer is that we can apply it to get a different metric ->
    reducer = lambda r: sum(r) / len(r)
    """

    def decorator(func):
        @wraps(func)
        def wrapper(queries, answers, client):
            # (*args, **kwargs) are intentionally omitted from the wrapper / func().
            # Functions have to be called in that specific order of args
            # since we're using args from the function call inside the wrapper.
            results = []

            for q in tqdm(queries, desc=desc):
                answer_ids = answers[q["_id"]]

                points = func(q, client)

                res_ids = [p.payload.get("id") for p in points]

                # res_ids get trimmed before sorting, because each retrieval returns
                # 10 points and the number of answers that we should verify upon is less
                # than than, so trimming => len(answer_ids) == len(res_ids)
                results.append(sorted(answer_ids) == sorted(res_ids[: len(answer_ids)]))

            return reducer(results)

        return wrapper

    return decorator


@evaluate_queries(desc="Dense Retrieval: ")
def dense_retrieval(q: dict, client: QdrantClient) -> list:
    return client.query_points(
        collection_name="scifact",
        query=Document(text=q["text"], model=dense_model),
        using="dense",
        limit=10,
        with_payload=True,
    ).points


@evaluate_queries(desc="Sparse Retrieval: ")
def sparse_retrieval(q: dict, client: QdrantClient) -> list:
    return client.query_points(
        collection_name="scifact",
        query=Document(text=q["text"], model=sparse_model),
        using="sparse",
        limit=10,
        with_payload=True,
    ).points


@evaluate_queries(desc="Hybrid Search: ")
def hybrid_search(q: dict, client: QdrantClient) -> list:
    return client.query_points(
        collection_name="scifact",
        prefetch=[
            Prefetch(
                query=Document(text=q["text"], model=dense_model),
                using="dense",
                limit=10,
            ),
            Prefetch(
                query=Document(text=q["text"], model=sparse_model),
                using="sparse",
                limit=10,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=5,
        with_payload=True,
    ).points


def hybrid_plain(q: dict, client: QdrantClient) -> list:
    return client.query_points(
        collection_name="scifact",
        prefetch=[
            Prefetch(
                query=Document(text=q["text"], model=dense_model),
                using="dense",
                limit=10,
            ),
            Prefetch(
                query=Document(text=q["text"], model=sparse_model),
                using="sparse",
                limit=10,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=10,
        with_payload=True,
    ).points


def dense_plain(q: dict, client: QdrantClient, limit: int) -> list:
    return client.query_points(
        collection_name="scifact",
        query=Document(text=q["text"], model=dense_model),
        using="dense",
        limit=limit,
        with_payload=True,
    ).points

from qdrant_client import QdrantClient
from qdrant_client.models import Document, Fusion, FusionQuery, Prefetch

from my_project.config import DENSE_MODEL, SPARSE_MODEL
from my_project.utils.validation import Query


def dense_retrieval(q: Query, client: QdrantClient, k: int) -> list:
    return client.query_points(
        collection_name="scifact",
        query=Document(text=q.text, model=DENSE_MODEL),
        using="dense",
        limit=k,
        with_payload=True,
    ).points


def sparse_retrieval(q: Query, client: QdrantClient, k: int) -> list:
    return client.query_points(
        collection_name="scifact",
        query=Document(text=q.text, model=SPARSE_MODEL),
        using="sparse",
        limit=k,
        with_payload=True,
    ).points


def hybrid_search(q: Query, client: QdrantClient, k: int) -> list:
    return client.query_points(
        collection_name="scifact",
        prefetch=[
            Prefetch(
                query=Document(text=q.text, model=DENSE_MODEL),
                using="dense",
                limit=k * 2,
            ),
            Prefetch(
                query=Document(text=q.text, model=SPARSE_MODEL),
                using="sparse",
                limit=k * 2,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=k,
        with_payload=True,
    ).points


RETRIEVALS = {
    "dense": dense_retrieval,
    "sparse": sparse_retrieval,
    "hybrid": hybrid_search,
}

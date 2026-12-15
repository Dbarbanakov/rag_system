from qdrant_client import QdrantClient
from qdrant_client.models import Document, Fusion, FusionQuery, Prefetch

dense_model = "BAAI/bge-small-en-v1.5"
sparse_model = "Qdrant/bm25"


def dense_retrieval(q: dict, client: QdrantClient, limit: int) -> list:
    return client.query_points(
        collection_name="scifact",
        query=Document(text=q["text"], model=dense_model),
        using="dense",
        limit=limit,
        with_payload=True,
    ).points


def sparse_retrieval(q: dict, client: QdrantClient, limit: int) -> list:
    return client.query_points(
        collection_name="scifact",
        query=Document(text=q["text"], model=sparse_model),
        using="sparse",
        limit=limit,
        with_payload=True,
    ).points


def hybrid_search(q: dict, client: QdrantClient, limit: int) -> list:
    return client.query_points(
        collection_name="scifact",
        prefetch=[
            Prefetch(
                query=Document(text=q["text"], model=dense_model),
                using="dense",
                limit=limit * 2,
            ),
            Prefetch(
                query=Document(text=q["text"], model=sparse_model),
                using="sparse",
                limit=limit * 2,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=limit,
        with_payload=True,
    ).points

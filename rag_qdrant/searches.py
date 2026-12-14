from qdrant_client import QdrantClient
from qdrant_client.models import Document, Fusion, FusionQuery, Prefetch
from tqdm import tqdm

dense_model = "BAAI/bge-small-en-v1.5"
colbert_model = "colbert-ir/colbertv2.0"
sparse_model = "Qdrant/bm25"


def dense_search(queries: list[dict], answers: dict, client: QdrantClient) -> int:
    matches = 0

    for q in tqdm(queries, desc="Querying the database."):
        # Set the limit of the query to the number of answers.
        answer_ids = answers[q["_id"]]
        limit = len(answer_ids)

        result = client.query_points(
            collection_name="test_db",
            query=Document(text=q["text"], model=dense_model),
            using="dense",
            limit=limit,
            with_payload=True,
        ).points

        result_ids = [item.payload["id"] for item in result if item.payload]

        if sorted(answer_ids) == sorted(result_ids):
            matches += 1

    return matches


def sparse_search(queries: list[dict], answers: dict, client: QdrantClient) -> int:
    matches = 0

    for q in tqdm(queries, desc="Querying the database."):
        # Set the limit of the query to the number of answers.
        answer_ids = answers[q["_id"]]
        limit = len(answer_ids)

        result = client.query_points(
            collection_name="test_db",
            query=Document(text=q["text"], model=sparse_model),
            using="sparse",
            limit=limit,
            with_payload=True,
        ).points

        result_ids = [item.payload["id"] for item in result if item.payload]

        if sorted(answer_ids) == sorted(result_ids):
            matches += 1

    return matches


def hybrid_search(queries: list[dict], answers: dict, client: QdrantClient) -> int:
    matches = 0

    for q in tqdm(queries, desc="Querying the database."):
        # Set the limit of the query to the number of answers.
        answer_ids = answers[q["_id"]]
        limit = len(answer_ids)

        result = client.query_points(
            collection_name="test_db",
            prefetch=[
                Prefetch(
                    query=Document(text=q["text"], model=dense_model),
                    using="dense",
                    limit=limit,
                ),
                Prefetch(
                    query=Document(text=q["text"], model=sparse_model),
                    using="sparse",
                    limit=limit,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=limit,
            with_payload=True,
        ).points

        result_ids = [item.payload["id"] for item in result if item.payload]

        if sorted(answer_ids) == sorted(result_ids):
            matches += 1

    return matches

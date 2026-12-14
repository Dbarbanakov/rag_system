from data_sets import docs, questions, relations
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, Document, PointStruct, VectorParams
from tqdm import tqdm

dense_model = "BAAI/bge-small-en-v1.5"
colbert_model = "colbert-ir/colbertv2.0"
sparse_model = "Qdrant/bm25"


def get_points(documents: list[dict]) -> list[PointStruct]:
    return [
        PointStruct(
            id=i + 1,
            vector={"dense": Document(text=doc["text"], model=dense_model)},
            payload={
                "id": doc["_id"],
                "title": doc["title"],
                "text": doc["text"],
            },
        )
        for i, doc in enumerate(documents[:80])
    ]


try:
    client = QdrantClient(path="test_db")

    if not client.collection_exists("test_db"):
        client.create_collection(
            collection_name="test_db",
            vectors_config={
                "dense": VectorParams(
                    size=client.get_embedding_size(dense_model),
                    distance=Distance.COSINE,
                )
            },
        )

    points = get_points(docs)
    client.upload_points("test_db", points=tqdm(points, desc="Uploading points ..."))
    print(f'Number of points in the collection: {client.count("test_db")}')

    matches = 0
    for q in tqdm(questions, desc="Querying the database."):
        # Set the limit of the query to the number of answers.
        answer_ids = relations[q["_id"]]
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

    print(f"Matches: {matches}")

finally:
    client.close()

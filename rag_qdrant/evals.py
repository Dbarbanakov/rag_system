from data_sets import docs, questions, relations
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, Document, PointStruct, VectorParams

client = QdrantClient(path="test_db")

dense_model = "BAAI/bge-small-en-v1.5"
colbert_model = "colbert-ir/colbertv2.0"
sparse_model = "Qdrant/bm25"

if not client.collection_exists(collection_name="test_db"):
    client.create_collection(
        collection_name="test_db",
        vectors_config={
            "dense": VectorParams(
                size=client.get_embedding_size(dense_model), distance=Distance.COSINE
            )
        },
    )

    points = []

    print("Creating points ...")
    for i, doc in enumerate(docs):
        point = PointStruct(
            id=i + 1,
            vector={"dense": Document(text=doc["text"], model=dense_model)},
            payload={"title": doc["title"], "id": doc["_id"]},
        )
        points.append(point)

    print("Inserting points ...")
    client.upload_points(
        collection_name="test_db",
        points=points,
    )
    print("Points inserted.")


def search():
    matches = 0

    for q in questions:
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
        print(f"Querying ... matches so far: {matches}")

    return matches


total_matches = search()
print(f"Matches: {total_matches}")

client.close()

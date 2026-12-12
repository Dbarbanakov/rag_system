import time

from chunker import chunks
from qdrant_client import QdrantClient, models

client = QdrantClient(path="db")

dense_model = "BAAI/bge-small-en"
colbert_model = "colbert-ir/colbertv2.0"


query = "How did Albert Einstein help humanity?"
dense_query = models.Document(text=query, model=dense_model)
colbert_query = models.Document(text=query, model=colbert_model)


def create_points(data: list[str]) -> list[models.PointStruct]:
    points = []

    for chunk in data:
        point = models.PointStruct(
            id=len(points),
            vector={
                "dense": models.Document(text=chunk, model=dense_model),
                "colbert": models.Document(text=chunk, model=colbert_model),
            },
            payload={"text": chunk},
        )

        points.append(point)

    return points


if not client.collection_exists("pet_supplies"):
    client.create_collection(
        collection_name="universe",
        vectors_config={
            "dense": models.VectorParams(
                size=client.get_embedding_size(dense_model),
                distance=models.Distance.COSINE,
            ),
            "colbert": models.VectorParams(
                size=client.get_embedding_size(colbert_model),
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
                hnsw_config=models.HnswConfigDiff(m=0),
                # datatype=models.Datatype.TURBO4,
            ),
        },
    )

    points = create_points(chunks)

    print("Started uploading points ....")
    start = time.perf_counter()
    client.upload_points(collection_name="universe", points=points)
    print("Finished uploading points ....")
    end = time.perf_counter()
    print(f"Time passed - {end - start}")


result = client.query_points(
    collection_name="universe",
    prefetch=models.Prefetch(query=dense_query, using="dense"),
    query=colbert_query,
    using="colbert",
    limit=3,
    with_payload=True,
)


# print([res.id for res in result.points])


client.close()

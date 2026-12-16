from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Document,
    Modifier,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)
from tqdm import tqdm

from data.scifact.load_data import corpus


def get_points(documents: list[dict]) -> list[PointStruct]:
    return [
        PointStruct(
            id=i + 1,
            vector={
                "dense": Document(text=doc["text"], model=dense_model),
                "sparse": Document(text=doc["text"], model=sparse_model),
            },
            payload={
                "id": doc["_id"],
                "title": doc["title"],
                "text": doc["text"],
            },
        )
        for i, doc in enumerate(documents)
    ]


dense_model = "BAAI/bge-small-en-v1.5"
sparse_model = "Qdrant/bm25"

try:
    client = QdrantClient(path="scifact")

    if not client.collection_exists("scifact"):
        client.create_collection(
            collection_name="scifact",
            vectors_config={
                "dense": VectorParams(
                    size=client.get_embedding_size(dense_model),
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
        )

        points = get_points(corpus)

        client.upload_points(
            "db/scifact", points=tqdm(points, desc="Uploading points ...")
        )
        print(f"Number of points in the collection: {client.count('scifact')}")

except Exception as e:
    print(f"Database was not created due to - {e}")

finally:
    client.close()

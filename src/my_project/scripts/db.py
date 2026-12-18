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

from my_project.scripts.load_data import CORPUS
from my_project.utils.models import DENSE_MODEL, SPARSE_MODEL


def get_points(documents: list[dict]) -> list[PointStruct]:
    return [
        PointStruct(
            id=i + 1,
            vector={
                "dense": Document(text=doc["text"], model=DENSE_MODEL),
                "sparse": Document(text=doc["text"], model=SPARSE_MODEL),
            },
            payload={
                "id": doc["_id"],
                "title": doc["title"],
                "text": doc["text"],
            },
        )
        for i, doc in enumerate(documents)
    ]


try:
    client = QdrantClient(path="scifact")

    if not client.collection_exists("scifact"):
        client.create_collection(
            collection_name="scifact",
            vectors_config={
                "dense": VectorParams(
                    size=client.get_embedding_size(DENSE_MODEL),
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
        )

        points = get_points(CORPUS)

        client.upload_points(
            "db/scifact", points=tqdm(points, desc="Uploading points ...")
        )
        print(f"Number of points in the collection: {client.count('scifact')}")

except Exception as e:
    print(f"Database was not created due to - {e}")

finally:
    client.close()

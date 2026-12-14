from data_sets import docs, questions, relations
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Document,
    Modifier,
    PointStruct,
    SparseVectorConfig,
    SparseVectorNameConfig,
    VectorParams,
)
from searches import (
    dense_model,
    dense_retrieval,
    hybrid_search,
    sparse_model,
    sparse_retrieval,
)
from tqdm import tqdm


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

        client.create_vector_name(
            "test_db",
            vector_name="sparse",
            vector_name_config=SparseVectorNameConfig(
                sparse=SparseVectorConfig(modifier=Modifier.IDF)
            ),
        )

        points = get_points(docs)
        client.upload_points(
            "test_db", points=tqdm(points, desc="Uploading points ...")
        )
        print(f"Number of points in the collection: {client.count('test_db')}")

    dense_matches = dense_retrieval(questions, relations, client)
    sparse_matches = sparse_retrieval(questions, relations, client)
    hybrid_matches = hybrid_search(questions, relations, client)

    print(f"Dense matches: {dense_matches}")
    print(f"Sparse matches: {sparse_matches}")
    print(f"Hybrid matches: {hybrid_matches}")


finally:
    client.close()

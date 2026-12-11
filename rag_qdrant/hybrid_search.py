from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client.models import PointStruct, SparseVector

dense_model = TextEmbedding()
sparse_model = SparseTextEmbedding("Qdrant/bm25")


def get_points(chunks: list[str]) -> list[PointStruct]:
    points = []

    for chunk in chunks:
        dense_vector = list(dense_model.embed(chunk))[0]
        sparse_vector = list(sparse_model.embed(chunk))[0]

        point = PointStruct(
            id=len(points),
            vector={
                "dense": dense_vector,
                "sparse": SparseVector(**sparse_vector.as_object()),
            },
            payload={"text": chunk},
        )
        points.append(point)

    return points

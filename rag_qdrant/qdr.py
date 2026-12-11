from chunker import chunks
from hybrid_search import dense_model, get_points, sparse_model
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Fusion,
    FusionQuery,
    Modifier,
    Prefetch,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

client = QdrantClient(":memory:")
model_name = "BAAI/bge-small-en-v1.5"
points = get_points(chunks)


client.create_collection(
    collection_name="universe",
    vectors_config={
        "dense": VectorParams(
            size=client.get_embedding_size(model_name), distance=Distance.COSINE
        )
    },
    sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
)

client.upload_points(
    collection_name="universe",
    points=points,
)

query = "How did Albert Einstein help humanity?"


dense_query = list(dense_model.query_embed(query))[0]
sparse_query = list(sparse_model.embed(query))[0]

# dense_search = client.query_points(
#     collection_name="universe",
#     using="dense",
#     query=dense_query,
#     with_payload=True,
#     limit=3,
# )

# sparse_search = client.query_points(
#     collection_name="universe",
#     using="sparse",
#     query=SparseVector(**sparse_query.as_object()),
#     limit=10,
#     with_payload=True,
# )

hybrid_search = client.query_points(
    collection_name="universe",
    prefetch=[
        Prefetch(query=dense_query, using="dense", limit=10),
        Prefetch(
            query=SparseVector(**sparse_query.as_object()), using="sparse", limit=10
        ),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=5,
    with_payload=True,
)


# print(hybrid_search.points)

# retrieved_chunks = []
# for i, point in enumerate(dense_search.points):
#     assert point.payload is not None
#     print(f'Result number {i + 1} is "{point.payload["text"]}"')
#     retrieved_chunks.append(point.payload["text"])

# ranks = rerank_results_v2(query, retrieved_chunks)

# for i, rank in enumerate(ranks):
#     print(f"""Reranked result number {i + 1} is \"{chunks[rank[0]]}\"""")

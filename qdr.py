from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from embeddings import chunks
from reranker import rerank_results_v2

client = QdrantClient(":memory:")
model_name = "BAAI/bge-small-en-v1.5"
# client.create_collection(
#     collection_name="test_collection",
#     vectors_config=models.VectorParams(
#         size=client.get_embedding_size(model_name), distance=models.Distance.COSINE
#     ),  # size and distance are model dependent
# )

# ids = [_ for _ in range(len(chunks))]


# client.upload_collection(
#     collection_name="test_collection",
#     vectors=[models.Document(text=chunk, model=model_name) for chunk in chunks],
#     ids=ids,
# )


# search_result = client.query_points(
#     collection_name="test_collection",
#     query=models.Document(
#         text="How did Albert Einstein help humanity?", model=model_name
#     ),
#     limit=5,
# ).points

# print([res.id for res in search_result])

# for i in [res.id for res in search_result]:
#     print(i, chunks[i][:10])


dense_model = TextEmbedding()


chunks_embeddings = list(dense_model.embed(chunks))

client.create_collection(
    collection_name="universe",
    vectors_config={
        "embedding": models.VectorParams(
            size=client.get_embedding_size(model_name), distance=models.Distance.COSINE
        )
    },
)

client.upload_points(
    collection_name="universe",
    points=[
        models.PointStruct(
            id=idx, payload={"text": chunk}, vector={"embedding": vector}
        )
        for idx, (chunk, vector) in enumerate(
            zip(chunks, chunks_embeddings, strict=True)
        )
    ],
)

query = "A story about a strong historically significant female figure."
query_embedded = list(dense_model.query_embed(query))[0]

initial_retrieval = client.query_points(
    collection_name="universe",
    using="embedding",
    query=query_embedded,
    with_payload=True,
    limit=3,
)

retrieved_chunks = []
for i, point in enumerate(initial_retrieval.points):
    assert point.payload is not None
    print(f'Result number {i + 1} is "{point.payload["text"]}"')
    retrieved_chunks.append(point.payload["text"])

ranks = rerank_results_v2(query, retrieved_chunks)

for i, rank in enumerate(ranks):
    print(f"""Reranked result number {i + 1} is \"{chunks[rank[0]]}\"""")

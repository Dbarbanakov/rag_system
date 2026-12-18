from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Document,
    Fusion,
    FusionQuery,
    HnswConfigDiff,
    Modifier,
    MultiVectorComparator,
    MultiVectorConfig,
    PointStruct,
    Prefetch,
    SparseVectorParams,
    VectorParams,
)

load_dotenv()

directory = Path(__file__).parent
client = QdrantClient(path=str(directory / "test_db"))

dense_model = "BAAI/bge-small-en-v1.5"
colbert_model = "colbert-ir/colbertv2.0"
sparse_model = "Qdrant/bm25"


def get_chunks() -> list[str]:
    with open(directory / "universe.txt") as file:
        text = file.read().replace("\n", " ")

    chunk_size = 500
    overlap = chunk_size // 10
    chunks = []

    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i : i + chunk_size])

    return chunks


def get_points(chunks: list[str]) -> list[PointStruct]:
    return [
        PointStruct(
            id=i + 1,
            vector={
                "dense": Document(text=chunk, model=dense_model),
                "sparse": Document(text=chunk, model=sparse_model),
                "colbert": Document(text=chunk, model=colbert_model),
            },
            payload={"text": chunk},
        )
        for i, chunk in enumerate(chunks)
    ]


query = "How did Albert Einstein help humanity?"

sparse_query = Document(text=query, model=sparse_model)
dense_query = Document(text=query, model=dense_model)
colbert_query = Document(text=query, model=colbert_model)

if not client.collection_exists("universe"):
    client.create_collection(
        collection_name="universe",
        vectors_config={
            "dense": VectorParams(
                size=client.get_embedding_size(dense_model), distance=Distance.COSINE
            ),
            "colbert": VectorParams(
                size=client.get_embedding_size(colbert_model),
                distance=Distance.COSINE,
                multivector_config=MultiVectorConfig(
                    comparator=MultiVectorComparator.MAX_SIM
                ),
                hnsw_config=HnswConfigDiff(m=0),
                # datatype=models.Datatype.TURBO4,
            ),
        },
        sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
    )

    client.upload_points(
        collection_name="universe",
        points=get_points(get_chunks()),
    )


hybrid_prefetch = [
    Prefetch(query=dense_query, using="dense", limit=10),
    Prefetch(query=sparse_query, using="sparse", limit=10),
]

hybrid_search = client.query_points(
    collection_name="universe",
    prefetch=hybrid_prefetch,
    query=FusionQuery(fusion=Fusion.RRF),
    limit=10,
    with_payload=True,
)

multi_vec_search = client.query_points(
    collection_name="universe",
    prefetch=Prefetch(
        prefetch=hybrid_prefetch,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=10,
    ),
    query=colbert_query,
    using="colbert",
    limit=10,
    with_payload=True,
)

print(f"Hybrid Search -> {[point.id for point in hybrid_search.points]}")
print(f"Multi Vector Search -> {[point.id for point in multi_vec_search.points]}")

client.close()

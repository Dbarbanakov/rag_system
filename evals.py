from qdrant_client import QdrantClient

from data_sets import questions, relations
from searches import (
    dense_retrieval,
    hybrid_search,
    sparse_retrieval,
)

try:
    client = QdrantClient(path="db")

    print(f"Number of points in the collection: {client.count('scifact')}")

    dense_matches = dense_retrieval(questions, relations, client)
    sparse_matches = sparse_retrieval(questions, relations, client)
    hybrid_matches = hybrid_search(questions, relations, client)

    print(f"Dense matches: {dense_matches}")
    print(f"Sparse matches: {sparse_matches}")
    print(f"Hybrid matches: {hybrid_matches}")


finally:
    client.close()

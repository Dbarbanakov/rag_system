from pathlib import Path

import faiss

from embeddings import chunks, create_embeddings, embeddings, file_name

filepath = f"db/{file_name}.index"


def search(query: str, top_k: int) -> list[dict]:
    query_vector = create_embeddings([query])

    scores, indices = index.search(query_vector, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0], strict=True):
        if idx == -1:
            continue

        results.append(
            {"chunk": chunks[idx], "similarity": float(score), "id": int(idx)}
        )

    return results


if (Path.cwd() / filepath).exists():
    index = faiss.read_index(filepath)
    print(f"Loaded: {index.ntotal} vectors.\n")

else:
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)
    faiss.write_index(index, filepath)

    print(f"Number of indexed documents: {index.ntotal}")
    print(f"Embedding dimensions: {dimension}\n")

from pathlib import Path

import faiss
import numpy as np
import numpy.typing as npt
from fastembed import TextEmbedding
from re_ranker import rerank_results

data = Path(__file__).parents[1] / "data/universe.txt"
db_file = Path(__file__).parent / "db.index"


def chunker(text_file: Path) -> list[str]:
    with open(text_file) as file:
        text = file.read().replace("\n", " ")

    chunk_size = 500
    overlap = chunk_size // 10
    chunks = []

    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i : i + chunk_size])

    return chunks


def create_embeddings(texts: list[str]) -> npt.NDArray[np.float32]:
    embedding_model = TextEmbedding()

    chunks_embeddings = list(embedding_model.embed(texts))

    return np.array(chunks_embeddings, dtype=np.float32)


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


chunks = chunker(data)
embeddings = create_embeddings(chunks)


if db_file.exists():
    index = faiss.read_index(str(db_file))
    print(f"Loaded: {index.ntotal} vectors.\n")

else:
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)
    faiss.write_index(index, str(db_file))

    print(f"Number of indexed documents: {index.ntotal}")
    print(f"Embedding dimensions: {dimension}\n")


query = "How did Albert Einstein help humanity?"
# query = "Explain the Theory of Relativity?"
# query = "Who is Aryabhata?"
# query = 'What happened on 25th of december 2021?'
# query = "What is the future of the Universe?"
# query = "How did life appear on Earth?"

results = search(query=query, top_k=5)

reranked_results = rerank_results(query=query, chunks=results)


# for res in results:
#     print(f"Document:{res['id']}\nSimilarity:{res['similarity']}")
#     print(f"-----\n{res['chunk']}\n-----\n")

print("Chunk ids before and after a rerank:")
print([res["id"] for res in results])
print(reranked_results)

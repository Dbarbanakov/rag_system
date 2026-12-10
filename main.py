from dotenv import load_dotenv
from fastembed.rerank.cross_encoder import TextCrossEncoder
from openai import OpenAI

from embeddings import chunks, create_embeddings
from vector_db import index

load_dotenv()

client = OpenAI()
model = "gpt-6-luna"


def rerank_results(query: str, chunks: list[dict]) -> list[int]:
    encoder = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")

    retrieved_chunks = [res["chunk"] for res in chunks]

    # Create a list of indexes of each retrieved chunk.
    chunk_ids = [i["id"] for i in chunks]
    # Get the scores from the reranker - how relevant is each chunk to the query.
    scores = encoder.rerank(query, retrieved_chunks)
    # Create a list of tuples - each tuple having a score and index.
    score_to_id = list(zip(scores, chunk_ids, strict=True))
    # Sort in ascending order that list by the first item in each tuple - our score.
    score_to_id.sort(reverse=True)
    # Create a list of the second element from each tuple.
    # That way we have a list of chunk indexes sorted by score from the reranker.
    reranked_chunk_ids = [mapping[1] for mapping in score_to_id]

    return reranked_chunk_ids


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


query = "How did Albert Einstein help humanity?"
# query = "Explain the Theory of Relativity?"
# query = "Who is Aryabhata?"
# query = 'What happened on 25th of december 2021?'
# query = "What is the future of the Universe?"
# query = "How did life appear on Earth?"


results = search(query=query, top_k=5)

reranked_results = rerank_results(query=query, chunks=results)

for res in results:
    print(f"Document:{res['id']}\nSimilarity:{res['similarity']}")
    print(f"-----\n{res['chunk']}\n-----\n")

print("Chunk ids before and after a rerank:")
print([res["id"] for res in results])
print(reranked_results)

# response = client.responses.create(
#     model=model, input=input
# )

# print(response.output_text)

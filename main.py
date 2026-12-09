import faiss
from dotenv import load_dotenv
from openai import OpenAI

from vector_db import chunk_text, create_embeddings, index

load_dotenv()

client = OpenAI()
model = "gpt-6-luna"
chunks = chunk_text("universe.txt")


def search(query, top_k=3):
    query_vector = create_embeddings([query])

    # Normalize query vector
    faiss.normalize_L2(query_vector)

    scores, indices = index.search(query_vector, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0], strict=True):
        if idx == -1:
            continue

        results.append({"document": chunks[idx], "similarity": float(score), "id": idx})

    return results


# Test semantic search
query = "How did Albert Einstein help Humanity?"

results = search(query, top_k=3)

for result in results:
    print(f"----- Document{result['id']}: -----\n", result["document"])
    print("\nSimilarity:", result["similarity"])
    print("---")


# response = client.responses.create(
#     model=model, input=input
# )

# print(response.output_text)

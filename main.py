from dotenv import load_dotenv
from openai import OpenAI

from embeddings import chunks, create_embeddings
from vector_db import index

load_dotenv()

client = OpenAI()
model = "gpt-6-luna"


def search(query: str, top_k: int) -> list[dict]:
    query_vector = create_embeddings([query])

    scores, indices = index.search(query_vector, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0], strict=True):
        if idx == -1:
            continue

        results.append({"document": chunks[idx], "similarity": float(score), "id": idx})

    return results


query = "How did Albert Einstein help humanity?"
# query = "Who invented the theory of relativity?"
# query = "When was The Indian mathematician and astronomer Aryabhata born?"
# query = 'What happened on 25th of december 2021?'

results = search(query=query, top_k=3)

for r in results:
    print(f"Document:{r['id']}\nSimilarity:{r['similarity']}")
    print(f"-----\n{r['document']}\n-----\n")

# response = client.responses.create(
#     model=model, input=input
# )

# print(response.output_text)

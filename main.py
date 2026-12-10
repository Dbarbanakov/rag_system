from dotenv import load_dotenv
from openai import OpenAI

from faiss_db import search
from reranker import rerank_results_v1

load_dotenv()

client = OpenAI()
model = "gpt-6-luna"


query = "How did Albert Einstein help humanity?"
# query = "Explain the Theory of Relativity?"
# query = "Who is Aryabhata?"
# query = 'What happened on 25th of december 2021?'
# query = "What is the future of the Universe?"
# query = "How did life appear on Earth?"


results = search(query=query, top_k=5)

reranked_results = rerank_results_v1(query=query, chunks=results)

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

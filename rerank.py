from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient

from data_sets import questions, relations
from searches import hybrid_plain

reranker = TextCrossEncoder(model_name="jinaai/jina-reranker-v1-turbo-en")

try:
    client = QdrantClient(path="db")

    for i, query in enumerate(questions[:3]):
        answers = relations[query["_id"]]
        hybrid_matches = hybrid_plain(query, client)
        texts = [p.payload["text"] for p in hybrid_matches]
        ids = [p.payload["id"] for p in hybrid_matches]

        if answers[0] != ids[0]:
            new_scores = list(reranker.rerank(query["text"], texts))

            ranking = [
                (i, score) for i, score in enumerate(new_scores)
            ]  # saving document indices

            ranking.sort(
                key=lambda x: x[1], reverse=True
            )  # sorting them in order of relevance defined by reranker

            new_ids = [ids[rank[0]] for rank in ranking]

            if answers[0] == new_ids[0]:
                print()
                print(f"Example {i + 1} reranked with success!")
                print(f"Expected id - {answers}")
                print(f"Old ids {ids[:3]}")
                print(f"Reranked ids {new_ids[:3]}")


finally:
    client.close()


# "Xenova/ms-marco-MiniLM-L-6-v2"
# 2 - exact match reranked to 2nd


# "jinaai/jina-reranker-v1-turbo-en"
# 2 - exact match reranked to 1st - success

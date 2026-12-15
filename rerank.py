from datetime import datetime
from time import time

from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient
from tqdm import tqdm

from data_sets import questions, relations
from searches import hybrid_plain

start = time()
encoder = TextCrossEncoder(model_name="jinaai/jina-reranker-v1-turbo-en")

try:
    client = QdrantClient(path="db")

    def rerank(query: dict, retrievals: list) -> list[int]:
        docs = [p.payload["text"] for p in retrievals]
        new_scores = list(encoder.rerank(query["text"], docs))

        ranking = [
            (i, score) for i, score in enumerate(new_scores)
        ]  # saving document indices

        ranking.sort(
            key=lambda x: x[1], reverse=True
        )  # sorting them in order of relevance defined by reranker

        old_ids = [p.payload["id"] for p in results]
        new_ids = [old_ids[rank[0]] for rank in ranking]

        return new_ids

    with open("scores.txt", "w") as f:
        f.write(f"Started at -> {datetime.fromtimestamp(start):%d.%m.%Y %H:%M:%S}\n\n")

    success, failure, unchanged = 0, 0, 0
    missing = []
    for i, query in tqdm(enumerate(questions), total=len(questions)):
        results = hybrid_plain(query, client)

        answers_ids = relations[query["_id"]]
        ids = [p.payload["id"] for p in results]

        new_ids = rerank(query, results)

        msg = ""

        if set(answers_ids).issubset(ids):
            old_pos = [ids.index(a) for a in answers_ids]
            new_pos = [new_ids.index(a) for a in answers_ids]

            if new_pos == old_pos:
                unchanged += 1
            else:
                if sum(new_pos) < sum(old_pos):
                    success += 1
                    msg += "Success"
                else:
                    failure += 1
                    msg += "Failure"

                msg += f" - example number {i + 1}, old {old_pos}, new - {new_pos}\n"

        else:
            missing.append(i + 1)

        if msg:
            with open("scores.txt", "a") as f:
                f.write(msg)

    else:
        summary = [
            f"\nTotal number of examples: {len(questions)}\n",
            f"Total number of unchanged examples: {unchanged}\n",
            f"\nTotal number of succeded reranks: {success}\n",
            f"Total number of failed reranks: {failure}\n",
            f"\nMissing: {missing}\n",
        ]
        with open("scores.txt", "a") as f:
            f.writelines(summary)

            f.write(
                f"\n\nEnded at -> {datetime.fromtimestamp(time()):%d.%m.%Y %H:%M:%S}\n"
            )
            f.write(f"The script ran for -> {(time() - start):.1f} seconds.")
finally:
    client.close()


# "Xenova/ms-marco-MiniLM-L-6-v2"
# 2 - exact match reranked to 2nd


# "jinaai/jina-reranker-v1-turbo-en"
# 2 - exact match reranked to 1st - success

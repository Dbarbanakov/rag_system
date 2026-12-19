from datetime import datetime
from pathlib import Path
from time import time

from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient
from tqdm import tqdm

from my_project.config import ENCODER_MODEL
from my_project.scripts.load_data import GOLDEN, QUERIES
from my_project.utils.retrievals import hybrid_search

start = time()


RERANKER = TextCrossEncoder(ENCODER_MODEL)


def rerank(query: dict, retrievals: list) -> list[int]:
    """
    How it works:
     - For a given query and its retrievals ->
     - Extract the texts from the retrieved documents.
     - Use the encoder model to cross encode the query with each text.
     - Create a list of the rankings where each element is a tuple with index and score.
     - Score represents the relevance of the query to each document from the retrieval.
     - Sorting the list with a key as the score, or the second element from the tuple
       will be the rerank of the retrievals.
       [(0, -2.54), (1, 1.2), (2, 0.32)] -> [(1, 1.2), (2, 032), (0, -2.54)]
       each tuple represents a document with an index and score where index points
       to the position of that document in the list before sorting
    """

    texts = [doc.payload["text"] for doc in retrievals]
    new_scores = list(RERANKER.rerank(query["text"], texts))

    # saving document indices
    ranking = [(i, score) for i, score in enumerate(new_scores)]

    # sorting them in order of relevance defined by reranker
    ranking.sort(key=lambda x: x[1], reverse=True)

    old_ids = [doc.payload["id"] for doc in retrievals]
    new_ids = [old_ids[rank[0]] for rank in ranking]

    return new_ids


try:
    client = QdrantClient(path="data/db")

    directory = Path(__file__).parent

    with open(directory / "scores.txt", "w") as f:
        f.write(f"Started at -> {datetime.fromtimestamp(start):%d.%m.%Y %H:%M:%S}\n\n")

    success, failure, unchanged = 0, 0, 0
    missing = []
    for i, query in tqdm(enumerate(QUERIES), total=len(QUERIES)):
        results = hybrid_search(query, client, 10)

        answers_ids = GOLDEN[query["_id"]]
        ids = [p.payload["id"] for p in results]

        new_ids = rerank(query, results)

        msg = ""

        if set(answers_ids).issubset(ids):
            old_pos = [ids.index(int(a)) for a in answers_ids]
            new_pos = [new_ids.index(int(a)) for a in answers_ids]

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
            f"\nTotal number of examples: {len(QUERIES)}\n",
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

except Exception as e:
    print(f"Reranking failed due to - {e}")

finally:
    client.close()

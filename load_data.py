from collections import defaultdict

from datasets import Dataset, load_dataset
from dotenv import load_dotenv

load_dotenv()


def get_golden(dataset: Dataset) -> dict:
    """Query/Docs: mapping where each query id is mapped to a list of
    relevant document ids.
      -> query_id: [doc1, doc2]
    """
    golden = defaultdict(list)

    for relation in dataset:
        query_id = str(relation["query-id"])
        corpus_id = relation["corpus-id"]
        score = relation["score"]

        if score == 1:
            golden[query_id].append(corpus_id)

    return golden


corpus_dataset = load_dataset("BeIR/scifact", "corpus")["corpus"]
queries_dataset = load_dataset("BeIR/scifact", "queries")["queries"]
qrels = load_dataset("BeIR/scifact-qrels")["test"]


GOLDEN = get_golden(qrels)

CORPUS = list(corpus_dataset)
QUERIES = [q for q in queries_dataset if str(q["_id"]) in GOLDEN]


if __name__ == "__main__":
    print(f"Number of queries - {len(QUERIES)}")
    print(f"Number of documents in the database - {len(CORPUS)}")

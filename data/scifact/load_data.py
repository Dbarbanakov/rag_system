from collections import defaultdict

from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()


corpus_dataset = load_dataset("BeIR/scifact", "corpus")["corpus"]
queries_dataset = load_dataset("BeIR/scifact", "queries")["queries"]
qrels = load_dataset("BeIR/scifact-qrels")["test"]


# Query/Docs: mapping where each query id is mapped to a list of relevant document ids.
#       query: [doc1, doc2]
GOLDEN = defaultdict(list)

for rel in qrels:
    query_id = str(rel["query-id"])
    corpus_id = rel["corpus-id"]
    score = rel["score"]

    if score == 1:
        GOLDEN[query_id].append(corpus_id)

CORPUS = list(corpus_dataset)
QUERIES = [q for q in queries_dataset if str(q["_id"]) in GOLDEN]

if __name__ == "__main__":
    print(f"Number of queries - {len(QUERIES)}")
    print(f"Number of documents in the database - {len(CORPUS)}")

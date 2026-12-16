from collections import defaultdict
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()

DIR = Path(__file__).parent

corpus_file = DIR / "corpus.csv"
queries_file = DIR / "queries.csv"
qrels_file = DIR / "qrels.csv"

if not corpus_file.exists():
    dataset = load_dataset("BeIR/scifact", "corpus")["corpus"]
    dataset.to_csv(corpus_file, index=False)
corpus = load_dataset("csv", data_files=str(corpus_file))["train"].to_list()


if not queries_file.exists():
    dataset = load_dataset("BeIR/scifact", "queries")["queries"]
    dataset.to_csv(queries_file, index=False)
queries_full = load_dataset("csv", data_files=str(queries_file))["train"].to_list()

if not qrels_file.exists():
    dataset = load_dataset("BeIR/scifact-qrels")["test"]
    dataset.to_csv(qrels_file, index=False)
qrels = load_dataset("csv", data_files=str(qrels_file))["train"].to_list()


# Query/Answer mapping where each query id is mapped to a list of answer ids,
# which are relevant to this query.
#       query: [answer1, answer2]
GOLDEN = defaultdict(list)

for rel in qrels:
    query_id = str(rel["query-id"])
    corpus_id = str(rel["corpus-id"])
    score = rel["score"]

    if score == 1:
        GOLDEN[query_id].append(corpus_id)

QUERIES = [q for q in queries_full if str(q["_id"]) in GOLDEN]

print(f"Number of queries - {len(QUERIES)}")
print(f"Number of documents in the database - {len(corpus)}")

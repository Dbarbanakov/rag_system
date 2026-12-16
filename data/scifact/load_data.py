from collections import defaultdict
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()

corpus_file = Path(__file__).parent / "corpus.csv"
queries_file = Path(__file__).parent / "queries.csv"
qrels_file = Path(__file__).parent / "qrels.csv"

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
golden = defaultdict(list)

for rel in qrels:
    query_id = str(rel["query-id"])
    corpus_id = str(rel["corpus-id"])
    score = rel["score"]

    if score == 1:
        golden[query_id].append(corpus_id)

queries = [q for q in queries_full if str(q["_id"]) in golden]

print(f"Number of queries - {len(queries)}")
print(f"Number of documents in the database - {len(corpus)}")

from collections import defaultdict
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()

corpus_file = Path(__file__).parent / "corpus.csv"
queries_file = Path(__file__).parent / "queries.csv"
relations_file = Path(__file__).parent / "relations.csv"

if not corpus_file.exists():
    dataset = load_dataset("BeIR/scifact", "corpus")["corpus"]
    dataset.to_csv(corpus_file, index=False)
corpus = load_dataset("csv", data_files=str(corpus_file))["train"].to_list()


if not queries_file.exists():
    dataset = load_dataset("BeIR/scifact", "queries")["queries"]
    dataset.to_csv(queries_file, index=False)
queries = load_dataset("csv", data_files=str(queries_file))["train"].to_list()

if not relations_file.exists():
    dataset = load_dataset("BeIR/scifact-qrels")["test"]
    dataset.to_csv(relations_file, index=False)
qrels = load_dataset("csv", data_files=str(relations_file))["train"].to_list()


# Question/Answer mapping where each question id is mapped to a list of answers ids,
#       question: [answer1, answer2]
relations = defaultdict(list)

for rel in qrels:
    relations[str(rel["query-id"])].append(str(rel["corpus-id"]))

docs = [doc for doc in corpus]
questions = [q for q in queries if str(q["_id"]) in relations]


print(f"Number of questions - {len(questions)}")
print(f"Number of documents in the database - {len(docs)}")

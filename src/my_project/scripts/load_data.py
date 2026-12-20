from datasets import load_dataset
from dotenv import load_dotenv

from my_project.config import DIR_DATASETS
from my_project.utils.helpers import read_json, to_json

load_dotenv()


dataset_name = "scifact"
(DIR_DATASETS / dataset_name).mkdir(parents=True, exist_ok=True)


def get_dataset() -> tuple[list, list, list]:
    corpus_file = DIR_DATASETS / dataset_name / "corpus.json"
    queries_file = DIR_DATASETS / dataset_name / "queries.json"
    qrels_file = DIR_DATASETS / dataset_name / "qrels.json"

    if corpus_file.is_file():
        corpus = read_json(corpus_file)
    else:
        corpus = list(load_dataset(f"BeIR/{dataset_name}", "corpus", split="corpus"))
        to_json(corpus, corpus_file)

    if queries_file.is_file():
        queries = read_json(queries_file)
    else:
        queries = list(load_dataset(f"BeIR/{dataset_name}", "queries", split="queries"))
        to_json(queries, queries_file)

    if qrels_file.is_file():
        qrels = read_json(qrels_file)
    else:
        qrels = list(load_dataset(f"BeIR/{dataset_name}-qrels", split="test"))
        to_json(qrels, qrels_file)

    return (corpus, queries, qrels)

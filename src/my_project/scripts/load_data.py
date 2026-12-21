import logging
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

from my_project.utils.helpers import read_json, to_json

load_dotenv()
logger = logging.getLogger(__name__)


def get_dataset_scifact() -> tuple[list, list, list]:
    """
    Load the SciFact dataset from either ->
    - a file if it is present
    - or download it from HuggingFace then save for future use.
    """

    directory = Path.cwd() / "data" / "datasets" / "scifact"
    directory.mkdir(parents=True, exist_ok=True)

    corpus_file = directory / "corpus.json"
    queries_file = directory / "queries.json"
    qrels_file = directory / "qrels.json"

    if corpus_file.is_file():
        corpus = read_json(corpus_file)
    else:
        try:
            corpus = list(load_dataset("BeIR/scifact", "corpus", split="corpus"))
        except Exception:
            logger.exception("Downloading corpus failed.")

        to_json(corpus, corpus_file)

    if queries_file.is_file():
        queries = read_json(queries_file)
    else:
        try:
            queries = list(load_dataset("BeIR/scifact", "queries", split="queries"))
        except Exception:
            logger.exception("Downloading queries failed.")

        to_json(queries, queries_file)

    if qrels_file.is_file():
        qrels = read_json(qrels_file)
    else:
        try:
            qrels = list(load_dataset("BeIR/scifact-qrels", split="test"))
        except Exception:
            logger.exception("Downloading qrels failed.")

        to_json(qrels, qrels_file)

    return (corpus, queries, qrels)

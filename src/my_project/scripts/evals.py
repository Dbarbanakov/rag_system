import logging
from collections import defaultdict

from my_project.config import DIR_EVALUATIONS, DIR_RETRIEVALS
from my_project.db_scripts.retrievals import RETRIEVALS
from my_project.scripts.retriever import get_results
from my_project.utils.helpers import mrr_k, precision_k, read_json, recall_k, to_json
from my_project.utils.validation import Qrel, Query

logger = logging.getLogger(__name__)


def get_golden(relations: list[Qrel]) -> dict:
    # Maps query ids to relevant documents.
    # Returns -> query_id: [doc1, doc2]

    goldens = defaultdict(list)

    for rel in relations:
        query_id, doc_id = rel.query_id, rel.corpus_id

        if rel.score == 1:
            goldens[query_id].append(doc_id)

    return goldens


def check_retrieval(name: str, k: int) -> str:
    for file in DIR_RETRIEVALS.iterdir():
        file_name, top_k = file.stem.split("_")
        if k > int(top_k):
            return "failed"
        if file_name == name:
            return "success"

    # When there is no file pointing to such retrieve
    # and the number of retrieved results is greater than or equal to k.
    return "retrieve"


def evaluate_retrieval(rows: list[dict], k: int, golden) -> dict:
    evals = defaultdict(float)

    # for row in df.iter_rows():
    for row in rows:
        query_id = row["query_id"]
        doc_ids = row["documents"]

        gold_doc_ids = golden[query_id]

        evals["Recall"] += recall_k(k, doc_ids, gold_doc_ids)
        evals["Precision"] += precision_k(k, doc_ids, gold_doc_ids)
        evals["MRR"] += mrr_k(k, doc_ids, gold_doc_ids)

    # convert each metric from sum to mean
    for k, v in evals.items():
        evals[k] = round(v / len(rows), 3)

    return evals


def run_evals(queries: list[Query], golden: dict[int, int]) -> None:
    json_dict = {}

    for k in [5, 10, 25, 20]:
        for name, retrieval in RETRIEVALS.items():
            retrieval_status = check_retrieval(name, k)

            if retrieval_status == "failed":
                # Trying to get top k elements from a table with less rows than k.
                logger.warning(
                    "k used for evaluation is greater than k used for retrieval."
                )

            else:
                # retrievals
                retriever_file = DIR_RETRIEVALS / f"{name}_20.json"
                if retrieval_status == "retrieve":
                    rows = get_results(queries, retrieval, 20)
                    to_json(rows, retriever_file)

                elif retrieval_status == "success":
                    rows = read_json(retriever_file)

                evaluation = evaluate_retrieval(rows, k, golden)
                json_dict[f"{name}@{k}"] = evaluation

    to_json(json_dict, (DIR_EVALUATIONS / "evals.json"))

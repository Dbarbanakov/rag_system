from collections import defaultdict

from my_project.config import (
    DIR_EVALUATIONS,
    DIR_RETRIEVALS,
    read_json,
    to_json,
)
from my_project.scripts.load_data import GOLDEN
from my_project.scripts.retriever import get_results
from my_project.utils.metrics import mrr_k, precision_k, recall_k
from my_project.utils.retrievals import RETRIEVALS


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


def evaluate_retrieval(rows: list[dict], k: int) -> dict:
    evals = defaultdict(float)

    # for row in df.iter_rows():
    for row in rows:
        query_id = str(row["query_id"])
        doc_ids = row["documents"]

        gold_doc_ids = GOLDEN[query_id]

        evals["Recall"] += recall_k(k, doc_ids, gold_doc_ids)
        evals["Precision"] += precision_k(k, doc_ids, gold_doc_ids)
        evals["MRR"] += mrr_k(k, doc_ids, gold_doc_ids)

    # convert each metric from sum to mean
    for k, v in evals.items():
        evals[k] = round(v / len(rows), 3)

    return evals


def run_evals() -> None:
    json_dict = {}

    for k in [5, 10, 25, 20]:
        for name, retrieval in RETRIEVALS.items():
            retrieval_status = check_retrieval(name, k)

            if retrieval_status == "failed":
                # Trying to get top k elements from a table with less rows than k.
                print("k used for evaluation is greater than k used for retrieval.")

            else:
                # retrievals
                retriever_file = DIR_RETRIEVALS / f"{name}_20.json"
                if retrieval_status == "retrieve":
                    rows = get_results(retrieval, 20)
                    to_json(rows, retriever_file)

                elif retrieval_status == "success":
                    rows = read_json(retriever_file)

                evaluation = evaluate_retrieval(rows, k)
                json_dict[f"{name}@{k}"] = evaluation

    to_json(json_dict, (DIR_EVALUATIONS / "evals.json"))


try:
    if __name__ == "__main__":
        print(run_evals())

except Exception as e:
    print(f"Evaluations failed due to - {e}")

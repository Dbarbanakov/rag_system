import json
from collections import defaultdict

import polars as pl

from my_project.config import DF_SCHEMA, DIR_EVALUATIONS, DIR_RETRIEVALS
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


def evaluate_retrieval(df: pl.DataFrame, k: int) -> dict:
    evals = defaultdict(float)

    for row in df.iter_rows():
        query_id = str(row[0])
        doc_ids = row[1]

        gold_doc_ids = GOLDEN[query_id]

        evals["Recall"] += recall_k(k, doc_ids, gold_doc_ids)
        evals["Precision"] += precision_k(k, doc_ids, gold_doc_ids)
        evals["MRR"] += mrr_k(k, doc_ids, gold_doc_ids)

    # convert each metric from sum to mean
    for k, v in evals.items():
        evals[k] = round(v / df.height, 3)

    return evals


def evaluations_to_json():
    json_dict = {}

    for k in [5, 10, 25, 20]:
        for name, retrieval in RETRIEVALS.items():
            retrieval_status = check_retrieval(name, k)

            if retrieval_status == "failed":
                # Trying to get top k elements from a table with less rows than k.
                print("k used for evaluation is greater than k used for retrieval.")

            else:
                # retrievals
                retriever_file = DIR_RETRIEVALS / f"{name}_20.parquet"
                if retrieval_status == "retrieve":
                    rows = get_results(retrieval, 20)
                    retriever_df = pl.DataFrame(rows, schema=DF_SCHEMA)
                    retriever_df.write_parquet(retriever_file)

                elif retrieval_status == "success":
                    retriever_df = pl.read_parquet(retriever_file)

                # --------------
                # evaluations
                # evaluation_file = DIR_EVALUATIONS / f"{name}_{k}.csv"
                # if evaluation_file.exists():
                #     evaluation = evaluate_retrieval(retriever_df, k)
                #     evaluation_df = pl.read_csv(evaluation_file)
                # else:
                #     evaluation = evaluate_retrieval(retriever_df, k)
                #     evaluation_df = pl.from_dict(evaluation)
                #     evaluation_df.write_csv(evaluation_file)
                # print(evaluation_df)

                # to json
                evaluation = evaluate_retrieval(retriever_df, k)
                json_dict[f"{name}@{k}"] = evaluation

    return json_dict


def to_json():
    json_text = evaluations_to_json()

    with open(DIR_EVALUATIONS / "evals.json", "w", encoding="utf-8") as f:
        json.dump(json_text, f, indent=2, ensure_ascii=False)


try:
    print(f"Started executing {__name__}.")

    if __name__ == "__main__":
        print(evaluations_to_json())

except Exception as e:
    print(f"Evaluations failed due to - {e}")

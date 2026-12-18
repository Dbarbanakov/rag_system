from collections import defaultdict
from pathlib import Path

import polars as pl

from my_project.scripts.load_data import GOLDEN
from my_project.scripts.main import results_to_df
from my_project.utils.metrics import mrr_k, precision_k, recall_k
from my_project.utils.retrievals import RETRIEVALS


def evaluate_retrieval(df: pl.DataFrame, k: int) -> dict:
    evals = defaultdict(float)

    for row in df.iter_rows():
        query_id = str(row[0])
        doc_ids = row[1]

        gold_doc_ids = GOLDEN[query_id]

        evals[f"recall_{k}"] += recall_k(k, doc_ids, gold_doc_ids)
        evals[f"precision_{k}"] += precision_k(k, doc_ids, gold_doc_ids)
        evals[f"mrr_{k}"] += mrr_k(k, doc_ids, gold_doc_ids)

    # convert each metric from sum to mean
    for k, v in evals.items():
        evals[k] = round(v / df.height, 3)

    return evals


def check_retrieval(name: str, k: int) -> str:
    # check whether a file, which should store results from the retriever exists
    lookup_dir = Path.cwd() / "data" / "retrievals"
    lookup_dir.mkdir(parents=True, exist_ok=True)

    for file in lookup_dir.iterdir():
        fname, top_k = file.stem.split("_")
        if k > int(top_k):
            return "failed"
        if fname == name:
            return "success"

    # When there is no file pointing to such retrieve
    # and the number of retrieved results is greater than or equal to k.
    return "retrieve"


def create_df(name: str, evals: dict, k: int) -> pl.DataFrame:
    file = Path.cwd() / "data" / "evaluations" / f"{name}_{k}.csv"
    file.parent.mkdir(parents=True, exist_ok=True)

    if file.exists():
        df = pl.read_csv(file)
    else:
        df = pl.from_dict(evals)
        df.write_csv(file)

    return df


def print_evals():
    for k in [5, 10, 25, 20]:
        for name, retrieval in RETRIEVALS.items():
            retrieval_status = check_retrieval(name, k)

            if retrieval_status == "retrieve":
                print("retrieve")

            elif retrieval_status == "failed":
                # Trying to get top k elements from a table with less rows than k.
                print("k used for evaluation is greater than k used for retrieval.")

            elif retrieval_status == "success":
                dataframe = results_to_df(retrieval)
                evaluation = evaluate_retrieval(dataframe, k)
                df = create_df(name, evaluation, k)
                print(df)


try:
    print(f"Started executing {__name__}.")

    if __name__ == "__main__":
        print_evals()

except Exception as e:
    print(f"Evaluations failed due to - {e}")

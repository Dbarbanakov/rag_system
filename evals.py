from collections import defaultdict
from pathlib import Path

import polars as pl

from load_data import GOLDEN
from main import dense_df, hybrid_df, sparse_df
from utils.metrics import mrr_k, precision_k, recall_k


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


def check_retrieval(name: str, k: int) -> bool:
    lookup_dir = Path.cwd() / "results" / "retrievals"

    for file in lookup_dir.iterdir():
        fname, top_k = file.stem.split("_")
        if int(top_k) >= k and fname == name:
            return True

    return False


def create_df(name: str, evals: dict, k: int) -> pl.DataFrame:
    file = Path.cwd() / "results" / "evaluations" / f"{name}_{k}.csv"
    file.parent.mkdir(parents=True, exist_ok=True)

    if file.exists():
        df = pl.read_csv(file)
    else:
        df = pl.from_dict(evals)
        df.write_csv(file)

    return df


try:
    dfs = {
        "dense": dense_df,
        "sparse": sparse_df,
        "hybrid": hybrid_df,
    }

    for k in [5, 10, 25, 20]:
        for name, dataframe in dfs.items():
            if not check_retrieval(name, k):
                print("df missing")
                # create df from main.py
                continue
            evaluation = evaluate_retrieval(dataframe, k)
            df = create_df(name, evaluation, k)
            print(df)


except Exception as e:
    print(f"Evaluations failed due to - {e}")

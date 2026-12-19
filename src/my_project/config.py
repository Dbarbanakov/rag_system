import json
from pathlib import Path

import polars as pl


def to_json(json_text: dict) -> None:

    with open(DIR_EVALUATIONS / "evals.json", "w", encoding="utf-8") as f:
        json.dump(json_text, f, indent=2, ensure_ascii=False)


DIR_DATASETS = Path.cwd() / "data" / "datasets"
DIR_DATASETS.mkdir(parents=True, exist_ok=True)

DIR_RETRIEVALS = Path.cwd() / "data" / "retrievals"
DIR_RETRIEVALS.mkdir(parents=True, exist_ok=True)

DIR_EVALUATIONS = Path.cwd() / "data" / "evaluations"
DIR_EVALUATIONS.mkdir(parents=True, exist_ok=True)


DF_SCHEMA_RESULTS = {
    "query_id": pl.UInt32,
    "documents": pl.List(pl.UInt32),
    "latency": pl.UInt32,
}

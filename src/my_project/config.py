from pathlib import Path

import polars as pl

DIR_RETRIEVALS = Path.cwd() / "data" / "retrievals"
DIR_RETRIEVALS.mkdir(parents=True, exist_ok=True)

DIR_EVALUATIONS = Path.cwd() / "data" / "evaluations"
DIR_EVALUATIONS.mkdir(parents=True, exist_ok=True)


DF_SCHEMA = {
    "query_id": pl.UInt32,
    "documents": pl.List(pl.UInt32),
    "latency": pl.UInt32,
}

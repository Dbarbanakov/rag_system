from pathlib import Path

import polars as pl
from fastembed.rerank.cross_encoder import TextCrossEncoder

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
ENCODER = TextCrossEncoder(model_name="jinaai/jina-reranker-v1-turbo-en")


RESULTS_DIR = Path(__file__).parent / "results"


DF_SCHEMA = {
    "query_id": pl.UInt32,
    "documents": pl.List(pl.UInt32),
    "latency": pl.UInt32,
}

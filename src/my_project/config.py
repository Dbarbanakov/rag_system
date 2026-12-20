from pathlib import Path

DIR_DATASETS = Path.cwd() / "data" / "datasets"
DIR_DATASETS.mkdir(parents=True, exist_ok=True)

DIR_RETRIEVALS = Path.cwd() / "data" / "retrievals"
DIR_RETRIEVALS.mkdir(parents=True, exist_ok=True)

DIR_EVALUATIONS = Path.cwd() / "data" / "evaluations"
DIR_EVALUATIONS.mkdir(parents=True, exist_ok=True)


DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
CROSS_ENCODER_MODEL = "jinaai/jina-reranker-v1-turbo-en"

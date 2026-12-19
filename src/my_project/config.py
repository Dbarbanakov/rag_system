import json
from pathlib import Path
from typing import Any


def to_json(json_text: dict | list, file: Path) -> None:

    with open(file, "w", encoding="utf-8") as f:
        json.dump(json_text, f, indent=2, ensure_ascii=False)


def read_json(file: Path) -> Any:
    with open(file, encoding="utf-8") as f:
        return json.load(f)


DIR_DATASETS = Path.cwd() / "data" / "datasets"
DIR_DATASETS.mkdir(parents=True, exist_ok=True)

DIR_RETRIEVALS = Path.cwd() / "data" / "retrievals"
DIR_RETRIEVALS.mkdir(parents=True, exist_ok=True)

DIR_EVALUATIONS = Path.cwd() / "data" / "evaluations"
DIR_EVALUATIONS.mkdir(parents=True, exist_ok=True)


DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
ENCODER_MODEL = "jinaai/jina-reranker-v1-turbo-en"

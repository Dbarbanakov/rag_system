import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def to_json(json_text: dict | list, file: Path) -> None:
    logger.info(f"Writing to a JSON file -> {file.stem}")

    with open(file, "w", encoding="utf-8") as f:
        json.dump(json_text, f, indent=2, ensure_ascii=False)


def read_json(file: Path) -> Any:
    logger.info(f"Reading from a JSON file -> {file.stem}")

    with open(file, encoding="utf-8") as f:
        return json.load(f)


# metrics
def recall_k(k: int, docs: list[int], golden_docs: list[int]) -> float:
    return len(set(golden_docs) & set(docs[:k])) / len(golden_docs)


def precision_k(k: int, docs: list[int], golden_docs: list[int]) -> float:
    return len(set(golden_docs).intersection(set(docs[:k]))) / k


def mrr_k(k: int, docs: list[int], golden_docs: list[int]) -> float:
    for i, doc in enumerate(docs[:k], start=1):
        if doc in golden_docs:
            return 1 / i
    return 0

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from my_project.scripts.validation import Qrel

logger = logging.getLogger(__name__)


def get_golden(relations: list[Qrel]) -> dict:
    """
    Maps query ids to relevant documents.
    Returns -> query_id: [doc1, doc2]
    """

    goldens = defaultdict(list)

    for rel in relations:
        query_id, doc_id = rel.query_id, rel.corpus_id

        if rel.score == 1:
            goldens[query_id].append(doc_id)

    return goldens


def to_json(json_text: dict | list, file: Path) -> None:
    logger.info(f"Write to a JSON file -> {file.stem}.")

    with open(file, "w", encoding="utf-8") as f:
        json.dump(json_text, f, indent=2, ensure_ascii=False)


def read_json(file: Path) -> Any:
    logger.info(f"Read from a JSON file -> {file.stem}.")

    with open(file, encoding="utf-8") as f:
        return json.load(f)

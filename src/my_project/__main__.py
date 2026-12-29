import logging
from time import perf_counter

from my_project.db_scripts.db import db_init
from my_project.logger import setup_logging
from my_project.scripts.data_loader import load_scifact
from my_project.scripts.evaluation import DIR_EVALUATIONS, evaluate_retrieval
from my_project.scripts.retriever import DIR_RETRIEVALS, retrieve
from my_project.scripts.validation import (
    CorpusDoc,
    Qrel,
    Query,
    filter_valid_rows,
)
from my_project.utils.helpers import get_golden, read_json, to_json

logger = logging.getLogger(__name__)


def main() -> None:
    logger.info("Starting main script ...")

    start = perf_counter()

    setup_logging()

    # 1. Get the Dataset.
    corpus_raw, queries_raw, qrels_raw = load_scifact()
    logger.info("Dataset loaded.")

    # 2. Validate.
    corpus, queries_all, qrels = (
        filter_valid_rows(corpus_raw, CorpusDoc),
        filter_valid_rows(queries_raw, Query),
        filter_valid_rows(qrels_raw, Qrel),
    )
    logger.info("Validation done.")

    # 3. Check / Create vector db.
    db_init(corpus)
    logger.info("Database initialized.")

    # 4. Prepare the Golden set.
    golden = get_golden(qrels)
    logger.info("Golden dataset loaded.")

    # 5. Filter queries that exist only in the Golden set.
    queries = [q for q in queries_all if q.id in golden]
    logger.info("Queries are filtered to match the golden dataset.")

    # 6. Query the database with missing retrievals and save the results to a JSON file.
    retrieve(queries)
    logger.info("Retrievals exist on a file.")

    # 7. Load results for evaluation.
    results = [read_json(f) for f in DIR_RETRIEVALS.iterdir()]
    logger.info("Retrievals loaded and ready for evaluation.")

    # 8. Evaluate.
    evaluation = [evaluate_retrieval(res, 20, golden) for res in results]
    logger.info("Evaluation done.")

    # 9. Write the evaluation to a JSON file.
    to_json(evaluation, (DIR_EVALUATIONS / "evals.json"))
    logger.info("Evaluations saved to file.")

    logger.info(f"Script ran for: {round(perf_counter() - start, 3)}")


if __name__ == "__main__":
    main()

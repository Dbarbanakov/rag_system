from time import perf_counter

from my_project.db_scripts.db import db_init
from my_project.logger import setup_logging
from my_project.scripts.evals import DIR_EVALUATIONS, evaluate_retrieval
from my_project.scripts.load_data import get_dataset_scifact
from my_project.scripts.retriever import DIR_RETRIEVALS, check_retrievals
from my_project.scripts.validation import valid_dataset
from my_project.utils.helpers import get_golden, read_json, to_json


def main() -> None:
    start = perf_counter()
    setup_logging()

    # 1. Get the Dataset.
    dataset = get_dataset_scifact()

    # 2. Validate.
    corpus, queries_all, qrels = valid_dataset(dataset)

    # 3. Check / Create vector db.
    db_init(corpus)

    # 4. Prepare the Golden set.
    golden = get_golden(qrels)

    # 5. Filter queries that exist only in the Golden set.
    queries = [q for q in queries_all if q.id in golden]

    # 6. Query the database with missing retrievals and save the results to a JSON file.
    check_retrievals(queries)

    # 7. Load results for evaluation.
    results = [read_json(f) for f in DIR_RETRIEVALS.iterdir()]

    # 8. Evaluate.
    writes = [evaluate_retrieval(res, 20, golden) for res in results]

    # 9. Write the evaluation to a JSON file.
    to_json(writes, (DIR_EVALUATIONS / "evals.json"))

    print(f"Script ran for: {round(perf_counter() - start, 3)}")


if __name__ == "__main__":
    main()

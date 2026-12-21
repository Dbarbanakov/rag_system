from time import perf_counter

from my_project.db_scripts.db import db_init
from my_project.logger import setup_logging
from my_project.scripts.evals import DIR_EVALUATIONS, evaluate_retrieval
from my_project.scripts.load_data import get_dataset_scifact
from my_project.scripts.retriever import do_stuff
from my_project.scripts.validation import valid_dataset
from my_project.utils.helpers import get_golden, to_json


def main() -> None:
    start = perf_counter()
    setup_logging()

    dataset = get_dataset_scifact()

    corpus, queries_all, qrels = valid_dataset(dataset)

    db_init(corpus)

    golden = get_golden(qrels)
    queries = [q for q in queries_all if q.id in golden]

    evals_list = list()
    for k in [5, 10, 25, 20]:
        rows = do_stuff(queries, k)

        store = {}
        for row in rows:
            name, rows = row

            evaluation = evaluate_retrieval(rows, k, golden)
            store[f"{name}@{k}"] = evaluation

        evals_list.append(store)
    to_json(evals_list, (DIR_EVALUATIONS / "evals.json"))

    print(f"Script ran for: {round(perf_counter() - start, 3)}")


if __name__ == "__main__":
    main()

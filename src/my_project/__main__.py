from time import perf_counter

from my_project.logger import setup_logging
from my_project.scripts.evals import get_golden, run_evals
from my_project.utils.validation import valid_dataset


def main() -> None:
    start = perf_counter()

    setup_logging()

    corpus, queries_all, qrels = valid_dataset()

    golden = get_golden(qrels)

    queries = [q for q in queries_all if q.id in golden]

    run_evals(queries, golden)

    print(f"Script ran for: {round(perf_counter() - start, 3)}")


if __name__ == "__main__":
    main()

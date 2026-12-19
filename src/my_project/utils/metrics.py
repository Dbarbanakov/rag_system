def recall_k(k: int, docs: list[int], golden_docs: list[int]) -> float:
    return len(set(golden_docs) & set(docs[:k])) / len(golden_docs)


def precision_k(k: int, docs: list[int], golden_docs: list[int]) -> float:
    return len(set(golden_docs).intersection(set(docs[:k]))) / k


def mrr_k(k: int, docs: list[int], golden_docs: list[int]) -> float:
    for i, doc in enumerate(docs[:k], start=1):
        if doc in golden_docs:
            return 1 / i
    return 0

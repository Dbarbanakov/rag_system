# - Recall@k

# Question it answers:
# Of all the relevant documents that exist for this query,
# what fraction appear in the top k results?

# Example:
# A query has 4 relevant chunks in the corpus, retriever returns 10 chunks,
# and 3 of the 4 are among them.
# Recall@10 = 3/4 = 0.75

# -------------------------

# - nDCG@10 - Normalized Discounted Cumulative Gain

# Question it answers:
# How good is the ranking in the top 10, giving more credit to relevant documents
# placed higher and (optionally) to more highly relevant documents?

# 1. Cumulative Gain (CG) sums relevance grades in the top k.
# 2. Discounted Cumulative Gain (DCG) penalizes lower ranks with a logarithmic discount.
# 3. Normalized DCG (nDCG) divides by the best possible DCG
#    (the "ideal" ordering of the same documents), so scores are comparable
#    across queries:
#   nDCG@k = DCG@k / IDCG@k

# Example:
# graded relevance:
# 3 -perfect, 2 - good, 1 - marginal, 0 - irrelevant

# Suppose the top 5 returned have relevance [2, 3, 0, 1, 0]:
# Ideal order would be [3, 2, 1, 0, 0]:

# DCG = 2/1 + 3/1.585 + 0/2 + 1/2.32 + 0/2.585 ≈ 2 + 1.893 + 0 + 0.431 ≈ 4.32
# IDCG = 3/1 + 2/1.585 + 1/2 ≈ 3 + 1.262 + 0.5 ≈ 4.76
# nDCG ≈ 4.32 / 4.76 ≈ 0.91

from qdrant_client import QdrantClient
from tqdm import tqdm

from data_sets import questions, relations
from searches import dense_plain


def recall_n(n):

    recalls = dict()

    for query in tqdm(questions, total=len(questions)):
        results = dense_plain(query, client, n)

        ids = [p.payload["id"] for p in results]
        answers_ids = relations[query["_id"]]

        check = [a for a in answers_ids if a in ids]
        recall = len(check) / len(answers_ids)
        recalls[str(recall)] = recalls.get(str(recall), 0) + 1

    return recalls


try:
    client = QdrantClient(path="db")

    recall_10 = recall_n(10)
    recall_20 = recall_n(20)

    print("\nRecall@10:")
    print(recall_10)
    calc_10 = sum([float(k) * v for k, v in recall_10.items()]) / len(questions)
    print(calc_10)

    print("\nRecall@20:")
    print(recall_20)
    calc_20 = sum([float(k) * v for k, v in recall_20.items()]) / len(questions)
    print(calc_20)


finally:
    client.close()

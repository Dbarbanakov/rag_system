## Recall@k

#### Question it answers:
Of all the relevant documents that exist for this query,what fraction appear in the top k results?

##### Example:
A query has 4 relevant chunks in the corpus, retriever returns 10 chunks,and 3 of the 4 are among them.
Recall@10 = 3/4 = 0.75



## nDCG@10 - Normalized Discounted Cumulative Gain

#### Question it answers:
How good is the ranking in the top 10, giving more credit to relevant documents placed higher and (optionally) to more highly relevant documents?

1. Cumulative Gain (CG) sums relevance grades in the top k.
2. Discounted Cumulative Gain (DCG) penalizes lower ranks with a logarithmic discount.
3. Normalized DCG (nDCG) divides by the best possible DCG (the "ideal" ordering of the same documents), so scores are comparable across queries:
    nDCG@k = DCG@k / IDCG@k

##### Example:
graded relevance:(3 -perfect, 2 - good, 1 - marginal, 0 - irrelevant)

Suppose the top 5 returned have relevance [2, 3, 0, 1, 0]:
Ideal order would be [3, 2, 1, 0, 0]:

DCG = 2/1 + 3/1.585 + 0/2 + 1/2.32 + 0/2.585 ≈ 2 + 1.893 + 0 + 0.431 ≈ 4.32
IDCG = 3/1 + 2/1.585 + 1/2 ≈ 3 + 1.262 + 0.5 ≈ 4.76

nDCG ≈ 4.32 / 4.76 ≈ 0.91

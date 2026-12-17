## Retrieval Latency

#### Question it answers:
How much time does it take from passing a query to receiving the retrieved documents.

##### Types of latency.
- Average latency -	Average time required to retrieve documents across all queries.
- Median latency (P50) - Time within which 50% of queries are completed.
- P95 latency -	Time within which 95% of queries are completed.
- Maximum latency -	Longest observed retrieval time.
- Throughput - Number of queries the retrieval system can process per second.


| Metric | Purpose |
| --- | --- |
| Precision@k | Relevance of retrieved chunks |
| Recall@k | Coverage of relevant information |
| MRR | Position of the first relevant result |
| NDCG@k | Quality of ranking, considering relevance and position |
| Faithfulness | Whether generated answers are supported by retrieved context |
| Answer Relevancy | Whether the generated answer addresses the query |


## Precision@k
#### Question it answers:
How many retrieved chunks are relevant?
$$
Precision@K =
\frac{\text{Relevant documents in top K}}
{\text{K}}
$$
##### Example:
10 documents were retrieved, out of which, 4 were relevant -> 
Precision@10 = 4 / 10 = 0.4

## Recall@k
#### Question it answers:
How many of all relevant chunks were retrieved?
$$
Recall@K =
\frac{\text{Relevant documents in top K}}
{\text{Total relevant documents}}
$$
##### Example:
10 documents were retrieved, the query has a total of 4 relevant documents in the corpus and 3 were present in the retrieval.
Recall@10 = 3/4 = 0.75

## MRR - Mean Reciprocal Rank
#### Question it answers:
How early the first relevant document appears.
$$
MRR = \frac{1}{N}\sum_{i=1}^{N}\frac{1}{rank_i}
$$
    - N = Number of queries.
    - rank_i = Position of the first relevant document for query \(i\).
    - If no relevant document is retrieved, its reciprocal rank is 0.
##### Example:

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

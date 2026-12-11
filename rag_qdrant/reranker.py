from fastembed.rerank.cross_encoder import TextCrossEncoder


def rerank_results_v2(query: str, chunks: list[str]) -> list[tuple[int, float]]:
    encoder = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")

    new_scores = list(
        encoder.rerank(query, chunks)
    )  # returns scores between query and each document

    ranking = [
        (i, score) for i, score in enumerate(new_scores)
    ]  # saving document indices
    ranking.sort(
        key=lambda x: x[1], reverse=True
    )  # sorting them in order of relevance defined by reranker

    return ranking

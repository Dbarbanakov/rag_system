from fastembed.rerank.cross_encoder import TextCrossEncoder


def rerank_results(query: str, chunks: list[dict]) -> list[int]:
    encoder = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")

    retrieved_chunks = [res["chunk"] for res in chunks]

    # Create a list of indexes of each retrieved chunk.
    chunk_ids = [i["id"] for i in chunks]
    # Get the scores from the reranker - how relevant is each chunk to the query.
    scores = encoder.rerank(query, retrieved_chunks)
    # Create a list of tuples - each tuple having a score and index.
    score_to_id = list(zip(scores, chunk_ids, strict=True))
    # Sort in ascending order that list by the first item in each tuple - our score.
    score_to_id.sort(reverse=True)
    # Create a list of the second element from each tuple.
    # That way we have a list of chunk indexes sorted by score from the reranker.
    reranked_chunk_ids = [mapping[1] for mapping in score_to_id]

    return reranked_chunk_ids

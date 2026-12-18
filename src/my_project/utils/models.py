from fastembed.rerank.cross_encoder import TextCrossEncoder

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
ENCODER_MODEL = "jinaai/jina-reranker-v1-turbo-en"

RERANKER = TextCrossEncoder(ENCODER_MODEL)

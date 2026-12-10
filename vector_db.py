from pathlib import Path

import faiss

from embeddings import embeddings

if (Path.cwd() / "db/faiss_db.index").exists():
    index = faiss.read_index("db/faiss_db.index")
    print(f"Loaded: {index.ntotal} vectors.\n")

else:
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)
    faiss.write_index(index, "db/faiss_db.index")

    print(f"Number of indexed documents: {index.ntotal}")
    print(f"Embedding dimensions: {dimension}\n")

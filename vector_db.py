from pathlib import Path

import faiss

from embeddings import embeddings, file_name

filepath = f"db/{file_name}.index"

if (Path.cwd() / filepath).exists():
    index = faiss.read_index(filepath)
    print(f"Loaded: {index.ntotal} vectors.\n")

else:
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)
    faiss.write_index(index, filepath)

    print(f"Number of indexed documents: {index.ntotal}")
    print(f"Embedding dimensions: {dimension}\n")

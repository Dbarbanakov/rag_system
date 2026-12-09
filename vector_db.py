from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()
model = "gpt-6-luna"


def create_embeddings(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small", input=texts, dimensions=512
    )

    embeddings = [item.embedding for item in response.data]

    return np.array(embeddings, dtype=np.float32)


def chunk_text(text_file):
    with open(text_file) as file:
        text = file.read()

    chunk_size = 500
    overlap = chunk_size // 10
    chunks = []

    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i : i + chunk_size])

    return chunks


if (Path.cwd() / "documents.index").exists():
    index = faiss.read_index("documents.index")
    print("Loaded:", index.ntotal, "vectors")
else:
    chunks = chunk_text("universe.txt")

    embeddings = create_embeddings(chunks)

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)
    faiss.write_index(index, "documents.index")

    print("Number of indexed documents:", index.ntotal)
    print("Embedding dimensions:", dimension)

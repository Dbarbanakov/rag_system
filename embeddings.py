from ast import literal_eval
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


client = OpenAI()

file_name = "universe"
text_file = Path.cwd() / f"data/{file_name}.txt"
csv_file = Path.cwd() / f"db/{file_name}.csv"


def chunk_text(text_file: Path) -> list[str]:
    with open(text_file) as file:
        text = file.read().replace("\n", " ")

    chunk_size = 500
    overlap = chunk_size // 10
    chunks = []

    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i : i + chunk_size])

    return chunks


def create_embeddings(texts: list[str]) -> npt.NDArray[np.float32]:
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)

    openai_embeddings = [item.embedding for item in response.data]

    return np.array(openai_embeddings, dtype=np.float32)


chunks = chunk_text(text_file)

if csv_file.exists():
    df = pd.read_csv(csv_file)

    df["embedding"] = df.embedding.apply(literal_eval).apply(np.array)
    embeddings = np.stack(df["embedding"]).astype(np.float32)

else:
    embeddings = create_embeddings(chunks)

    df = pd.DataFrame({"id": range(len(embeddings)), "embedding": embeddings.tolist()})

    df.to_csv(csv_file, index=False)
    print("Embeddings exported to a csv file.\n")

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


def from_csv(file: Path) -> npt.NDArray[np.float32]:
    df = pd.read_csv(file)

    df["embedding"] = df.embedding.apply(literal_eval).apply(np.array)

    return np.stack(df["embedding"]).astype(np.float32)


def to_csv(file: Path, data: npt.NDArray[np.float32]) -> None:
    df = pd.DataFrame({"id": range(len(data)), "embedding": data.tolist()})

    df.to_csv(file, index=False)

    print("Embeddings exported to a csv file.\n")


chunks = chunk_text(text_file)

if csv_file.exists():
    embeddings = from_csv(csv_file)

else:
    embeddings = create_embeddings(chunks)
    to_csv(csv_file, embeddings)

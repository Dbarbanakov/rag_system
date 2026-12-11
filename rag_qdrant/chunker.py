from pathlib import Path


def chunk_text(text_file: Path) -> list[str]:
    with open(text_file) as file:
        text = file.read().replace("\n", " ")

    chunk_size = 500
    overlap = chunk_size // 10
    chunks = []

    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i : i + chunk_size])

    return chunks


data = Path(__file__).parents[1] / "data/universe.txt"
chunks = chunk_text(data)

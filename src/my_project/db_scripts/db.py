import logging

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Document,
    Modifier,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)
from tqdm import tqdm

from my_project.config import DENSE_MODEL, SPARSE_MODEL
from my_project.scripts.validation import CorpusDoc

logger = logging.getLogger(__name__)


def db_init(corpus: list[CorpusDoc]) -> None:

    try:
        client = QdrantClient(path="data/db")

        if not client.collection_exists("scifact"):
            client.create_collection(
                collection_name="scifact",
                vectors_config={
                    "dense": VectorParams(
                        size=client.get_embedding_size(DENSE_MODEL),
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(modifier=Modifier.IDF)
                },
            )

            points = [
                PointStruct(
                    id=i + 1,
                    vector={
                        "dense": Document(text=doc.text, model=DENSE_MODEL),
                        "sparse": Document(text=doc.text, model=SPARSE_MODEL),
                    },
                    payload={
                        "id": doc.id,
                        "title": doc.title,
                        "text": doc.text,
                    },
                )
                for i, doc in enumerate(corpus)
            ]

            client.upload_points(
                "scifact", points=tqdm(points, desc="Uploading points ...")
            )

            print(f"Database created with {client.count('scifact').count} points.")

    except Exception:
        logging.exception("There is a problem with the database.")

    finally:
        if client.count("scifact").count == len(corpus):
            logging.info(
                f"Collection size matches the number of documents: {len(corpus)}"
            )

        else:
            logging.error(
                "There is mismatch between the number of points and documents."
            )
        client.close()

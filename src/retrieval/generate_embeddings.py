
import json
import uuid
from pathlib import Path

from sentence_transformers import SentenceTransformer
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)

from src.retrieval.vector_store import client


# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = ROOT / "data" / "chunks" / "academic_chunks.jsonl"

COLLECTION_NAME = "academic_papers"

MODEL_NAME = "BAAI/bge-small-en-v1.5"

BATCH_SIZE = 64
VECTOR_SIZE = 384


# ---------------- LOAD MODEL ----------------

print("Loading BGE embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded.")


# ---------------- CREATE COLLECTION ----------------

if client.collection_exists(COLLECTION_NAME):
    print(f"Collection '{COLLECTION_NAME}' already exists.")
else:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )
    print("Qdrant collection created.")


# ---------------- GENERATE AND STORE ----------------

def main():

    batch_records = []
    total_processed = 0

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:

        for line in file:

            record = json.loads(line)
            batch_records.append(record)

            if len(batch_records) >= BATCH_SIZE:

                store_batch(batch_records)

                total_processed += len(batch_records)

                print(f"Processed: {total_processed}")

                batch_records = []

        # Process remaining records
        if batch_records:

            store_batch(batch_records)

            total_processed += len(batch_records)

    print("\n========== EMBEDDING SUMMARY ==========")
    print("Total embeddings stored:", total_processed)
    print("Collection:", COLLECTION_NAME)

    collection_info = client.get_collection(COLLECTION_NAME)

    print("Qdrant points:", collection_info.points_count)


def store_batch(records):

    texts = [record["text"] for record in records]

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    points = []

    for record, embedding in zip(records, embeddings):

        # Generate deterministic UUID for Qdrant
        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_DNS,
                record["chunk_id"]
            )
        )

        points.append(
            PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload={
                    "chunk_id": record["chunk_id"],
                    "document_id": record["document_id"],
                    "title": record.get("title"),
                    "original_filename": record.get("original_filename"),
                    "total_pages": record.get("total_pages"),
                    "chunk_index": record["chunk_index"],
                    "text": record["text"]
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )


# ---------------- EXECUTION ----------------

if __name__ == "__main__":

    try:
        main()

    finally:
        client.close()

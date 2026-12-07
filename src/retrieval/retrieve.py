
from pathlib import Path

from sentence_transformers import SentenceTransformer
from src.retrieval.vector_store import client


# ---------------- CONFIGURATION ----------------

MODEL_NAME = "BAAI/bge-small-en-v1.5"

COLLECTION_NAME = "academic_papers"

TOP_K = 3


# ---------------- LOAD MODEL ----------------

print("Loading BGE embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded.")


# ---------------- RETRIEVAL FUNCTION ----------------

def retrieve_documents(query: str, top_k: int = TOP_K):

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    # Convert query into embedding
    query_embedding = model.encode(
        query.strip(),
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # Search Qdrant
    search_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        limit=top_k,
        with_payload=True
    ).points

    retrieved_chunks = []

    for result in search_results:

        payload = result.payload or {}

        retrieved_chunks.append({
            "chunk_id": payload.get("chunk_id"),
            "document_id": payload.get("document_id"),
            "title": payload.get("title"),
            "original_filename": payload.get("original_filename"),
            "chunk_index": payload.get("chunk_index"),
            "text": payload.get("text"),
            "score": result.score
        })

    return retrieved_chunks


# ---------------- TEST FUNCTION ----------------

if __name__ == "__main__":

    try:
        query = input("\nEnter your research question: ")

        results = retrieve_documents(query)

        print("\n========== RETRIEVAL RESULTS ==========")

        if not results:
            print("No relevant documents found.")

        for index, result in enumerate(results, start=1):

            print(f"\n--- Result {index} ---")
            print("Title:", result["title"])
            print("Document ID:", result["document_id"])
            print("Chunk ID:", result["chunk_id"])
            print("Similarity Score:", round(result["score"], 4))
            print("\nText:")
            print(result["text"])

    finally:
        client.close()

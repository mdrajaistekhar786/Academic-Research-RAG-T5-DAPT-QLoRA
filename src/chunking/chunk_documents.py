
import json
from pathlib import Path
from transformers import AutoTokenizer

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEXT_DIR = PROJECT_ROOT / "data" / "processed" / "text"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata" / "documents"
OUTPUT_DIR = PROJECT_ROOT / "data" / "chunks"

OUTPUT_FILE = OUTPUT_DIR / "academic_chunks.jsonl"

# Chunking configuration
MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 350
CHUNK_OVERLAP = 50

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def split_into_paragraphs(text):
    return [
        p.strip()
        for p in text.split("\n")
        if p.strip()
    ]


def create_chunks(text):
    paragraphs = split_into_paragraphs(text)

    chunks = []
    current_tokens = []

    for paragraph in paragraphs:
        paragraph_tokens = tokenizer.encode(
            paragraph,
            add_special_tokens=False
        )

        # Split paragraphs that exceed chunk size
        if len(paragraph_tokens) > CHUNK_SIZE:
            if current_tokens:
                chunks.append(current_tokens)
                current_tokens = current_tokens[-CHUNK_OVERLAP:]

            start = 0
            while start < len(paragraph_tokens):
                end = start + CHUNK_SIZE
                piece = paragraph_tokens[start:end]

                if len(piece) == 0:
                    break

                chunks.append(piece)

                if end >= len(paragraph_tokens):
                    break

                start = end - CHUNK_OVERLAP

            current_tokens = []
            continue

        # Add paragraph if it fits
        if len(current_tokens) + len(paragraph_tokens) <= CHUNK_SIZE:
            current_tokens.extend(paragraph_tokens)

        else:
            if current_tokens:
                chunks.append(current_tokens)

            current_tokens = (
                current_tokens[-CHUNK_OVERLAP:]
                + paragraph_tokens
            )

    if current_tokens:
        chunks.append(current_tokens)

    return [
        tokenizer.decode(tokens, skip_special_tokens=True).strip()
        for tokens in chunks
        if tokens
    ]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    text_files = sorted(TEXT_DIR.glob("*.txt"))

    total_chunks = 0
    processed_documents = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

        for text_file in text_files:
            document_id = text_file.stem
            metadata_file = METADATA_DIR / f"{document_id}.json"

            if not metadata_file.exists():
                print(f"Skipping {document_id}: metadata missing")
                continue

            text = text_file.read_text(
                encoding="utf-8",
                errors="replace"
            )

            metadata = json.loads(
                metadata_file.read_text(encoding="utf-8")
            )

            chunks = create_chunks(text)

            for index, chunk_text in enumerate(chunks):
                record = {
                    "chunk_id": f"{document_id}_{index}",
                    "document_id": document_id,
                    "title": metadata.get("title"),
                    "original_filename": metadata.get("original_filename"),
                    "total_pages": metadata.get("total_pages"),
                    "chunk_index": index,
                    "text": chunk_text
                }

                output.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

            total_chunks += len(chunks)
            processed_documents += 1

    print("\n========== CHUNKING SUMMARY ==========")
    print(f"Documents processed : {processed_documents}")
    print(f"Total chunks        : {total_chunks}")
    print(f"Chunk size          : {CHUNK_SIZE} tokens")
    print(f"Chunk overlap       : {CHUNK_OVERLAP} tokens")
    print(f"Output file         : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

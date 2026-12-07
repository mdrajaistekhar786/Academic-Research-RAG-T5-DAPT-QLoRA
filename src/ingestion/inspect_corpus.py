
import json
from pathlib import Path
from collections import Counter

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEXT_DIR = PROJECT_ROOT / "data" / "extracted" / "page_text"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata" / "documents"


def inspect_corpus():

    text_files = {
        file.stem: file
        for file in TEXT_DIR.glob("*.txt")
    }

    metadata_files = {
        file.stem: file
        for file in METADATA_DIR.glob("*.json")
    }

    text_ids = set(text_files)
    metadata_ids = set(metadata_files)

    matched_ids = text_ids & metadata_ids
    missing_metadata = text_ids - metadata_ids
    missing_text = metadata_ids - text_ids

    print("\n========== CORPUS SUMMARY ==========")
    print(f"Extracted text files : {len(text_ids)}")
    print(f"Metadata JSON files  : {len(metadata_ids)}")
    print(f"Matched documents    : {len(matched_ids)}")
    print(f"Missing metadata     : {len(missing_metadata)}")
    print(f"Missing text         : {len(missing_text)}")

    if not matched_ids:
        print("\nNo matching documents found.")
        return

    # Inspect one matched document
    document_id = sorted(matched_ids)[0]

    text_path = text_files[document_id]
    metadata_path = metadata_files[document_id]

    text = text_path.read_text(encoding="utf-8", errors="replace")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print("\n========== SAMPLE DOCUMENT ==========")
    print(f"Document ID : {document_id}")
    print(f"Text length : {len(text):,} characters")
    print(f"Word count  : {len(text.split()):,} words")

    print("\n========== METADATA STRUCTURE ==========")
    print(json.dumps(metadata, indent=2, ensure_ascii=False)[:6000])

    print("\n========== TEXT PREVIEW ==========")
    print(text[:1500])

    if missing_metadata:
        print("\nMissing metadata IDs:", sorted(missing_metadata)[:10])

    if missing_text:
        print("\nMissing text IDs:", sorted(missing_text)[:10])


if __name__ == "__main__":
    inspect_corpus()

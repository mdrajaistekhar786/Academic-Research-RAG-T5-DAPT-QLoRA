
import json
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "data" / "chunks" / "academic_chunks.jsonl"

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")

count = 0
max_tokens = 0
over_limit = 0

with open(INPUT_FILE, encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)
        token_count = len(
            tokenizer.encode(
                record["text"],
                add_special_tokens=True
            )
        )

        count += 1
        max_tokens = max(max_tokens, token_count)

        if token_count > 512:
            over_limit += 1

print("Total chunks:", count)
print("Maximum tokens in a chunk:", max_tokens)
print("Chunks exceeding 512 tokens:", over_limit)

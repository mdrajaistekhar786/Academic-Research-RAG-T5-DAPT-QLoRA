
import re

from src.retrieval.retrieve import retrieve_documents, model


# ---------------- CONFIGURATION ----------------

TOP_K = 3
MAX_ANSWER_SENTENCES = 4

MIN_SENTENCE_WORDS = 8
MIN_RELEVANCE_SCORE = 0.55
MIN_COMBINED_SCORE = 0.60


# ---------------- TEXT CLEANING ----------------

def split_sentences(text):
    """Extract readable academic sentences without over-filtering."""

    if not text:
        return []

    text = re.sub(r"\s+", " ", text).strip()

    raw_sentences = re.split(r"(?<=[.!?])\s+", text)

    valid_sentences = []

    for sentence in raw_sentences:

        sentence = sentence.strip(" \t\n-;,")

        words = sentence.split()

        if len(words) < MIN_SENTENCE_WORDS:
            continue

        # Require sufficient alphabetic content
        alphabetic_chars = sum(c.isalpha() for c in sentence)
        total_chars = sum(not c.isspace() for c in sentence)

        if total_chars == 0:
            continue

        if alphabetic_chars / total_chars < 0.65:
            continue

        # Reject heavily corrupted mathematical text
        if len(re.findall(r"[#<>{}_=]", sentence)) > 4:
            continue

        # Reject citation-only fragments
        if re.match(
            r"^(et al\.|ibid\.|references|bibliography)\b",
            sentence,
            re.I
        ):
            continue

        # Reject equation-heavy sentences
        math_tokens = re.findall(
            r"\b(?:x\d*|k\d*|beta\d*|alpha\d*)\b",
            sentence,
            re.I
        )

        if len(math_tokens) > 4:
            continue

        valid_sentences.append(sentence)

    return valid_sentences


# ---------------- ANSWER GENERATION ----------------

def generate_answer(question, top_k=TOP_K):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    # Step 1: Retrieve relevant chunks
    retrieved_chunks = retrieve_documents(
        question,
        top_k=top_k
    )

    if not retrieved_chunks:
        return {
            "answer": "No relevant information found.",
            "selected_sentences": [],
            "sources": []
        }

    # Step 2: Extract candidate sentences
    candidates = []

    for chunk in retrieved_chunks:

        sentences = split_sentences(
            chunk.get("text", "")
        )

        for sentence_index, sentence in enumerate(sentences):

            candidates.append({
                "text": sentence,
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "title": chunk["title"],
                "retrieval_score": float(chunk["score"]),
                "sentence_index": sentence_index
            })

    if not candidates:
        return {
            "answer": "No complete readable sentences found.",
            "selected_sentences": [],
            "sources": retrieved_chunks
        }

    # Step 3: Encode question
    question_embedding = model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # Step 4: Encode candidate sentences
    sentence_embeddings = model.encode(
        [item["text"] for item in candidates],
        normalize_embeddings=True,
        convert_to_numpy=True,
        batch_size=32
    )

    # Step 5: Calculate semantic similarity
    similarities = sentence_embeddings @ question_embedding

    for index, score in enumerate(similarities):

        candidates[index]["relevance_score"] = float(score)

    # Step 6: Combine retrieval and sentence relevance
    for item in candidates:

        item["combined_score"] = (
            0.75 * item["relevance_score"]
            + 0.25 * item["retrieval_score"]
        )

    # Step 7: Filter weak candidates
    candidates = [
        item for item in candidates
        if (
            item["relevance_score"] >= MIN_RELEVANCE_SCORE
            and item["combined_score"] >= MIN_COMBINED_SCORE
        )
    ]

    if not candidates:
        return {
            "answer": "Insufficient relevant evidence found.",
            "selected_sentences": [],
            "sources": retrieved_chunks
        }

    # Step 8: Rank candidates
    candidates.sort(
        key=lambda item: item["combined_score"],
        reverse=True
    )

    # Step 9: Remove duplicate sentences
    selected = []
    seen = set()

    for item in candidates:

        normalized = re.sub(
            r"\W+",
            " ",
            item["text"].lower()
        ).strip()

        if normalized in seen:
            continue

        selected.append(item)
        seen.add(normalized)

        if len(selected) >= MAX_ANSWER_SENTENCES:
            break

    # Step 10: Preserve original source and sentence order
    selected.sort(
        key=lambda item: (
            item["document_id"] or "",
            item["chunk_id"] or "",
            item["sentence_index"]
        )
    )

    # Step 11: Construct extractive answer
    answer = " ".join(
        item["text"] for item in selected
    )

    return {
        "answer": answer,
        "selected_sentences": selected,
        "sources": retrieved_chunks
    }


# ---------------- MAIN EXECUTION ----------------

if __name__ == "__main__":

    while True:

        question = input(
            "\nEnter your research question (or 'exit'): "
        )

        if question.strip().lower() == "exit":
            break

        try:

            result = generate_answer(question)

            print("\n========== EXTRACTIVE RAG ANSWER ==========")
            print(result["answer"])

            print("\n========== SOURCE REFERENCES ==========")

            for index, source in enumerate(
                result["sources"],
                start=1
            ):

                print(f"\nSource {index}")
                print("Title:", source["title"])
                print("Document ID:", source["document_id"])
                print("Chunk ID:", source["chunk_id"])
                print(
                    "Similarity:",
                    round(source["score"], 4)
                )

            print("\n========== SELECTED SENTENCES ==========")

            for item in result["selected_sentences"]:

                print(
                    f"\nCombined Score: "
                    f"{item['combined_score']:.4f}"
                    f"\nRelevance: "
                    f"{item['relevance_score']:.4f}"
                    f"\nSource: {item['title']}"
                    f"\nSentence: {item['text']}"
                )

        except Exception as error:

            print(f"Error: {error}")

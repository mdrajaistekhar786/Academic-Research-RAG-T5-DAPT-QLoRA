
import json
import csv
import time
import re
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import T5Tokenizer, T5ForConditionalGeneration

from src.retrieval.retrieve import retrieve_documents


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

QA_PATH = ROOT / "src" / "qa_eval_10.json"

BASE_MODEL = "google-t5/t5-small"

TRAINED_MODEL = (
    ROOT / "models" / "t5_dapt_experiments"
    / "early_actual" / "checkpoint-1755"
)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

TOP_K = 3
MAX_INPUT_LENGTH = 512
MAX_NEW_TOKENS = 128

OUTPUT_DIR = ROOT / "results" / "t5_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 2. TEXT NORMALIZATION
# ============================================================

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


# ============================================================
# 3. GENERATION METRICS
# ============================================================

def token_f1(reference, prediction):

    ref = normalize(reference)
    pred = normalize(prediction)

    if not ref or not pred:
        return 0.0

    common = sum((Counter(ref) & Counter(pred)).values())

    precision = common / len(pred)
    recall = common / len(ref)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def rouge_l(reference, prediction):

    ref = normalize(reference)
    pred = normalize(prediction)

    if not ref or not pred:
        return 0.0

    dp = [
        [0] * (len(pred) + 1)
        for _ in range(len(ref) + 1)
    ]

    for i in range(1, len(ref) + 1):
        for j in range(1, len(pred) + 1):

            if ref[i - 1] == pred[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(
                    dp[i - 1][j],
                    dp[i][j - 1]
                )

    lcs = dp[-1][-1]

    precision = lcs / len(pred)
    recall = lcs / len(ref)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


# ============================================================
# 4. RETRIEVAL METRICS
# ============================================================

def calculate_retrieval_metrics(
    retrieved_sources,
    expected_document_id,
    k=TOP_K
):

    top_k_sources = retrieved_sources[:k]

    relevance = [
        1 if str(source.get("document_id")) ==
        str(expected_document_id) else 0
        for source in top_k_sources
    ]

    relevant_count = sum(relevance)

    recall_at_k = 1.0 if relevant_count > 0 else 0.0

    precision_at_k = (
        relevant_count / k if k > 0 else 0.0
    )

    reciprocal_rank = 0.0

    for rank, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            reciprocal_rank = 1 / rank
            break

    return {
        "recall_at_k": recall_at_k,
        "precision_at_k": precision_at_k,
        "mrr": reciprocal_rank
    }


# ============================================================
# 5. MODEL LOADING
# ============================================================

def load_model(model_path):

    print(f"\nLoading model: {model_path}")

    model_location = (
        str(model_path)
        if Path(str(model_path)).exists()
        else model_path
    )

    tokenizer = T5Tokenizer.from_pretrained(model_location)

    model = T5ForConditionalGeneration.from_pretrained(
        model_location
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


# ============================================================
# 6. ANSWER GENERATION
# ============================================================

def generate_answer(
    tokenizer,
    model,
    question,
    context
):
    """
    Generate an answer while preserving the question.
    Tokenizer handles special tokens and input truncation.
    """

    prefix = f"question: {question} context: "
    suffix = " answer:"

    prefix_ids = tokenizer.encode(
        prefix,
        add_special_tokens=False
    )

    suffix_ids = tokenizer.encode(
        suffix,
        add_special_tokens=False
    )

    special_tokens = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    context_budget = (
        MAX_INPUT_LENGTH
        - len(prefix_ids)
        - len(suffix_ids)
        - special_tokens
    )

    if context_budget <= 0:
        raise ValueError(
            "Question is too long for the configured input limit."
        )

    context_ids = tokenizer.encode(
        context,
        add_special_tokens=False
    )

    # Truncate only context.
    context_ids = context_ids[:context_budget]

    # Decode the retained context tokens.
    truncated_context = tokenizer.decode(
        context_ids,
        skip_special_tokens=True
    )

    prompt = (
        f"question: {question} "
        f"context: {truncated_context} "
        "answer:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding=False
    ).to(DEVICE)

    if inputs["input_ids"].shape[1] > MAX_INPUT_LENGTH:
        raise ValueError("Input exceeds T5's maximum input length.")

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=4,
            do_sample=False,
            early_stopping=True
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    latency = time.perf_counter() - start_time

    answer = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    return answer.strip(), latency

# ============================================================
# 7. EMBEDDING MODEL
# ============================================================

def load_embedding_model():

    print("\nLoading embedding model for RAG evaluation...")

    return SentenceTransformer(
        EMBEDDING_MODEL,
        device=DEVICE
    )


def cosine_similarity(vec_a, vec_b):

    denominator = (
        np.linalg.norm(vec_a) *
        np.linalg.norm(vec_b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(vec_a, vec_b) / denominator
    )


# ============================================================
# 8. END-TO-END RAG METRICS
# ============================================================

def calculate_rag_metrics(
    question,
    answer,
    context,
    embedding_model
):

    empty_result = {
        "faithfulness_proxy": 0.0,
        "answer_relevancy_proxy": 0.0,
        "context_precision_proxy": 0.0
    }

    if not answer.strip() or not context.strip():
        return empty_result

    context_sentences = [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+",
            context
        )
        if len(normalize(sentence)) >= 5
    ]

    answer_sentences = [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+",
            answer
        )
        if len(normalize(sentence)) >= 3
    ]

    if not context_sentences or not answer_sentences:
        return empty_result

    texts = (
        [question, answer]
        + context_sentences
        + answer_sentences
    )

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    question_embedding = embeddings[0]
    answer_embedding = embeddings[1]

    context_embeddings = embeddings[
        2:2 + len(context_sentences)
    ]

    answer_sentence_embeddings = embeddings[
        2 + len(context_sentences):
    ]

    # Faithfulness proxy
    supported_count = 0

    for answer_sentence_embedding in answer_sentence_embeddings:

        similarities = [
            cosine_similarity(
                answer_sentence_embedding,
                context_embedding
            )
            for context_embedding in context_embeddings
        ]

        if similarities and max(similarities) >= 0.70:
            supported_count += 1

    faithfulness = (
        supported_count / len(answer_sentence_embeddings)
    )

    # Answer relevancy proxy
    answer_relevancy = cosine_similarity(
        question_embedding,
        answer_embedding
    )

    # Context precision proxy
    relevant_context_count = 0

    for context_embedding in context_embeddings:

        similarity = cosine_similarity(
            question_embedding,
            context_embedding
        )

        if similarity >= 0.50:
            relevant_context_count += 1

    context_precision = (
        relevant_context_count / len(context_embeddings)
    )

    return {
        "faithfulness_proxy": faithfulness,
        "answer_relevancy_proxy": answer_relevancy,
        "context_precision_proxy": context_precision
    }


# ============================================================
# 9. RETRIEVAL AND CONTEXT CACHING
# ============================================================

def retrieve_and_cache_contexts(qa_data):

    print("\nRetrieving and caching contexts...")

    cached_data = []
    retrieval_results = []

    for item in qa_data:

        question = item["question"]

        retrieved = retrieve_documents(
            question,
            top_k=TOP_K
        )

        context = "\n\n".join(
            chunk["text"]
            for chunk in retrieved
            if chunk.get("text")
        )

        sources = [
            {
                "document_id": chunk.get("document_id"),
                "chunk_id": chunk.get("chunk_id"),
                "score": chunk.get("score")
            }
            for chunk in retrieved
        ]

        retrieval_metrics = calculate_retrieval_metrics(
            sources,
            item["source_document_id"],
            TOP_K
        )

        cached_item = {
            "id": item["id"],
            "question": question,
            "ground_truth": item["ground_truth"],
            "source_document_id": item["source_document_id"],
            "source_title": item.get("source_title"),
            "context": context,
            "sources": sources,
            "retrieval_metrics": retrieval_metrics
        }

        cached_data.append(cached_item)

        retrieval_results.append({
            "id": item["id"],
            "question": question,
            "expected_document_id": item["source_document_id"],
            "retrieved_sources": sources,
            **retrieval_metrics
        })

        print(
            f"{item['id']} | "
            f"Recall@{TOP_K}: {retrieval_metrics['recall_at_k']:.2f} | "
            f"Precision@{TOP_K}: {retrieval_metrics['precision_at_k']:.2f} | "
            f"MRR: {retrieval_metrics['mrr']:.2f}"
        )

    return cached_data, retrieval_results


# ============================================================
# 10. EVALUATE ONE MODEL
# ============================================================

def evaluate_model(model_name, model_path, cached_data, embedding_model):

    print("\n" + "=" * 60)
    print(f"Evaluating: {model_name}")
    print("=" * 60)

    tokenizer, model = load_model(model_path)

    model_results = []

    for item in cached_data:

        prediction, latency = generate_answer(
            tokenizer,
            model,
            item["question"],
            item["context"]
        )

        generation_metrics = {
            "token_f1": token_f1(
                item["ground_truth"],
                prediction
            ),
            "rouge_l": rouge_l(
                item["ground_truth"],
                prediction
            ),
            "latency_seconds": round(latency, 4)
        }

        rag_metrics = calculate_rag_metrics(
            item["question"],
            prediction,
            item["context"],
            embedding_model
        )

        result = {
            "id": item["id"],
            "model": model_name,
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "prediction": prediction,
            "source_document_id": item["source_document_id"],
            "sources": item["sources"],
            "retrieval_metrics": item["retrieval_metrics"],
            "generation_metrics": generation_metrics,
            "rag_metrics": rag_metrics
        }

        model_results.append(result)

        print(f"\n{item['id']}: {prediction}")

        print(
            f"Token F1: {generation_metrics['token_f1']:.4f} | "
            f"ROUGE-L: {generation_metrics['rouge_l']:.4f} | "
            f"Latency: {latency:.2f}s"
        )

        print(
            f"Faithfulness proxy: {rag_metrics['faithfulness_proxy']:.4f} | "
            f"Answer relevancy proxy: {rag_metrics['answer_relevancy_proxy']:.4f} | "
            f"Context precision proxy: {rag_metrics['context_precision_proxy']:.4f}"
        )

    del model
    del tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return model_results


# ============================================================
# 11. MODEL-WISE SUMMARY
# ============================================================

def calculate_model_summary(all_results, model_names):

    summary = []

    for model_name in model_names:

        rows = [
            result for result in all_results
            if result["model"] == model_name
        ]

        count = len(rows)

        if count == 0:
            continue

        summary.append({
            "model": model_name,
            "qa_count": count,

            "avg_token_f1": sum(
                r["generation_metrics"]["token_f1"]
                for r in rows
            ) / count,

            "avg_rouge_l": sum(
                r["generation_metrics"]["rouge_l"]
                for r in rows
            ) / count,

            "avg_latency_seconds": sum(
                r["generation_metrics"]["latency_seconds"]
                for r in rows
            ) / count,

            "avg_faithfulness_proxy": sum(
                r["rag_metrics"]["faithfulness_proxy"]
                for r in rows
            ) / count,

            "avg_answer_relevancy_proxy": sum(
                r["rag_metrics"]["answer_relevancy_proxy"]
                for r in rows
            ) / count,

            "avg_context_precision_proxy": sum(
                r["rag_metrics"]["context_precision_proxy"]
                for r in rows
            ) / count
        })

    return summary


# ============================================================
# 12. DIRECT BASE VS TRAINED COMPARISON
# ============================================================

def compare_model_outputs(all_results):

    base_results = {
        r["id"]: r for r in all_results
        if r["model"] == "base_t5"
    }

    trained_results = {
        r["id"]: r for r in all_results
        if r["model"] == "trained_t5"
    }

    comparison_rows = []

    exact_matches = 0

    common_ids = sorted(
        base_results.keys() & trained_results.keys()
    )

    for qa_id in common_ids:

        base = base_results[qa_id]
        trained = trained_results[qa_id]

        base_prediction = base["prediction"].strip()
        trained_prediction = trained["prediction"].strip()

        exact_match = (
            base_prediction.casefold() ==
            trained_prediction.casefold()
        )

        if exact_match:
            exact_matches += 1

        comparison_rows.append({
            "id": qa_id,
            "base_prediction": base_prediction,
            "trained_prediction": trained_prediction,
            "exact_match": exact_match,
            "base_token_f1": base["generation_metrics"]["token_f1"],
            "trained_token_f1": trained["generation_metrics"]["token_f1"],
            "base_rouge_l": base["generation_metrics"]["rouge_l"],
            "trained_rouge_l": trained["generation_metrics"]["rouge_l"]
        })

    total = len(comparison_rows)

    comparison_summary = {
        "qa_pairs_compared": total,
        "exactly_identical_predictions": exact_matches,
        "different_predictions": total - exact_matches,
        "exact_match_rate": (
            exact_matches / total if total else 0.0
        )
    }

    return comparison_rows, comparison_summary


# ============================================================
# 13. SAVE JSON AND CSV
# ============================================================

def save_json(path, data):

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )


def save_csv(path, rows):

    if not rows:
        print(f"No data available for {path.name}")
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 14. MAIN EVALUATION
# ============================================================

def main():

    with open(QA_PATH, "r", encoding="utf-8") as f:
        qa_data = json.load(f)

    if not qa_data:
        raise ValueError("QA evaluation dataset is empty.")

    print(f"Loaded {len(qa_data)} QA pairs")
    print(f"Device: {DEVICE}")

    # Step 1: Retrieve once and cache identical contexts.
    cached_data, retrieval_results = (
        retrieve_and_cache_contexts(qa_data)
    )

    retrieval_summary = {
        "qa_count": len(retrieval_results),

        f"avg_recall_at_{TOP_K}": (
            sum(r["recall_at_k"] for r in retrieval_results)
            / len(retrieval_results)
        ),

        f"avg_precision_at_{TOP_K}": (
            sum(r["precision_at_k"] for r in retrieval_results)
            / len(retrieval_results)
        ),

        "mrr": (
            sum(r["mrr"] for r in retrieval_results)
            / len(retrieval_results)
        )
    }

    save_json(
        OUTPUT_DIR / "retrieval_results.json",
        {
            "summary": retrieval_summary,
            "details": retrieval_results
        }
    )

    # Step 2: Load embedding model for RAG proxy metrics.
    embedding_model = load_embedding_model()

    # Step 3: Evaluate both models on the same cached contexts.
    models_to_evaluate = [
        ("base_t5", BASE_MODEL),
        ("trained_t5", TRAINED_MODEL)
    ]

    all_results = []

    for model_name, model_path in models_to_evaluate:

        model_results = evaluate_model(
            model_name,
            model_path,
            cached_data,
            embedding_model
        )

        all_results.extend(model_results)

    # Step 4: Save detailed results.
    save_json(
        OUTPUT_DIR / "detailed_results.json",
        all_results
    )

    # Step 5: Calculate model-wise summary.
    model_names = [
        name for name, _ in models_to_evaluate
    ]

    summary = calculate_model_summary(
        all_results,
        model_names
    )

    save_csv(
        OUTPUT_DIR / "summary.csv",
        summary
    )

    # Step 6: Direct prediction comparison.
    comparison_rows, comparison_summary = (
        compare_model_outputs(all_results)
    )

    save_csv(
        OUTPUT_DIR / "model_output_comparison.csv",
        comparison_rows
    )

    save_json(
        OUTPUT_DIR / "model_comparison_summary.json",
        comparison_summary
    )

    # Step 7: Save retrieval summary.
    save_csv(
        OUTPUT_DIR / "retrieval_summary.csv",
        [retrieval_summary]
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 60)
    print("FINAL RETRIEVAL EVALUATION")
    print("=" * 60)

    for key, value in retrieval_summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    for row in summary:

        print(f"\n{row['model']}")

        for key, value in row.items():

            if key == "model":
                continue

            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

    print("\n" + "=" * 60)
    print("BASE VS TRAINED OUTPUT COMPARISON")
    print("=" * 60)

    for key, value in comparison_summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\n" + "=" * 60)
    print("OUTPUT FILES")
    print("=" * 60)

    print(f"Detailed results: {OUTPUT_DIR / 'detailed_results.json'}")
    print(f"Model summary: {OUTPUT_DIR / 'summary.csv'}")
    print(f"Retrieval details: {OUTPUT_DIR / 'retrieval_results.json'}")
    print(f"Retrieval summary: {OUTPUT_DIR / 'retrieval_summary.csv'}")
    print(f"Output comparison: {OUTPUT_DIR / 'model_output_comparison.csv'}")
    print(f"Comparison summary: {OUTPUT_DIR / 'model_comparison_summary.json'}")

    del embedding_model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

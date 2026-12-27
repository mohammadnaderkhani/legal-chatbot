
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sklearn.model_selection import train_test_split

from src.data_loader import load_legal_dataset
from src.classifier import classify_question
from src.chatbot import LegalChatbot


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_DIR / "reports"

CATEGORY_ALIASES = {
    "criminal": [
        "criminal", "crime", "criminal law"
    ],
    "family": [
        "family", "family law", "divorce"
    ],
    "contract": [
        "contract", "contract law"
    ],
    "intellectual_property": [
        "intellectual property", "copyright",
        "patent", "trademark"
    ],
    "constitutional": [
        "constitutional", "constitutional law"
    ],
    "labor": [
        "labor", "labour", "employment",
        "labor law", "employment law"
    ],
    "other": [
        "other", "other legal issues", "general"
    ],
}


def clean_text(value):
    if value is None or pd.isna(value):
        return ""

    return str(value).strip()


def normalize_text(value):
    value = clean_text(value).lower()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^\w\s]", "", value)

    return value.strip()


def normalize_category(value):
    if not isinstance(value, str):
        return None

    value = value.strip().lower().replace("_", " ")
    value = " ".join(value.split())

    for category, aliases in CATEGORY_ALIASES.items():
        for alias in aliases:
            if value == alias or alias in value:
                return category

    return None


def extract_category_label(metadata):
    if not isinstance(metadata, dict):
        return None

    possible_fields = [
        "category",
        "topic",
        "legal_area",
        "domain",
        "classification",
        "label",
    ]

    for field in possible_fields:
        value = metadata.get(field)

        if isinstance(value, str):
            category = normalize_category(value)

            if category is not None:
                return category

    return None


def calculate_text_metrics(references, predictions):
    if not references:
        return {
            "bleu": None,
            "rouge_l": None,
            "samples": 0,
        }

    reference_tokens = [
        [reference.lower().split()]
        for reference in references
    ]

    prediction_tokens = [
        prediction.lower().split()
        for prediction in predictions
    ]

    smoothing = SmoothingFunction().method1

    bleu = corpus_bleu(
        reference_tokens,
        prediction_tokens,
        smoothing_function=smoothing,
    )

    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=True,
    )

    rouge_scores = []

    for reference, prediction in zip(
        references,
        predictions,
    ):
        score = scorer.score(
            reference,
            prediction,
        )

        rouge_scores.append(
            score["rougeL"].fmeasure
        )

    return {
        "bleu": round(bleu * 100, 2),
        "rouge_l": round(
            sum(rouge_scores) / len(rouge_scores) * 100,
            2,
        ),
        "samples": len(references),
    }


def evaluate(sample_count=50, seed=42):
    print("\nLoading legal dataset...")

    dataframe = load_legal_dataset()

    print(f"Dataset size: {len(dataframe)}")

    train_df, test_df = train_test_split(
        dataframe,
        test_size=0.20,
        random_state=seed,
        shuffle=True,
    )

    if sample_count > 0:
        test_df = test_df.sample(
            n=min(sample_count, len(test_df)),
            random_state=seed,
        )

    print(f"Training samples: {len(train_df)}")
    print(f"Evaluation samples: {len(test_df)}")

    print("\nInitializing chatbot...")

    chatbot = LegalChatbot(train_df)

    retrieval_threshold = getattr(
        chatbot,
        "relevance_threshold",
        0.20,
    )

    references = []
    predictions = []

    successful_references = []
    successful_predictions = []

    category_results = []
    evaluation_rows = []

    api_errors = 0
    successful_answers = 0
    documents_returned = 0
    accepted_retrievals = 0

    similarity_scores = []

    reference_counter = Counter()

    for index, (_, row) in enumerate(
        test_df.iterrows(),
        start=1,
    ):
        question = clean_text(row.get("question"))
        reference_answer = clean_text(
            row.get("answer")
        )

        metadata = row.get("metadata", {})

        expected_category = extract_category_label(
            metadata
        )

        predicted_category = classify_question(
            question
        )

        if expected_category is not None:
            category_results.append(
                predicted_category == expected_category
            )

        normalized_reference = normalize_text(
            reference_answer
        )

        reference_valid = bool(normalized_reference)

        is_duplicate_reference = (
            reference_counter[normalized_reference] > 0
            if reference_valid
            else False
        )

        if reference_valid:
            reference_counter[normalized_reference] += 1

        print(
            f"\n[{index}/{len(test_df)}] "
            "Evaluating question..."
        )

        try:
            result = chatbot.answer(
                question=question,
                selected_category="all",
            )

        except Exception as error:
            result = {
                "status": "evaluation_error",
                "answer": "",
                "retrieved_documents": [],
                "similarity": 0.0,
                "error": str(error),
            }

        status = result.get(
            "status",
            "unknown",
        )

        retrieved_documents = result.get(
            "retrieved_documents",
            [],
        )

        similarity = float(
            result.get("similarity", 0.0) or 0.0
        )

        documents_count = len(retrieved_documents)

        if documents_count > 0:
            documents_returned += 1
            similarity_scores.append(similarity)

        retrieval_accepted = (
            documents_count > 0
            and similarity >= retrieval_threshold
        )

        if retrieval_accepted:
            accepted_retrievals += 1

        if status == "api_error":
            api_errors += 1

        if status == "success":
            successful_answers += 1
            predicted_answer = clean_text(
                result.get("answer", "")
            )
        else:
            predicted_answer = ""

        if status != "api_error":
            if reference_valid:
                references.append(reference_answer)
                predictions.append(predicted_answer)

                if status == "success":
                    successful_references.append(
                        reference_answer
                    )
                    successful_predictions.append(
                        predicted_answer
                    )

        rouge_value = None

        if reference_valid:
            rouge_scorer_instance = rouge_scorer.RougeScorer(
                ["rougeL"],
                use_stemmer=True,
            )

            rouge_value = rouge_scorer_instance.score(
                reference_answer,
                predicted_answer,
            )["rougeL"].fmeasure

        evaluation_rows.append({
            "question": question,
            "reference_answer": reference_answer,
            "predicted_answer": predicted_answer,
            "reference_valid": reference_valid,
            "duplicate_reference_answer": is_duplicate_reference,
            "expected_category": expected_category or "",
            "predicted_category": predicted_category,
            "category_correct": (
                predicted_category == expected_category
                if expected_category is not None
                else None
            ),
            "status": status,
            "documents_returned": documents_count,
            "retrieval_accepted": retrieval_accepted,
            "similarity": similarity,
            "rouge_l": (
                round(rouge_value * 100, 2)
                if rouge_value is not None
                else None
            ),
            "error": result.get("error", ""),
        })

        print(f"Status: {status}")
        print(f"Documents returned: {documents_count}")
        print(f"Similarity: {similarity:.4f}")

    total_samples = len(test_df)

    text_metrics = calculate_text_metrics(
        references,
        predictions,
    )

    successful_text_metrics = calculate_text_metrics(
        successful_references,
        successful_predictions,
    )

    category_accuracy = None

    if category_results:
        category_accuracy = round(
            sum(category_results)
            / len(category_results)
            * 100,
            2,
        )

    document_return_rate = (
        round(
            documents_returned / total_samples * 100,
            2,
        )
        if total_samples
        else 0
    )

    accepted_retrieval_rate = (
        round(
            accepted_retrievals / total_samples * 100,
            2,
        )
        if total_samples
        else 0
    )

    answer_success_rate = (
        round(
            successful_answers / total_samples * 100,
            2,
        )
        if total_samples
        else 0
    )

    answer_success_rate_excluding_api_errors = (
        round(
            successful_answers
            / (total_samples - api_errors)
            * 100,
            2,
        )
        if total_samples > api_errors
        else None
    )

    average_similarity = (
        round(
            sum(similarity_scores)
            / len(similarity_scores),
            4,
        )
        if similarity_scores
        else None
    )

    duplicate_reference_count = sum(
        1
        for row in evaluation_rows
        if row["duplicate_reference_answer"]
    )

    empty_reference_count = sum(
        1
        for row in evaluation_rows
        if not row["reference_valid"]
    )

    results = {
        "dataset_size": len(dataframe),
        "training_samples": len(train_df),
        "evaluation_samples": total_samples,

        "api_errors": api_errors,

        "successful_answers": successful_answers,
        "answer_success_rate": answer_success_rate,
        "answer_success_rate_excluding_api_errors": (
            answer_success_rate_excluding_api_errors
        ),

        "documents_returned": documents_returned,
        "document_return_rate": document_return_rate,

        "accepted_retrievals": accepted_retrievals,
        "accepted_retrieval_rate": accepted_retrieval_rate,
        "retrieval_similarity_threshold": retrieval_threshold,
        "average_retrieval_similarity": average_similarity,

        "text_evaluation_samples": text_metrics["samples"],
        "bleu": text_metrics["bleu"],
        "rouge_l": text_metrics["rouge_l"],

        "successful_answer_text_samples": (
            successful_text_metrics["samples"]
        ),
        "successful_answer_bleu": (
            successful_text_metrics["bleu"]
        ),
        "successful_answer_rouge_l": (
            successful_text_metrics["rouge_l"]
        ),

        "category_evaluation_samples": len(category_results),
        "category_accuracy": category_accuracy,

        "empty_reference_answers": empty_reference_count,
        "duplicate_reference_answers": duplicate_reference_count,

        "random_seed": seed,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = REPORT_DIR / "evaluation_results.json"
    csv_path = REPORT_DIR / "evaluation_predictions.csv"

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    pd.DataFrame(evaluation_rows).to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 55)
    print("LEGAL CHATBOT EVALUATION RESULTS")
    print("=" * 55)

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nReports saved:")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the Legal Chatbot."
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=50,
        help="Number of evaluation samples. Use 0 for all test samples.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )

    args = parser.parse_args()

    evaluate(
        sample_count=args.samples,
        seed=args.seed,
    )

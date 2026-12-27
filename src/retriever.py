import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import clean_text


CATEGORY_KEYWORDS = {
    "criminal": [
        "criminal",
        "crime",
        "theft",
        "robbery",
        "murder",
        "assault",
        "fraud",
        "burglary",
    ],
    "family": [
        "family",
        "divorce",
        "marriage",
        "custody",
        "spouse",
        "adoption",
        "alimony",
    ],
    "contract": [
        "contract",
        "agreement",
        "breach",
        "obligation",
        "damages",
    ],
    "intellectual_property": [
        "copyright",
        "patent",
        "trademark",
        "intellectual property",
        "infringement",
    ],
    "constitutional": [
        "constitutional",
        "constitution",
        "fundamental rights",
        "freedom of speech",
    ],
    "labor": [
        "labor",
        "labour",
        "employment",
        "employee",
        "employer",
        "dismissal",
        "workplace",
        "wages",
    ],
}


def parse_metadata(value):
    if isinstance(value, dict):
        return value

    if isinstance(value, str):
        try:
            parsed = json.loads(value)

            if isinstance(parsed, dict):
                return parsed

        except (json.JSONDecodeError, TypeError):
            pass

    return {}


class LegalRetriever:

    def __init__(self, dataframe):
        self.dataframe = (
            dataframe.reset_index(drop=True).copy()
        )

        self.dataframe["question"] = (
            self.dataframe["question"]
            .fillna("")
            .astype(str)
        )

        self.dataframe["answer"] = (
            self.dataframe["answer"]
            .fillna("")
            .astype(str)
        )

        self.questions = self.dataframe[
            "question"
        ].tolist()

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=10000,
            sublinear_tf=True
        )

        self.question_vectors = (
            self.vectorizer.fit_transform(
                self.questions
            )
        )

    def matches_category(self, row, category):
        if category in ("all", "other"):
            return True

        metadata = parse_metadata(
            row.get("metadata", {})
        )

        row_topic = str(
            metadata.get("topic", "")
        ).lower()

        searchable_text = (
            row_topic
            + " "
            + str(row["question"]).lower()
            + " "
            + str(row["answer"]).lower()
        )

        keywords = CATEGORY_KEYWORDS.get(
            category,
            []
        )

        return any(
            keyword in searchable_text
            for keyword in keywords
        )

    def retrieve(
        self,
        question: str,
        category: str = "all",
        top_k: int = 3
    ):
        cleaned_question = clean_text(question)

        if not cleaned_question.strip():
            return []

        if top_k <= 0:
            return []

        question_vector = self.vectorizer.transform(
            [cleaned_question]
        )

        similarities = cosine_similarity(
            question_vector,
            self.question_vectors
        ).flatten()

        ranked_indexes = similarities.argsort()[::-1]

        results = []

        for index in ranked_indexes:
            row = self.dataframe.iloc[index]

            if not self.matches_category(
                row,
                category
            ):
                continue

            score = float(similarities[index])

            if score <= 0:
                continue

            metadata = parse_metadata(
                row.get("metadata", {})
            )

            results.append({
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "score": score,
                "source": str(row.get("source", "")),
                "metadata": metadata,
                "jurisdiction": str(
                    metadata.get("jurisdiction", "")
                )
            })

            if len(results) >= top_k:
                break

        return results
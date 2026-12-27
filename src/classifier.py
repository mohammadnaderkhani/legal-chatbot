import re


CATEGORIES = {
    "criminal": "Criminal Law",
    "family": "Family Law",
    "contract": "Contract Law",
    "intellectual_property": "Intellectual Property",
    "constitutional": "Constitutional Law",
    "labor": "Labor and Employment Law",
    "other": "Other Legal Issues",
}


KEYWORDS = {
    "criminal": [
        "theft",
        "robbery",
        "murder",
        "assault",
        "crime",
        "criminal",
        "fraud",
        "arrest",
        "bail",
        "punishment",
        "burglary",
        "criminal offense",
    ],
    "family": [
        "divorce",
        "marriage",
        "custody",
        "child support",
        "adoption",
        "spouse",
        "alimony",
        "inheritance",
        "marital",
    ],
    "contract": [
        "contract",
        "agreement",
        "breach of contract",
        "contractual",
        "obligation",
        "damages",
        "liability",
        "clause",
        "specific performance",
    ],
    "intellectual_property": [
        "copyright",
        "patent",
        "trademark",
        "intellectual property",
        "infringement",
        "licensing",
        "trade secret",
    ],
    "constitutional": [
        "constitution",
        "constitutional",
        "fundamental rights",
        "freedom of speech",
        "human rights",
        "civil rights",
    ],
    "labor": [
        "employee",
        "employer",
        "employment",
        "unfair dismissal",
        "wrongful termination",
        "wages",
        "salary",
        "workplace",
        "labor",
        "labour",
        "overtime",
        "dismissal",
    ],
}


def classify_question(question: str) -> str:
    normalized_question = question.lower()
    scores = {}

    for category, keywords in KEYWORDS.items():
        score = 0

        for keyword in keywords:
            pattern = (
                r"(?<!\w)"
                + re.escape(keyword)
                + r"(?!\w)"
            )

            if re.search(pattern, normalized_question):
                score += len(keyword.split())

        scores[category] = score

    best_category = max(scores, key=scores.get)

    if scores[best_category] == 0:
        return "other"

    return best_category


def get_category_name(category: str) -> str:
    return CATEGORIES.get(
        category,
        CATEGORIES["other"]
    )
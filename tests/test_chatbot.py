import pandas as pd
import pytest

from src.chatbot import LegalChatbot
from src.classifier import classify_question
from src.preprocessing import clean_text, preprocess_dataset
from src.prompts import build_user_prompt


class FakeLLM:

    def generate_answer(
        self,
        question,
        category,
        retrieved_documents,
        jurisdiction=""
    ):
        retrieved_answer = retrieved_documents[0]["answer"]

        return (
            f"Direct Answer: {retrieved_answer}\n\n"
            "This response provides general legal information "
            "only and does not constitute professional legal advice."
        )
@pytest.fixture
def sample_data():
    return pd.DataFrame([
        {
            "question": "What is a criminal offense?",
            "answer": (
                "A criminal offense is an act prohibited "
                "by criminal law."
            ),
            "source": "test_source_1",
            "metadata": {
                "topic": "Criminal Law",
                "jurisdiction": "India"
            }
        },
        {
            "question": "What is a marriage contract?",
            "answer": (
                "A marriage contract describes legal obligations."
            ),
            "source": "test_source_2",
            "metadata": {
                "topic": "Family Law",
                "jurisdiction": "India"
            }
        },
        {
            "question": "What is copyright?",
            "answer": (
                "Copyright protects original creative works."
            ),
            "source": "test_source_3",
            "metadata": {
                "topic": "Intellectual Property",
                "jurisdiction": "India"
            }
        }
    ])


@pytest.fixture
def chatbot(sample_data, monkeypatch):
    monkeypatch.setattr(
        "src.chatbot.LLMClient",
        lambda: FakeLLM()
    )

    return LegalChatbot(sample_data)


def test_clean_text():
    result = clean_text("  HELLO   Legal World!  ")

    assert result == "hello legal world"


def test_preprocess_dataset(sample_data):
    processed = preprocess_dataset(sample_data)

    assert "clean_question" in processed.columns
    assert "clean_answer" in processed.columns


def test_criminal_classification():
    result = classify_question(
        "What is the punishment for murder?"
    )

    assert result == "criminal"


def test_family_classification():
    result = classify_question(
        "How does divorce work?"
    )

    assert result == "family"


def test_contract_classification():
    result = classify_question(
        "What happens after a breach of contract?"
    )

    assert result == "contract"


def test_copyright_classification():
    result = classify_question(
        "What is copyright protection?"
    )

    assert result == "intellectual_property"


def test_unknown_classification():
    result = classify_question(
        "How can I build a spaceship?"
    )

    assert result == "other"


def test_chatbot_initialization(chatbot):
    assert chatbot is not None


def test_empty_question(chatbot):
    result = chatbot.get_response("")

    assert result["status"] == "clarification"


def test_ambiguous_question(chatbot):
    result = chatbot.get_response("Help me")

    assert result["status"] == "clarification"


def test_relevant_question(chatbot):
    result = chatbot.get_response(
        "What is a criminal offense?"
    )

    assert result["status"] == "success"
    assert "criminal" in result["answer"].lower()


def test_unknown_question(chatbot):
    result = chatbot.get_response(
        "How can I build a spaceship?"
    )

    assert result["status"] == "not_found"


def test_category_filter(chatbot):
    result = chatbot.get_response(
        "What is copyright?",
        category="intellectual_property"
    )

    assert result["status"] == "success"
    assert "copyright" in result["answer"].lower()


def test_jurisdiction_passed_to_llm(chatbot):
    result = chatbot.get_response(
        "What is a criminal offense?",
        jurisdiction="India"
    )

    assert result["status"] == "success"


def test_retrieved_document_contains_jurisdiction(chatbot):
    documents = chatbot.retriever.retrieve(
        "What is a criminal offense?",
        category="criminal"
    )

    assert len(documents) > 0
    assert documents[0]["jurisdiction"] == "India"


def test_prompt_contains_jurisdiction():
    documents = [
        {
            "question": "What is copyright?",
            "answer": "Copyright protects original works.",
            "score": 0.9,
            "source": "test_source",
            "jurisdiction": "India",
            "metadata": {
                "jurisdiction": "India"
            }
        }
    ]

    prompt = build_user_prompt(
        question="What is copyright?",
        category="Intellectual Property",
        retrieved_documents=documents,
        jurisdiction="India"
    )

    assert "India" in prompt
    assert "test_source" in prompt
    assert "What is copyright?" in prompt
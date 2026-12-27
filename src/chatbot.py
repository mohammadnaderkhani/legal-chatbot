from src.classifier import (
    classify_question,
    get_category_name
)

from src.retriever import LegalRetriever
from src.llm_client import LLMClient


class LegalChatbot:

    def __init__(self, dataframe):
        self.retriever = LegalRetriever(dataframe)
        self.llm = LLMClient()

        self.relevance_threshold = 0.20

    def is_ambiguous(self, question: str) -> bool:
        question = question.strip().lower()

        if len(question.split()) < 3:
            return True

        vague_phrases = [
            "help me",
            "legal problem",
            "i need help",
            "what should i do",
            "i have a problem",
            "help with a legal issue",
            "i need legal help",
        ]

        return any(
            phrase in question
            for phrase in vague_phrases
        )

    def answer(
        self,
        question: str,
        selected_category: str = "all",
        jurisdiction: str = ""
    ):

        question = question.strip()

        if not question:
            return {
                "answer": "Please enter a question.",
                "category": "other",
                "retrieved_documents": [],
                "similarity": 0.0,
                "status": "empty"
            }

        if self.is_ambiguous(question):
            return {
                "answer": (
                    "Could you provide more details about "
                    "your legal issue? Please also mention "
                    "your country or jurisdiction if possible."
                ),
                "category": "other",
                "retrieved_documents": [],
                "similarity": 0.0,
                "status": "ambiguous"
            }

        detected_category = classify_question(question)

        category = (
            selected_category
            if selected_category != "all"
            else detected_category
        )

        category_name = get_category_name(category)

        retrieved_documents = self.retriever.retrieve(
            question=question,
            category=category,
            top_k=3
        )

        if not retrieved_documents:
            return {
                "answer": (
                    "I could not find relevant legal information "
                    "in the available dataset. Please rephrase "
                    "your question or provide more details."
                ),
                "category": category_name,
                "retrieved_documents": [],
                "similarity": 0.0,
                "status": "not_found"
            }

        best_score = retrieved_documents[0]["score"]

        if best_score < self.relevance_threshold:
            return {
                "answer": (
                    "I could not find a sufficiently relevant "
                    "answer in the available legal dataset. "
                    "Please provide more details or rephrase "
                    "your question."
                ),
                "category": category_name,
                "retrieved_documents": retrieved_documents,
                "similarity": best_score,
                "status": "not_found"
            }

        try:
            generated_answer = self.llm.generate_answer(
                question=question,
                category=category_name,
                retrieved_documents=retrieved_documents,
                jurisdiction=jurisdiction
            )

        except Exception:
            return {
                "answer": (
                    "The language model service is currently "
                    "unavailable. Please try again later."
                ),
                "category": category_name,
                "retrieved_documents": retrieved_documents,
                "similarity": best_score,
                "status": "api_error"
            }

        return {
            "answer": generated_answer,
            "category": category_name,
            "retrieved_documents": retrieved_documents,
            "similarity": best_score,
            "status": "success"
        }

    def get_response(
        self,
        question: str,
        category: str = "all",
        jurisdiction: str = ""
    ):
        result = self.answer(
            question=question,
            selected_category=category,
            jurisdiction=jurisdiction
        )

        if result["status"] in ("empty", "ambiguous"):
            result["status"] = "clarification"

        return result
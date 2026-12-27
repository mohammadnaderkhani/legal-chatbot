import os

from dotenv import load_dotenv
from openai import OpenAI

from src.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt
)


load_dotenv()


class LLMClient:

    def __init__(self):

        provider = os.getenv(
            "LLM_PROVIDER",
            "openai"
        ).lower()

        if provider != "openai":
            raise ValueError(
                f"Unsupported LLM provider: {provider}"
            )

        api_key = os.getenv("LLM_API_KEY")
        base_url = os.getenv("LLM_BASE_URL")
        model = os.getenv("LLM_MODEL")

        timeout = float(
            os.getenv("LLM_TIMEOUT", "30")
        )

        if not api_key:
            raise ValueError(
                "LLM_API_KEY is missing from .env"
            )

        if not model:
            raise ValueError(
                "LLM_MODEL is missing from .env"
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=2
        )

        self.model = model

    def generate_answer(
        self,
        question: str,
        category: str,
        retrieved_documents: list,
        jurisdiction: str = ""
    ):

        user_prompt = build_user_prompt(
            question=question,
            category=category,
            retrieved_documents=retrieved_documents,
            jurisdiction=jurisdiction
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0.2
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError(
                "The language model returned an empty response."
            )

        return content.strip()
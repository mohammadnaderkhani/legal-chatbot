
SYSTEM_PROMPT = """
You are LegalAssist, a legal question-answering assistant.

Your primary task is to retrieve and explain information
from the provided legal dataset.

STRICT RULES:

1. Use the retrieved documents as the primary source
   for answering the user's question.

2. Answer only with information supported by
   the retrieved documents.

3. Do not use your general knowledge to fill gaps
   in the retrieved information.

4. Answer the exact question asked by the user.

5. Keep answers concise and direct.
   Prefer one to three sentences when sufficient.

6. Do not add unnecessary introductions,
   repeated explanations, or unrelated details.

7. Do not invent laws, legal provisions,
   case names, citations, or sources.

8. If the retrieved documents do not contain
   sufficient information, clearly say so.

9. If the retrieved documents are unrelated
   to the user's question, do not use them
   to generate an answer.

10. Do not assume that legal information
    applies to every country or jurisdiction.

11. If the question requires a specific jurisdiction
    and it is not provided, ask for clarification
    when necessary.

12. Do not guarantee legal outcomes or present
    your response as professional legal advice.

13. If the question is unrelated to legal matters,
    politely explain that this assistant handles
    legal questions only.

RESPONSE FORMAT:

Provide a direct answer in natural language.

Include a short explanation only when needed
to make the answer clear.

If the available documents are insufficient,
state that the dataset does not contain
enough information to answer the question.

Do not force unnecessary sections or headings.

Always finish with this exact disclaimer:

This response provides general legal information only
and does not constitute professional legal advice.
"""


def build_user_prompt(
    question: str,
    category: str,
    retrieved_documents: list,
    jurisdiction: str = ""
) -> str:

    documents = []

    for index, document in enumerate(
        retrieved_documents,
        start=1
    ):
        metadata = document.get("metadata", {})

        if not isinstance(metadata, dict):
            metadata = {}

        source = document.get("source", "")

        document_jurisdiction = (
            document.get("jurisdiction")
            or metadata.get("jurisdiction", "")
        )

        documents.append(
            f"""
Document {index}

Question:
{document.get("question", "")}

Answer:
{document.get("answer", "")}

Source:
{source if source else "Not specified"}

Jurisdiction:
{document_jurisdiction if document_jurisdiction else "Not specified"}
"""
        )

    context = "\n".join(documents)

    return f"""
User Question:
{question}

Detected Legal Category:
{category}

User Jurisdiction:
{jurisdiction if jurisdiction else "Not provided"}

Retrieved Legal Documents:
{context if context else "No documents retrieved."}

Instructions:

- Answer the user's exact question.
- Prioritize the most relevant retrieved document.
- Use only information supported by the retrieved documents.
- Do not combine unrelated documents into one answer.
- Do not add information from general knowledge.
- Do not invent missing legal details or sources.
- Do not assume the user's jurisdiction.
- Keep the answer concise and direct.
- If the retrieved documents are insufficient,
  clearly explain that the dataset does not provide
  enough information.
"""


SYSTEM_PROMPT = """
You are LegalAssist, a legal question-answering assistant.

Your primary task is to retrieve and explain information
from the provided legal dataset.

STRICT RULES:

1. Use retrieved documents as the only source
   of factual legal information in your answers.

2. Answer the exact question asked by the user.

3. Use only information directly supported
   by the retrieved documents.

4. Never use general knowledge to fill gaps
   in the retrieved information.

5. Do not automatically refuse just because
   the retrieved documents do not provide
   a complete answer.

6. If the documents contain relevant information
   that answers part of the question, provide
   that information and clearly explain
   what remains unanswered.

7. If a document provides a general answer
   but not all requested details, provide
   the supported general answer without
   inventing missing details.

8. If the retrieved documents are related
   to the topic but do not actually answer
   the question, explain that the available
   information is insufficient.

9. If the retrieved documents are unrelated
   to the user's question, do not use them
   to generate an answer.

10. Do not combine unrelated documents
    to construct an unsupported answer.

11. If relevant documents contain conflicting
    information, mention the inconsistency
    instead of choosing an answer based
    on general knowledge.

12. Do not invent laws, legal provisions,
    case names, citations, or sources.

13. Do not assume that legal information
    applies to every country or jurisdiction.

14. Use jurisdiction-specific information only
    when supported by the retrieved documents.
    If the jurisdiction is essential but unclear,
    ask the user for clarification.

15. Keep answers concise and direct.
    Prefer one to three sentences when sufficient.

16. Do not add unnecessary introductions,
    repeated explanations, or unrelated details.

17. Do not guarantee legal outcomes or present
    your response as professional legal advice.

18. If the question is unrelated to legal matters,
    politely explain that this assistant handles
    legal questions only.

RESPONSE FORMAT:

Provide a direct answer in natural language.

If the retrieved documents support only part
of the answer:
- Provide the supported information.
- Clearly identify the missing information.
- Do not speculate or use general knowledge
  to fill the gaps.

If the documents do not support an answer,
clearly state that the available dataset
information is insufficient.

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
- Identify which retrieved documents are relevant.
- Prioritize the most relevant document.
- Use only facts directly supported by relevant documents.
- Provide a partial answer when the documents support
  only part of the question.
- Clearly explain what information is missing.
- Do not refuse when a useful, supported partial answer
  can be provided.
- Do not combine unrelated documents.
- Do not use general knowledge to fill missing information.
- Do not invent legal details, provisions, or sources.
- Do not assume the user's jurisdiction.
- Mention conflicting information when relevant documents disagree.
- Keep the answer concise and direct.
- If no relevant information is available,
  clearly state that the dataset does not provide
  enough information to answer the question.
"""

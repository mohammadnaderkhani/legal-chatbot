import streamlit as st

from src.data_loader import load_legal_dataset
from src.preprocessing import preprocess_dataset
from src.chatbot import LegalChatbot


st.set_page_config(
    page_title="LegalAssist",
    page_icon="⚖️",
    layout="wide"
)


@st.cache_resource
def initialize_chatbot():

    dataframe = load_legal_dataset()
    dataframe = preprocess_dataset(dataframe)

    chatbot = LegalChatbot(dataframe)

    return chatbot, len(dataframe)


chatbot, dataset_size = initialize_chatbot()


st.title("⚖️ LegalAssist")
st.caption("AI-powered Legal Information Assistant")

st.info(
    "This chatbot provides general legal information only. "
    "It does not replace professional legal advice."
)

st.sidebar.title("Settings")

category_options = {
    "Automatic Detection": "all",
    "Criminal Law": "criminal",
    "Family Law": "family",
    "Contract Law": "contract",
    "Intellectual Property": "intellectual_property",
    "Constitutional Law": "constitutional",
    "Labor and Employment Law": "labor",
    "Other": "other"
}

selected_category_name = st.sidebar.selectbox(
    "Select Legal Category",
    list(category_options.keys())
)

selected_category = category_options[
    selected_category_name
]

st.sidebar.divider()

st.sidebar.metric(
    "Available Legal Records",
    dataset_size
)

st.sidebar.caption(
    "Powered by LegalQA dataset and LLM API"
)


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            if message.get("category"):
                st.caption(
                    f"Category: {message['category']}"
                )

            if message.get("similarity") is not None:
                st.caption(
                    "Retrieval similarity: "
                    f"{message['similarity']:.4f}"
                )


user_question = st.chat_input(
    "Ask your legal question..."
)


if user_question:

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):

        with st.spinner("Analyzing your question..."):

            result = chatbot.answer(
                question=user_question,
                selected_category=selected_category
            )

        st.markdown(result["answer"])

        st.caption(
            f"Category: {result['category']}"
        )

        st.caption(
            f"Status: {result['status']}"
        )

        if result["similarity"] > 0:
            st.caption(
                "Retrieval similarity: "
                f"{result['similarity']:.4f}"
            )

        if result["retrieved_documents"]:

            with st.expander(
                "View Retrieved Legal Documents"
            ):

                for index, document in enumerate(
                    result["retrieved_documents"],
                    start=1
                ):

                    st.markdown(
                        f"**Document {index}**"
                    )

                    st.write(
                        "**Question:**",
                        document["question"]
                    )

                    st.write(
                        "**Answer:**",
                        document["answer"]
                    )

                    st.write(
                        "**Similarity:**",
                        f"{document['score']:.4f}"
                    )

                    if document["source"]:
                        st.write(
                            "**Source:**",
                            document["source"]
                        )

                    st.divider()

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "category": result["category"],
        "similarity": result["similarity"]
    })


if st.sidebar.button("Clear Conversation"):
    st.session_state.messages = []
    st.rerun()
from src.data_loader import load_legal_dataset
from src.preprocessing import preprocess_dataset
from src.chatbot import LegalChatbot


def main():

    print("Loading LegalQA dataset...")

    dataframe = load_legal_dataset()
    dataframe = preprocess_dataset(dataframe)

    print(f"Loaded {len(dataframe)} legal records.")

    chatbot = LegalChatbot(dataframe)

    print("\nLegalAssist is ready.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        result = chatbot.answer(question)

        print("\nLegalAssist:")
        print(result["answer"])

        print(f"\nCategory: {result['category']}")
        print(f"Status: {result['status']}")

        if result["similarity"] > 0:
            print(
                "Similarity: "
                f"{result['similarity']:.4f}"
            )

        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
import os
from operator import itemgetter
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from repository import sync_bug_formats, vector_store, seed_initial_data

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
MODEL_NAME = "qwen3.5:0.8b"

# Fast, short-output LLM for classification
classifier_llm = ChatOllama(
    model=MODEL_NAME,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
    keep_alive=-1,
    reasoning=False,
    num_predict=40,
)

# Higher token ceiling for generating full bug tickets
writer_llm = ChatOllama(
    model=MODEL_NAME,
    base_url=OLLAMA_BASE_URL,
    temperature=0.2,
    keep_alive=-1,
    reasoning=False,
    num_predict=400,
)

retriever = vector_store.as_retriever(search_kwargs={"k": 2})


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)

# Layer 1: Function to Identify bug type
def identify_bug_type(user_input: str) -> str:
    prompt = ChatPromptTemplate.from_template(
        "Classify the bug into ONE category using the context below. "
        "Reply with ONLY the category name.\n\n"
        "Context:\n{context}\n\n"
        "Bug Description: {user_input}"
    )

    chain = (
        {
            "context": itemgetter("user_input") | retriever | format_docs,
            "user_input": itemgetter("user_input"),
        }
        | prompt
        | classifier_llm
        | StrOutputParser()
    )

    return chain.invoke({"user_input": user_input}).strip()

#  Layer 2: Function to identify what information is missing.
def NMI() -> str:
    prompt = ChatPromptTemplate.from_template(
        "You look for information that is missing from your input by referring to required from bug format identified"
    )


# Layer 3: Function to write the bug.
def write_bug_ticket(user_input: str, bug_type: str) -> str:
    prompt = ChatPromptTemplate.from_template(
        "You are a QA engineer. Write a clear, structured bug ticket using the context and bug type.\n"
        "Include: Title, Category, Severity, Steps to Reproduce, Expected Result, and Actual Result.\n\n"
        "Context:\n{context}\n\n"
        "Bug Type: {bug_type}\n"
        "Raw Observation: {user_input}"
    )

    # Retrieve templates/context matching the classified bug_type + description
    chain = (
        {
            "context": (lambda x: f"{x['bug_type']}: {x['user_input']}") | retriever | format_docs,
            "bug_type": itemgetter("bug_type"),
            "user_input": itemgetter("user_input"),
        }
        | prompt
        | writer_llm
        | StrOutputParser()
    )

    return chain.invoke({"user_input": user_input, "bug_type": bug_type}).strip()


def main() -> None:
    seed_initial_data()

    user_input = input("Enter bug description: ").strip()
    if not user_input:
        print("Description cannot be empty.")
        return

    print("\nIdentifying bug type...")
    bug_type = identify_bug_type(user_input)
    print(f"Bug Type: {bug_type}\n")

    print("Generating ticket...")
    ticket = write_bug_ticket(user_input, bug_type)
    print(f"\n--- GENERATED TICKET ---\n{ticket}")


if __name__ == "__main__":
    main()



#  Layer 1: Identify bug type, Layer 2: Identify missing info, Layer 3: Write the bug
# Template for bug ticket generation:
bug_formats = [
    {
        "category": "UI Issues",
        "description": "Issues involving UI elements, menus, HUD and visual interface behaviour.",
        "template": """
        Summary:
        Steps to Reproduce:
        Expected UI Behaviour:
        Actual UI Behaviour:
        Resolution:
        """
    },
    {
        "category": "Gameplay Issues",
        "description": "Issues involving gameplay mechanics, player controls and interactions.",
        "template": """
        Summary:
        Build Version:
        Reproduction Rate:
        Steps to Reproduce:
        Expected Result:
        Actual Result:
        """
    }
]

sync_bug_formats(bug_formats)
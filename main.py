
import os

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from repository import (
    sync_bug_formats,
    find_bug_type_context,
    get_bug_template,
)


# Configuration
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://host.docker.internal:11434"
)

MODEL_NAME = "qwen3.5:0.8b"
MAX_CLARIFICATION_ROUNDS = 5


# LLM for bug classification
classifier_llm = ChatOllama(
    model=MODEL_NAME,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
    keep_alive=-1,
    reasoning=False,
    num_predict=100,
)


# LLM for missing information and ticket generation
writer_llm = ChatOllama(
    model=MODEL_NAME,
    base_url=OLLAMA_BASE_URL,
    temperature=0.2,
    keep_alive=-1,
    reasoning=False,
    num_predict=500,
)


def format_docs(docs) -> str:
    """Convert retrieved documents into readable context."""
    return "\n\n".join(doc.page_content for doc in docs)


# --------------------------------------------------
# Layer 1: Identify bug type
# --------------------------------------------------

def identify_bug_type(user_input: str) -> str:

    docs = find_bug_type_context(user_input)
    context = format_docs(docs)

    prompt = ChatPromptTemplate.from_template(
        """
        You are a game QA engineer.

        Identify the most appropriate bug category based
        on the available categories and their descriptions.

        Only select a category provided in the context.
        Do not invent a category.

        Return ONLY the category name.

        Available Categories:
        {context}

        Bug Description:
        {user_input}
        """
    )

    chain = prompt | classifier_llm | StrOutputParser()

    result = chain.invoke({
                "context": context,
                "user_input": user_input
            }).strip()

    return result.replace("Bug category:", "").strip()


# --------------------------------------------------
# Layer 2: Identify missing information
# --------------------------------------------------

def identify_missing_information(
    user_input: str,
    bug_format: str
) -> str:

    prompt = ChatPromptTemplate.from_template(
        """
        You are a QA assistant reviewing a bug report.

        Compare the user's description against the required
        fields in the bug format.

        Identify information that is:
        - Missing
        - Incomplete
        - Unclear

        Do not assume or invent information.

        If information is missing, ask concise and specific
        follow-up questions.

        If all required information is available,
        reply with exactly: COMPLETE

        Bug Format:
        {bug_format}

        User's Description:
        {user_input}
        """
    )

    chain = prompt | writer_llm | StrOutputParser()

    return chain.invoke({
        "bug_format": bug_format,
        "user_input": user_input
    }).strip()


# --------------------------------------------------
# Layer 3: Generate bug ticket
# --------------------------------------------------

def write_bug_ticket(
    user_input: str,
    bug_type: str,
    bug_format: str
) -> str:

    prompt = ChatPromptTemplate.from_template(
        """
        You are an experienced game QA engineer.

        Write a structured bug ticket using the provided
        bug format and the user's observations.

        Instructions:
        - Follow the provided format.
        - Keep the report clear and technically accurate.
        - Do not invent or assume information.
        - Mark unavailable information as Not Provided.
        - Do not add unnecessary fields.

        Bug Type:
        {bug_type}

        Required Bug Format:
        {bug_format}

        Bug Description:
        {user_input}

        Generate the final bug ticket:
        """
    )

    chain = prompt | writer_llm | StrOutputParser()

    return chain.invoke({
        "bug_type": bug_type,
        "bug_format": bug_format,
        "user_input": user_input
    }).strip()


# --------------------------------------------------
# Main workflow
# --------------------------------------------------

def main() -> None:

    user_input = input("Describe the bug: ").strip()

    if not user_input:
        print("Bug description cannot be empty.")
        return

    # Step 1: Classification
    print("\nIdentifying bug type...")

    bug_type = identify_bug_type(user_input)

    print(f"Identified Bug Type: {bug_type}")

    # Step 2: Retrieve exact template
    bug_format = get_bug_template(bug_type)

    if not bug_format:
        print(f"No template found for: {bug_type}")
        return

    # Step 3: Check for missing information
    for round_number in range(MAX_CLARIFICATION_ROUNDS):

        print("\nChecking for missing information...")

        result = identify_missing_information(
            user_input,
            bug_format
        )

        if result.strip().upper() == "COMPLETE":
            print("All required information is available.")
            break

        print("\nAdditional information required:")
        print(result)

        answer = input("\nYour response: ").strip()

        if not answer:
            print("No additional information provided.")
            break

        # Append clarification to the original description
        user_input += f"\nAdditional Information: {answer}"

    # Step 4: Generate ticket
    print("\nGenerating bug ticket...")

    ticket = write_bug_ticket(
        user_input,
        bug_type,
        bug_format
    )

    print("\n--- GENERATED BUG TICKET ---\n")
    print(ticket)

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


if __name__ == "__main__":
    sync_bug_formats(bug_formats)
    main()

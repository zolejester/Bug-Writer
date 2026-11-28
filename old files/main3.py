from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from repository import vector_store

# Model to be used
# llm = ChatOllama(model="qwen3.5:0.8b", temperature=0)
llm = ChatOllama(
    model="qwen3.5:0.8b",
    base_url="http://host.docker.internal:11434",
    temperature=0,
    keep_alive=-1,
    reasoning=False,
    num_predict=100
)

# User Input
user_input = input("enter your description: ")

def identify_bugtype():
    # 4. Set up the retriever and RAG chain
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})

    # Identify Bug type and Store response
    prompt = ChatPromptTemplate.from_template(
        "Identify bug type based on the following context:\n{context}\n\nuser_input: {user_input}"
    )

    chain = (
        {"context": retriever, "user_input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    print("Invoking chat \n")
    # Create chat instance
    response = chain.invoke(user_input)
    print("chat invoked \n")
    # Output
    print("the bug type is:", response)
    return response

bug_type = identify_bugtype()

def bug_writer():
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    
    # Write the bug
    prompt = ChatPromptTemplate.from_template(
            "writer the bug based on bug type context:\n{context}\n\nuser_input: {user_input}"
        )
    
    chain = (
            {"context": retriever, "user_input": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )
    print("Writing the bug... \n")
        # Create chat instance
    response = chain.invoke(user_input)
        
        # Output
    print("Ticket generated:", response)

bug_writer(bug_type)
    


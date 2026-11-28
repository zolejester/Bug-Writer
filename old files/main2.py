import asyncio
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen3.5:0.8b",
    base_url="http://host.docker.internal:11434",
    temperature=0,
    keep_alive=-1,
    reasoning=False,
    num_predict=100
)
message = input("Say something...")
async def main():
    print("Sending request...", flush=True)

    response = await llm.ainvoke(message)

    print("Content:", repr(response.content))
    print("Additional data:", response.additional_kwargs)

asyncio.run(main())


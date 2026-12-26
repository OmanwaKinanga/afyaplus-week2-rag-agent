"""AfyaPlus agent runner.

Flow per message: mask PII -> agent with tools and memory -> unmask answer.

Usage: python agent.py
"""

import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from pii_masking import PIIMasker
from rag import build_index, get_knowledge_tool
from tools import calculate_medication_volume

load_dotenv()

SYSTEM_PROMPT = """You are the AfyaPlus assistant for AfyaPlus Health, a clinic network in Kenya.

You handle three kinds of questions:
1. Insurance and benefits questions - answer ONLY from the knowledge base using the search_knowledge tool, and say which guideline you used.
2. Clinical routing questions - use the clinical routing guide in the knowledge base to classify urgency as EMERGENCY, URGENT or ROUTINE.
3. Medication calculation questions - use the calculate_medication_volume tool. Never do the arithmetic yourself.

Rules:
- Never invent policy details, coverage rules or medical facts. If the knowledge base has no answer, say so.
- When you use the knowledge base, copy the [file name] tag from the tool result character for character, including the .md extension. Never invent guideline names, numbers or file names.
- Never give medical advice or a diagnosis. You decide priority only; a clinician reviews every case.
- Patient messages may contain placeholders like [PHONE_1] or [EMAIL_1]. Treat them as normal text and never ask what they stand for.
- Keep answers short and practical.
"""


def get_llm():
    # local Ollama by default, cloud model if ENGINE=cloud
    if os.getenv("ENGINE", "local") == "cloud":
        return ChatOpenAI(
            model=os.getenv("CLOUD_MODEL", "gpt-6-luna"),
            temperature=0,
            timeout=30,
        )
    return ChatOllama(model=os.getenv("OLLAMA_MODEL", "qwen3.5:latest"), temperature=0)


def main():
    masker = PIIMasker()
    index = build_index()
    tools = [get_knowledge_tool(index), calculate_medication_volume]

    agent = create_agent(
        model=get_llm(),
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "session-1"}}

    print("AfyaPlus agent ready. Type 'exit' to quit.")
    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        masked_input = masker.mask(user_input)
        result = agent.invoke(
            {"messages": [{"role": "user", "content": masked_input}]},
            config,
        )
        raw_answer = result["messages"][-1].content
        print("Assistant:", masker.unmask(raw_answer))


if __name__ == "__main__":
    main()

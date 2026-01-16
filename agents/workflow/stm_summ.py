import os
import sqlite3
from typing import Optional
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    RemoveMessage,
)

# ============================================================
# ENV + MODEL
# ============================================================
load_dotenv()

DEBUG = os.getenv("DEBUG_CHAT", "true").lower() == "true"

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("BASE_URL", "https://api.openai.com/v1"),
)

# ============================================================
# STATE
# ============================================================
class ChatState(MessagesState):
    summary: Optional[str]

# ============================================================
# DEBUG UTILITIES
# ============================================================
def debug_print_messages(messages, title="MODEL INPUT"):
    if not DEBUG:
        return

    print("\n" + "=" * 70)
    print(f"🧠 {title}")
    print("=" * 70)

    for i, msg in enumerate(messages, start=1):
        if isinstance(msg, SystemMessage):
            role = "SYSTEM"
        elif isinstance(msg, HumanMessage):
            role = "HUMAN"
        elif isinstance(msg, AIMessage):
            role = "AI"
        else:
            role = type(msg).__name__

        content = msg.content.strip().replace("\n", "\n    ")

        print(f"\n[{i}] {role}")
        print(f"    {content}")

    print("\n" + "=" * 70 + "\n")


def debug_state(state, label="STATE"):
    if not DEBUG:
        return

    print("\n" + "-" * 70)
    print(f"📦 {label}")
    print("-" * 70)
    print(f"Summary exists: {bool(state.get('summary'))}")
    print(f"Messages in state: {len(state.get('messages', []))}")
    print("-" * 70 + "\n")

# ============================================================
# NODES
# ============================================================
def chat(state: ChatState):
    debug_state(state, "STATE BEFORE CHAT")

    messages = []

    if state.get("summary"):
        messages.append(
            SystemMessage(
                content=f"Conversation summary:\n{state['summary']}"
            )
        )

    messages.extend(state["messages"])

    debug_print_messages(messages, "CHAT NODE → MODEL INPUT")

    response = model.invoke(messages)

    if DEBUG:
        print("🤖 AI RESPONSE:")
        print(response.content)
        print()

    return {"messages": [response]}


def should_summarize(state: ChatState):
    decision = len(state["messages"]) > 3

    if DEBUG:
        print(
            f"🧠 should_summarize? "
            f"{decision} (messages={len(state['messages'])})"
        )

    return decision


def summarize(state: ChatState):
    debug_state(state, "STATE BEFORE SUMMARIZE")

    existing_summary = state.get("summary")

    if existing_summary:
        prompt = (
            f"Existing summary:\n{existing_summary}\n\n"
            "Extend the summary using the new conversation above."
        )
    else:
        prompt = "Summarize the conversation above."

    messages_for_summary = (
        state["messages"] + [HumanMessage(content=prompt)]
    )

    debug_print_messages(
        messages_for_summary,
        "SUMMARIZE NODE → MODEL INPUT",
    )

    response = model.invoke(messages_for_summary)

    if DEBUG:
        print("📝 NEW SUMMARY:")
        print(response.content)
        print()

    # Keep only last 2 messages verbatim
    messages_to_remove = state["messages"][:-2]

    if DEBUG:
        print(
            f"🧹 Removing {len(messages_to_remove)} old messages "
            f"(keeping last 2)"
        )
        print()

    return {
        "summary": response.content,
        "messages": [
            RemoveMessage(id=m.id) for m in messages_to_remove
        ],
    }

# ============================================================
# GRAPH
# ============================================================
builder = StateGraph(ChatState)

builder.add_node("chat", chat)
builder.add_node("summarize", summarize)

builder.add_edge(START, "chat")
builder.add_conditional_edges(
    "chat",
    should_summarize,
    {True: "summarize", False: END},
)
builder.add_edge("summarize", END)

# ============================================================
# CHECKPOINTER
# ============================================================
os.makedirs("persistence", exist_ok=True)

conn = sqlite3.connect(
    "persistence/db_summ.db",
    check_same_thread=False,
)
checkpointer = SqliteSaver(conn)

workflow = builder.compile(checkpointer=checkpointer)
# workflow= builder.compile()

# ============================================================
# CLI
# ============================================================
def run_cli():
    thread_id = "thread-1"

    print("\n🚀 LangGraph Chatbot")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("Uer: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            print("\n👋 Bye!\n")
            break

        result = workflow.invoke(
            {
                "messages": [HumanMessage(content=user_input)],
                "summary": None,
            },
            config={"configurable": {"thread_id": thread_id}},
        )

        last_msg = result["messages"][-1]
        print(f"AI: {last_msg.content}\n")


if __name__ == "__main__":
    run_cli()

# ============================================================
# EXPORT FOR LANGGRAPH STUDIO
# ============================================================
graph = workflow     # ADD THIS LINE

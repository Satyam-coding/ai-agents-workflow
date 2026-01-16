import sqlite3
from dotenv import load_dotenv
import os

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.messages.utils import trim_messages, count_tokens_approximately


thread_id="thread-1"
# -------------------------------------------------------------------
# ENV + MODEL
# -------------------------------------------------------------------
load_dotenv()

COMMON_KWARGS = {
    "api_key": os.getenv("OPENAI_API_KEY"),
    "base_url": os.getenv("BASE_URL", "https://api.openai.com/v1"),  # fallback
}

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    **COMMON_KWARGS,
)

# -------------------------------------------------------------------
# GRAPH
# -------------------------------------------------------------------
builder = StateGraph(MessagesState)

def call_model(state: MessagesState):

    MAX_TOKENS= 150
    # trimming does not deleter data from DB
    messages= trim_messages(
        state["messages"],
        max_tokens=MAX_TOKENS,
        strategy="last",
        token_counter=count_tokens_approximately
    )
    print('Current Token Count ->', count_tokens_approximately(messages=messages))

    print("Trimmed mssg '''''")
    for msg in messages:
        print(msg.content)
    print("''''''''''")
    response = model.invoke(messages)
    return {"messages": [response]}

builder.add_node("describe", call_model)
builder.add_edge(START, "describe")
builder.add_edge("describe", END)

# Sqlite checkpointer
conn = sqlite3.connect("persistence/graph.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

graph = builder.compile(checkpointer=checkpointer)

# -------------------------------------------------------------------
# INTERACTIVE CLI
# -------------------------------------------------------------------
print("Interactive Chat (type 'exit' or 'quit' to end)\n")

# Fixed config with thread_id
config = {"configurable": {"thread_id": thread_id}}

while True:
    try:
        user_input = input("User: ").strip()
    except KeyboardInterrupt:
        print("\nGoodbye!")
        break

    if user_input.lower() in {"exit", "quit", ""}:
        if user_input:
            print("Goodbye!")
        break

    if not user_input:
        continue

    # ← This is the key: we only send the new user message
    #    → LangGraph loads previous messages from checkpointer automatically
    result = graph.invoke(
        input={"messages": [HumanMessage(content=user_input)]},
        config=config
    )

    # The last message should be the assistant's reply
    ai_message = result["messages"][-1]
    print("AI :", ai_message.content.strip(), "\n")
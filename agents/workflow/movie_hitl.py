import os
import json
import sqlite3
import random
from pydantic import Field
import requests
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt, Command

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool

# ============================================================
# 🔧 LOAD ENV
# ============================================================
load_dotenv()

OMDB_API_KEY = os.getenv("OMDB_API_KEY")


COMMON_KWARGS = {
    "api_key": os.getenv("OPENAI_API_KEY"),
    "base_url": os.getenv("BASE_URL"),  
}

THREAD_ID = "movie-thread-1"

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    **COMMON_KWARGS
)

class Approval(TypedDict):
    decision: bool =Field (description="Approve or reject booking")

decision_llm = llm.with_structured_output(Approval)

# ============================================================
# 🔧 TOOLS
# ============================================================
@tool
def get_movie_details(title: str) -> dict:
    """Fetch movie details from OMDb."""
    try:
        url = f"http://www.omdbapi.com/?t={title}&apikey={OMDB_API_KEY}"
        r = requests.get(url, timeout=8)
        data = r.json()

        if data.get("Response") == "False":
            return {"error": data.get("Error", "Movie not found")}

        return {
            "title": data.get("Title"),
            "year": data.get("Year"),
            "plot": data.get("Plot"),
            "rating": data.get("imdbRating"),
            "poster": data.get("Poster"),
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def book_ticket(quantity: int, title: str):
    """
    HITL tool: pauses execution until human approval.
    Returns the decision result.
    """
    price = random.choice([799, 999, 1299, 1499, 1999])

    decision = interrupt(
        f"Approve booking {quantity} VIP ticket(s) for '{title}' "
        f"at ₹{price} each? Total: ₹{price * quantity}  (yes/no)"
    )

    # approved = str(decision or "").strip().lower() in ["yes", "y", "approve", "ok", "1"]
    approved = decision_llm.invoke(decision)['decision']

    if approved:
        return {
            "success": True,
            "message": f"🎟️ {quantity} VIP ticket(s) for '{title}' booked! "
                       f"Total: ₹{price * quantity}"
        }
    else:
        return {
            "success": False,
            "message": "Booking cancelled by user."
        }

# ============================================================
# 🔧 MODEL + TOOLS
# ============================================================
tools = [get_movie_details, book_ticket]
llm_with_tools = llm.bind_tools(tools)

# ============================================================
# 🔧 NODES
# ============================================================
def chat_node(state):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# ============================================================
# 🔧 GRAPH
# ============================================================
os.makedirs("persistence", exist_ok=True)
conn = sqlite3.connect("persistence/movie_agent.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

builder = StateGraph(MessagesState)

builder.add_node("chat", chat_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chat")
builder.add_conditional_edges("chat", tools_condition)
builder.add_edge("tools", "chat")

graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": THREAD_ID}}

# ============================================================
# 🔧 CLI with improved debug printing
# ============================================================
def run_cli():
    print("\n🎬 Movie Ticket Agent  (type 'exit' / 'quit' to stop)\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        if not user_input:
            continue

        print("\n" + "═" * 70)

        input_data = {"messages": [HumanMessage(content=user_input)]}
        interrupted = False

        while True:
            interrupted = False

            for event in graph.stream(input_data, config, stream_mode="values"):

                # ─── Show what just happened ───────────────────────────────
                if "messages" in event and event["messages"]:
                    last = event["messages"][-1]

                    if isinstance(last, AIMessage):
                        if last.tool_calls:
                            print("→ LLM requested tool calls:")
                            for call in last.tool_calls:
                                print(f"   • {call['name']}")
                                print(f"     args: {json.dumps(call['args'], indent=2)}")
                                print(f"     id:   {call['id']}")
                            print()
                        elif last.content.strip():
                            print("🤖", last.content.strip())
                            print()

                    elif isinstance(last, ToolMessage):
                        print(f"← Tool returned: {last.name}")
                        try:
                            parsed = json.loads(last.content)
                            print(json.dumps(parsed, indent=2, ensure_ascii=False))
                        except json.JSONDecodeError:
                            print(last.content)
                        print()

                # ─── Interrupt handling ────────────────────────────────────
                interrupts = event.get("__interrupt__", [])
                if interrupts:
                    interrupt_obj = interrupts[0]
                    question = interrupt_obj.value

                    print("\n" + "═" * 70)
                    print("🛑  HUMAN APPROVAL REQUIRED")
                    print(question)
                    print("═" * 70 + "\n")

                    decision = input("Your decision ").strip()

                    input_data = Command(resume=decision)
                    interrupted = True
                    break  # restart stream with resume command

            if not interrupted:
                break  # turn finished

        print("═" * 70 + "\n")

if __name__ == "__main__":
    run_cli()
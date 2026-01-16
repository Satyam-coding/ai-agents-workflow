"""
debug.py - View conversation history grouped by turns (User → AI)
"""

import sys
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import HumanMessage, AIMessage

DB_PATH = "persistence/graph.db"
THREAD_ID = "thread-1"

if len(sys.argv) > 1:
    THREAD_ID = sys.argv[1]

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn)

checkpoint_data = checkpointer.get({"configurable": {"thread_id": THREAD_ID}})

if checkpoint_data is None:
    print(f"No checkpoint found for thread '{THREAD_ID}'")
    conn.close()
    sys.exit(0)

# Handle both old/new LangGraph return formats
if isinstance(checkpoint_data, dict):
    checkpoint = checkpoint_data
else:
    try:
        checkpoint = checkpoint_data.checkpoint
    except AttributeError:
        print("Unexpected checkpoint format")
        conn.close()
        sys.exit(1)

messages = checkpoint.get("channel_values", {}).get("messages", [])

if not messages:
    print("No messages found in checkpoint.")
    conn.close()
    sys.exit(0)

# ────────────────────────────────────────────────
print(f"\n=== Conversation History  ({THREAD_ID}) ===\n")
print(f"Total messages: {len(messages)}\n")

i = 1
while i < len(messages):
    msg1 = messages[i-1]   # should be Human
    msg2 = messages[i]     # should be AI

    # User part
    if getattr(msg1, "type", None) in ("human", "HumanMessage"):
        user_content = str(msg1.content).strip()
        print("┌──────────────────────────────────────────────────────┐")
        print(f"USER:\n{user_content}")
        print("│")
    else:
        print(f"[Warning] Expected user message, got: {msg1.type}")
        print("─" * 60)
        i += 1
        continue

    # AI part
    if getattr(msg2, "type", None) in ("ai", "AIMessage"):
        ai_content = str(msg2.content).strip()
        print("AI:")
        print(ai_content)
        print("└──────────────────────────────────────────────────────┘\n")
    else:
        print("[Warning] Expected AI message, got something else")
        print("─" * 60 + "\n")

    i += 2

# If odd number of messages (last is user without reply)
if i == len(messages):
    last_msg = messages[-1]
    if getattr(last_msg, "type", None) in ("human", "HumanMessage"):
        print("┌──────────────────────────────────────────────────────┐")
        print("USER (no reply yet):")
        print(str(last_msg.content).strip())
        print("└──────────────────────────────────────────────────────┘\n")

print("Done.\n")

conn.close()
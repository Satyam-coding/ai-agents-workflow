import os
import operator
from typing import Literal, TypedDict, Annotated

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

# -------------------------------------------------------------------
# ENV + DEBUG
# -------------------------------------------------------------------

load_dotenv()

# Enable LangGraph internal debugging
os.environ["LANGGRAPH_DEBUG"] = "1"

# -------------------------------------------------------------------
# COMMON LLM CONFIG
# -------------------------------------------------------------------

COMMON_KWARGS = {
    "api_key": os.getenv("OPENAI_API_KEY"),
    "base_url": os.getenv("BASE_URL"),  
}

generator_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    **COMMON_KWARGS,
)

evaluator_llm_model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.1,
    **COMMON_KWARGS,
)

optimizer_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
    **COMMON_KWARGS,
)

# -------------------------------------------------------------------
# STRUCTURED OUTPUT (Evaluator)
# -------------------------------------------------------------------

class TweetEvaluation(BaseModel):
    evalaution_result: Literal["approved", "needs_improvement"] = Field(
        description="Final evaluation decision"
    )
    feedback: str = Field(description="Feedback for improving the tweet")


evaluator_llm = evaluator_llm_model.with_structured_output(TweetEvaluation)

# -------------------------------------------------------------------
# STATE DEFINITION
# -------------------------------------------------------------------

class TweetState(TypedDict):
    topic: str
    tweet: str

    tweet_history: Annotated[list[str], operator.add]

    evalaution_result: Literal["approved", "needs_improvement"]
    feedback: str
    feedback_history: Annotated[list[str], operator.add]

    iteration: int
    max_iteration: int


# -------------------------------------------------------------------
# DEBUG UTIL
# -------------------------------------------------------------------

def debug_state(tag: str, state: TweetState):
    print("\n" + "=" * 70)
    print(f"[DEBUG] {tag}")
    for k, v in state.items():
        if isinstance(v, list):
            print(f"{k}: (len={len(v)}) {v[-2:]}")
        else:
            print(f"{k}: {v}")
    print("=" * 70 + "\n")


# -------------------------------------------------------------------
# NODES
# -------------------------------------------------------------------

def generate(state: TweetState):
    debug_state("ENTER generate()", state)

    response = generator_llm.invoke(
        [
            SystemMessage(content="You are a funny and clever Twitter/X influencer."),
            HumanMessage(
                content=f"""
Write a short, original, and hilarious tweet on the topic: "{state['topic']}".

Rules:
- Do NOT use question-answer format.
- Max 280 characters.
- Use observational humor, irony, sarcasm, or cultural references.
- Think in meme logic, punchlines, or relatable takes.
- Use simple, day to day English.
"""
            ),
        ]
    ).content

    print("[DEBUG] Generated Tweet:\n", response)

    return {
        "tweet": response,
        "tweet_history": [response],
    }


def evalaute(state: TweetState):
    debug_state("ENTER evaluate()", state)

    response = evaluator_llm.invoke(
        [
            SystemMessage(
                content="You are a ruthless, no-laugh-given Twitter critic."
            ),
            HumanMessage(
                content=f"""
Evaluate the following tweet:

Tweet:
"{state['tweet']}"

Judge based on:
- Originality
- Humor
- Punchiness
- Virality
- Format

Respond ONLY in structured format.
"""
            ),
        ]
    )

    print("[DEBUG] Evaluation Output:", response)

    return {
        "evalaution_result": response.evalaution_result,
        "feedback": response.feedback,
        "feedback_history": [response.feedback],
    }



def optimize(state: TweetState):
    debug_state("ENTER optimize()", state)

    response = optimizer_llm.invoke(
        [
            SystemMessage(
                content="You punch up tweets for virality and humor."
            ),
            HumanMessage(
                content=f"""
Improve the tweet based on this feedback:

Feedback:
"{state['feedback']}"

Topic: "{state['topic']}"

Original Tweet:
"{state['tweet']}"

Rules:
- No Q&A format
- Max 280 characters
"""
            ),
        ]
    ).content

    print("[DEBUG] Optimized Tweet:\n", response)

    return {
        "tweet": response,
        "tweet_history": [response],
        "iteration": state["iteration"] + 1,
    }


# -------------------------------------------------------------------
# ROUTING
# -------------------------------------------------------------------

def route_evaluation(state: TweetState):
    print(
        f"[DEBUG] Routing | result={state['evalaution_result']} "
        f"| iteration={state['iteration']}/{state['max_iteration']}"
    )

    # Approved → END
    if state["evalaution_result"] == "approved":
        return "approved"

    # Max iterations reached → END
    if state["iteration"] >= state["max_iteration"]:
        return "approved"

    # Otherwise → Optimize
    return "needs_improvement"


# -------------------------------------------------------------------
# GRAPH
# -------------------------------------------------------------------

graph = StateGraph(TweetState)

graph.add_node("generate", generate)
graph.add_node("evaluate", evalaute)
graph.add_node("optimize", optimize)

graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate")

graph.add_conditional_edges(
    "evaluate",
    route_evaluation,
    {
        "approved": END,
        "needs_improvement": "optimize",
    },
)

graph.add_edge("optimize", "evaluate")

workflow = graph.compile()

# -------------------------------------------------------------------
# RUN
# -------------------------------------------------------------------

# initial_state: TweetState = {
#     "topic": "Rupee value progress in India",
#     "iteration": 1,
#     "max_iteration": 3,
#     "tweet_history": [],
#     "feedback_history": [],
# }

# result = workflow.invoke(initial_state)

def interactive_cli():
    print("\n🧵 Tweet Generator (LangGraph)")
    print("Type 'exit' to quit\n")

    while True:
        topic = input("Enter tweet topic: ").strip()

        if topic.lower() in {"exit", "quit"}:
            print("👋 Exiting...")
            break

        initial_state = {
            "topic": topic,
            "iteration": 1,
            "max_iteration": 3,
            "tweet_history": [],
            "feedback_history": [],
        }

        result = workflow.invoke(initial_state)

        print("\n✅ FINAL TWEET:")
        print(result["tweet"])
        print("\n🧠 Evaluation:", result["evalaution_result"])
        print("-" * 50)

interactive_cli()
# -------------------------------------------------------------------
# FINAL OUTPUT
# -------------------------------------------------------------------

# print("\n" + "#" * 70)
# print("FINAL RESULT")
# print("#" * 70)
# print("Final Tweet:\n", result["tweet"])
# print("\nEvaluation:", result["evalaution_result"])
# print("Iterations:", result["iteration"])
# print("\nTweet History:")
# for i, t in enumerate(result["tweet_history"], 1):
#     print(f"{i}. {t}")

# print("\nFeedback History:")
# for i, f in enumerate(result["feedback_history"], 1):
#     print(f"{i}. {f}")

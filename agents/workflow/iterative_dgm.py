# from iterative_workflow import workflow
# mermaid_graph = workflow.get_graph().draw_mermaid()

from workflow.movie_hitl import workflow
mermaid_graph = workflow.get_graph().draw_mermaid()


with open("workflow.md", "w") as f:
    f.write("```mermaid\n")
    f.write(mermaid_graph)
    f.write("\n```")

print("Saved workflow.md")

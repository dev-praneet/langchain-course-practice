
from langchain.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, END

from nodes import run_agent_reasoning, tool_node

AGENT_REASON = "agent_reason"
ACT = "act"
LAST = -1

def should_continue(state: MessagesState) -> str:
    if not state["messages"][LAST].tool_calls:
        return END
    return ACT

flow = StateGraph(MessagesState)
flow.add_node(AGENT_REASON, run_agent_reasoning)
flow.set_entry_point(AGENT_REASON)
flow.add_node(ACT, tool_node)
flow.add_conditional_edges(AGENT_REASON, should_continue, {
    ACT: ACT,
    END: END
})
flow.add_edge(ACT, AGENT_REASON)
app = flow.compile()
app.get_graph().draw_mermaid_png(output_file_path="flow.png")

if __name__ == "__main__":
    print("Hello ReAct LangGraph with function calling")
    res = app.invoke({"messages": [HumanMessage(content="What is the temperature in Tokyo? List it and then triple it.")]})
    print(res["messages"][LAST].content)

    # Result:
    # [{'type': 'text', 'text': 'Tokyo is **18.2°C**. Tripled: **54.6°C**. (Source reports the temperature at 12:00.)', 'annotations': [], 'id': 'msg_0eb1eb7e6d84fe36006b2d6f3ed73c87d0a6ba83351b642420', 'phase': 'final_answer'}]

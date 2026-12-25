from dotenv import load_dotenv

from langchain.messages import HumanMessage
from langgraph.graph import StateGraph, MessagesState, END

from chains import generate_chain, reflect_chain

load_dotenv()

GENERATE = "generate"
REFLECT = "reflect"

def generation_node(state: MessagesState):
    return {
        "messages": [generate_chain.invoke({"messages": state["messages"]})]
    }

def reflection_node(state: MessagesState):
    res = reflect_chain.invoke({"messages": state["messages"]})
    return {
        "messages": [HumanMessage(content=res.content)]
    }

def should_continue(state: MessagesState):
    if len(state["messages"]) > 6:
        return END
    return REFLECT

builder = StateGraph(MessagesState)
builder.add_node(GENERATE, generation_node)
builder.set_entry_point(GENERATE)
builder.add_node(REFLECT, reflection_node)
builder.add_conditional_edges(GENERATE, should_continue)
builder.add_edge(REFLECT, GENERATE)
graph = builder.compile()
graph.get_graph().draw_mermaid_png(output_file_path="flow.png")

if __name__ == "__main__":
    print("Hello LangGraph!")

    inputs = {
        "messages": [
            HumanMessage(
                content="""
                        Make this tweet better:
                                    @LangChainAI
            — newly Tool Calling feature is seriously underrated.

            After a long wait, it's  here- making the implementation of agents across different models with function calling - super easy.

            Made a video covering their newest blog post"""
            )
        ]
    }

    response = graph.invoke(inputs)
    print(response)

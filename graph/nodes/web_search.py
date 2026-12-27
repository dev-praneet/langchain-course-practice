from typing import Dict, Any

from langchain_tavily import TavilySearch
from langchain_core.documents import Document

from graph.state import GraphState

web_search_tool = TavilySearch(max_results=3)

def web_search(state: GraphState) -> Dict[str, Any]:
    print("--- web search ---")

    question = state["question"]
    documents = state["documents"] if "documents" in state else None

    web_results = web_search_tool.invoke({"query": question})["results"]
    joined_result = "\n".join(res["content"] for res in web_results)
    web_result_doc = Document(page_content=joined_result)

    if documents is not None:
        documents.append(web_result_doc)
    else:
        documents = [web_result_doc]

    return {
        "documents": documents
    }

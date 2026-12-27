from typing import Dict, Any

from graph.state import GraphState
from graph.chains.retrieval_grader import retrieval_grader


def grade_documents(state: GraphState) -> Dict[str, Any]:
    """
    Determines whether retrieved documents are relevant to the question.
    If any document is not relevant, we will set a flag to run web search.

    Arg:
        state (dict): the current graph state

    Returns:
        state (dict): the updated state with the irrelevant documents filtered out and updated web_search flag
    """

    print("--- Check documents' relevance to the question ---")

    question = state["question"]
    documents = state["documents"]

    filtered_docs = []
    web_search = False

    for d in documents:
        score = retrieval_grader.invoke({"question": question, "document": d.page_content})
        grade = score.binary_score

        if grade.lower() == "yes":
            filtered_docs.append(d)
        else:
            web_search = True

    return {
        "documents": filtered_docs,
        "web_search": web_search
    }

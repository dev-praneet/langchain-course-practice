from typing import Dict, Any

from langgraph.types import Send

from graph.graph import GraphState
from graph.chains.chains import planner_chain, comprehensive_chain, technical_chain, financial_chain, operational_chain, response_chain
from graph.consts import COMPREHENSIVE_AGENT, TECHNICAL_AGENT, FINANCIAL_AGENT, OPERATIONAL_AGENT



def planner(state: GraphState) -> list[Send]:
    print("--- Planning ---")

    question = state["question"]
    output = planner_chain.invoke({"question": question})

    return {
        "categories": output.categories,
        "comprehensive_analysis": output.comprehensive_analysis,
    }


def router_after_planner(state: GraphState) -> list[Send]:
    res = []

    if state["comprehensive_analysis"]:
        res.append(Send(COMPREHENSIVE_AGENT, {"comprehensive_analysis": True, "categories": [], "question": state["question"]}))
    else:
        if "technical" in state["categories"]:
            res.append(Send(TECHNICAL_AGENT, {"comprehensive_analysis": False, "categories": state["categories"], "question": state["question"]}))
        if "financial" in state["categories"]:
            res.append(Send(FINANCIAL_AGENT, {"comprehensive_analysis": False, "categories": state["categories"], "question": state["question"]}))
        if "operational" in state["categories"]:
            res.append(Send(OPERATIONAL_AGENT, {"comprehensive_analysis": False, "categories": state["categories"], "question": state["question"]}))

    return res


def comprehensive_agent(state: GraphState) -> Dict[str, Any]:
    print("--- Comprehensive Agent ---")

    question = state["question"]
    output = comprehensive_chain.invoke({"question": question})
    
    return {
        "resolution": output.resolution,
    }

def technical_agent(state: GraphState) -> Dict[str, Any]:
    print("--- Technical Agent ---")

    question = state["question"]
    output = technical_chain.invoke({"question": question})

    return {
        "technical_resolution": output.resolution,
    }

def financial_resolution(state: GraphState) -> Dict[str, Any]:
    print("--- Financial Agent ---")

    question = state["question"]
    output = financial_chain.invoke({"question": question})

    return {
        "financial_resolution": output.resolution,
    }

def operational_resolution(state: GraphState) -> Dict[str, Any]:
    print("--- Operational Agent ---")

    question = state["question"]
    output = operational_chain.invoke({"question": question})

    return {
        "operational_resolution": output.resolution,
    }


def reviewer(state: GraphState) -> Dict[str, Any]:
    print("--- Reviewer ---")

    if state["comprehensive_analysis"]:
        return {
            "response": state["resolution"],
        }
    
    individual_resolutions = "\n".join([category + ": " + state[f"{category}_resolution"] for category in state["categories"]])
    print("Individual Resolutions:\n", individual_resolutions)
    return {
        "response": response_chain.invoke({
            "categories": ",".join(state["categories"]),
            "individual_resolutions": individual_resolutions
        }) 
    }

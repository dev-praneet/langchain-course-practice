from typing import Literal

from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

planner_system_prompt = """
    You are a planner for deciding what all kinds of analysis does the user query require?
    Is a simple comprehensive analysis enough or does it require a detailed analysis in specific domains?
    If the specific domain analyses are required, then which all domains are required for the analysis?
    The analyses could be of the following three types:
    1. Technical Analysis (technical)
    2. Financial Analysis (financial)
    3. Operational Analysis (operational)
    So, to sum it up, first you need to decide whether a simple comprehensive analysis is enough.
    If yes, then your work is done but if not, then you also need to specify the specific domains (out of the three mentioned) for which the analysis is required.    
    """


planner_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", planner_system_prompt),
        ("human", "{question}"),
    ]
)

class PlannerOutput(BaseModel):
    comprehensive_analysis: bool
    categories: list[Literal["technical", "financial", "operational"]]

llm = ChatOpenAI(model="gpt-6-luna")
llm_with_structured_output = llm.with_structured_output(PlannerOutput)

planner_chain = planner_prompt | llm_with_structured_output


comprehensive_analysis_system_prompt = """
    You are a comprehensive analysis agent.
    You are given the following user query and you need to provide a comprehensive resolution of the query.
"""

comprehensive_agent_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", comprehensive_analysis_system_prompt),
        ("human", "{question}")
    ]
)

class ComprehensiveAgentOutput(BaseModel):
    analysis_type: Literal["comprehensive"]="comprehensive"
    resolution: str

comprehensive_chain = comprehensive_agent_prompt | llm.with_structured_output(ComprehensiveAgentOutput)

technical_analysis_system_prompt = """
    You are an agent dedicated to the technical analysis of the user query.
    You need to examine all the technical aspects of the following query and provide a detailed technical analysis for the same.
"""

technical_agent_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", technical_analysis_system_prompt),
        ("human", "{question}")
    ]
)

class TechnicalAgentOutput(BaseModel):
    analysis_type:Literal["technical"]="technical"
    resolution: str

technical_chain = technical_agent_prompt | llm.with_structured_output(TechnicalAgentOutput)


financial_analysis_system_prompt = """
    You are an agent dedicated to the financial analysis of the user query.
    You need to examine all the financial aspects of the following query and provide a detailed financial analysis for the same.
"""

financial_agent_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", financial_analysis_system_prompt),
        ("human", "{question}")
    ]
)

class FinancialAgentOutput(BaseModel):
    analysis_type:Literal["financial"]="financial"
    resolution: str

financial_chain = financial_agent_prompt | llm.with_structured_output(FinancialAgentOutput)


operational_analysis_system_prompt = """
    You are an agent dedicated to the operational analysis of the user query.
    You need to examine all the operational aspects of the following query and provide a detailed operational analysis for the same.
"""

operational_agent_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", operational_analysis_system_prompt),
        ("human", "{question}")
    ]
)

class OperationalAgentOutput(BaseModel):
    analysis_type:Literal["operational"]="operational"
    resolution: str

operational_chain = operational_agent_prompt | llm.with_structured_output(OperationalAgentOutput)


final_response_system_prompt_template = """
    given the {categories} analysis of the user query 
    \
    you need to provide a comprehensive resolution of the query based only on these analysis.

    {individual_resolutions}
"""

final_response_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", final_response_system_prompt_template)
    ]
)

class FinalResponseOutput(BaseModel):
    response: str

response_chain = final_response_prompt | llm.with_structured_output(FinalResponseOutput)

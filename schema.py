from typing import List
from pydantic import BaseModel, Field

class Source(BaseModel):
    """schema for a source used by a agent"""
    url: str = Field(description="The URL of the source") 

class AgentResponse(BaseModel):
    """schema for agent response with answer and sources"""
    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list,
        description="List of sources used by the agent to generate the answer"
    )

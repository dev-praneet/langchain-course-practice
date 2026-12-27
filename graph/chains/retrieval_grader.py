from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


class GradedDocument(BaseModel):
    """
    Binary score for relevance check on the document
    """

    binary_score: str = Field(
            description="specifies whether the document is relevant to the question, either 'yes' or 'no'"
        )

llm = ChatOpenAI(model="gpt-6-luna")

llm_with_structured_output = llm.with_structured_output(GradedDocument)

system = """
You are a grader assessing the relevance of document to the question asked by the user.
If the document contains keyword(s) or semantic meaning relevant to the question asked by the user, grade it as relevant, otherwise it is irrelevant.
Give a binary score of either "yes" or "no" to indicate the relevance.
"""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: {document} \n\n User question: {question}")
    ]
)

retrieval_grader = grade_prompt | llm_with_structured_output 

from typing import Dict, Any
import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.messages import ToolMessage

from qdrant_client import QdrantClient


load_dotenv()

client = QdrantClient(url=os.environ["QDRANT_URL"])
embedding_model = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}    
)
vector_store = QdrantVectorStore(
    client=client,
    collection_name=os.environ["COLLECTION_NAME"],
    embedding=embedding_model
)

llm = ChatOpenAI(
    model="gpt-6-luna"
)

@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve the relevant documentation to help answer user query related to Langchain."""
    retrieved_docs = vector_store.as_retriever().invoke(query, k=4)

    serialized = "\n\n".join(f"Source: {doc.metadata.get('source', 'Unknown')}\n\nContent: {doc.page_content}" for doc in retrieved_docs)
    return serialized, retrieved_docs

def run_llm(query: str) -> Dict[str, Any]:
    """
    Run the RAG pipeline to answer a query using the retrieved documentation

    Args:
        query: The user's question

    Returns:
        Dictionary containing:
            - answer: The generated answer
            - context: List of retrieved documents
    """

    system_prompt = (
        "You are a helpful agent that answers question about Langchain documentation. "
        "You have access to a tool that retrieves relevant documentation. "
        "Use the tool to find the relevant documentation before answering the question. "
        "Always cite the sources you use in your answers. "
        "If you can't find the answer in the retrieved documentation, say so."
    )

    agent = create_agent(model=llm, tools=[retrieve_context], system_prompt=system_prompt)
    messages = [{"role": "user", "content": query}]

    response = agent.invoke({"messages": messages})
    answer = response["messages"][-1].content

    context_docs = []
    for message in response["messages"]:
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            if isinstance(message.artifact, list):
                context_docs.extend(message.artifact)

    return {
        "answer": answer,
        "context": context_docs
    }


if __name__ == "__main__":
    result = run_llm(query="what are deep agents?")
    print(f"Result: {result}")

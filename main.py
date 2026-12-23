from dotenv import load_dotenv
import os
from operator import itemgetter

# from langchain_openai import ChatOpenAI
# from langchain_core.prompts import PromptTemplate
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from qdrant_client import QdrantClient

load_dotenv()

def format_docs(docs):
    """format retrieved documents in a single string"""
    return "\n\n".join(doc.page_content for doc in docs)

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

client = QdrantClient(url=os.environ["QDRANT_URL"])

vector_store = QdrantVectorStore(
    client=client,
    collection_name=os.environ["COLLECTION_NAME"],
    embedding=embedding_model
)

retriever = vector_store.as_retriever(search_kwargs={"k":3})

llm = ChatOpenAI(model="gpt-6-luna")

prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the following question based only on the context provided below:

    Context: {context}

    Question: {question}

    Provide a detailed answer:"""
)

# IMPLEMENTATION 1: without LCEL (simple function based approach)
def retrieval_chain_without_lcel(query: str):
    docs = retriever.invoke(query)
    context = format_docs(docs)
    messages = prompt_template.format_messages(
        context=context,
        question=query
    )
    response = llm.invoke(messages)
    print(f"response is: {response.content}")
    return response.content

# IMPLEMENTATION 2: with lcel
def retrieval_chain_with_lcel():
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs)
    ) | prompt_template | llm | StrOutputParser()

    return retrieval_chain

if __name__ == "__main__":
    print("retrieving . . .")

    query = "what is Pinecone in machine learning?"

    # =============================================
    # Implementation 0: Raw invocation without RAG
    # =============================================
    print("\n" + "="*50)
    print(f"\n Implementation 0: Raw invocation without RAG")
    print("\n" + "="*50)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)

    # =============================================
    # Implementation 1: Invocation without langchain expression language
    # =============================================
    print("\n" + "="*50)
    print("\nImplementation 2: RAG without LCEL")
    print("\n" + "="*50)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)

    # =============================================
    # Implementation 2: Invocation with langchain expression language
    # =============================================
    print("\n" + "="*50)
    print("\nImplementation 2: Invocation with LCEL")
    print("\n"+"="*50)
    chain_with_lcel = retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)

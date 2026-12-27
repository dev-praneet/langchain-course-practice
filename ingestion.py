import os

from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

from qdrant_client import QdrantClient

urls = [
    # "https://lilianweng.github.io/posts/2023-06-23-agent/",
    # "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    # "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

embedding_model = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

def ingest():
    docs = [UnstructuredLoader(
        web_url=url,
        chunking_strategy="basic",
        max_characters=1000000
    ).load() for url in urls]
    
    docs_list = [item for sublist in docs for item in sublist]

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=250, chunk_overlap=0
    )

    doc_splits = text_splitter.split_documents(docs_list)

    output = QdrantVectorStore.from_documents(
        doc_splits,
        embedding_model,
        url=os.environ["QDRANT_URL"],
        collection_name=os.environ["COLLECTION_NAME"]
    )

    print(f"output is {output}")


client = QdrantClient(url=os.environ["QDRANT_URL"])
vector_store = QdrantVectorStore(
    client=client,
    collection_name=os.environ["COLLECTION_NAME"],
    embedding=embedding_model
)
retriever = vector_store.as_retriever(search_kwargs={"k":3})

if __name__ == "__main__":
    print("ingesting . . .")
    ingest()
    print("ingestion completed!")

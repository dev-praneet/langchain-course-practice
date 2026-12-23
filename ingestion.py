import os
from dotenv import load_dotenv

# from langchain_docling import DoclingLoader
# from langchain_docling.loader import ExportType
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

def ingest():
    print("ingesting . . .")
    # loader = DoclingLoader(
    #     file_path="data/mediumblog1.txt",
    #     export_type=ExportType.MARKDOWN
    #     # export_type=ExportType.DOC_CHUNKS
    # )

    loader = UnstructuredLoader(
        file_path="data/mediumblog1.txt",
        chunking_strategy="basic",
        max_characters=1000000
    )

    documents = loader.load()
    print(f"Loaded docs are:\n{documents}")

    print("splitting . . .")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    print(f"created {len(texts)} chunks")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    output = QdrantVectorStore.from_documents(
        texts,
        embeddings,
        url=os.environ["QDRANT_URL"],
        collection_name=os.environ["COLLECTION_NAME"]
    )

    print(f"output is: {output}")


if __name__ == "__main__":
    ingest()

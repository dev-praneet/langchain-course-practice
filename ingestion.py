import asyncio
from typing import List, Dict, Any
import requests
import re
import os

from langchain_core.documents import Document
from langchain_tavily import TavilyExtract
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

from qdrant_client import QdrantClient


from logger import Colors, log_error, log_header, log_info, log_success, log_warning


LLMS_TXT = "https://docs.langchain.com/llms.txt"

tavily_extract = TavilyExtract()

client = QdrantClient(url=os.environ["QDRANT_URL"])
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)
vector_store = QdrantVectorStore(
    client=client,
    collection_name=os.environ["COLLECTION_NAME"],
    embedding=embedding_model
)

def get_documentation_urls() -> List[str]:
    """Find every LangChain Python docs page through the site's llms.txt"""
    llms_txt = requests.get(LLMS_TXT, timeout=30).text
    python_line = next(line for line in llms_txt.splitlines() if "Build / Python" in line)
    python_index = re.search(r"\((https://\S+?\.txt)\)", python_line).group(1)
    index = requests.get(python_index, timeout=30).text
    urls = re.findall(r"\((https://docs\.langchain\.com\S+?\.md)\)", index)
    return [url for url in urls if "/oss/python/" in url]

def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    """Split the URLs into batches for TavilyExtract"""
    return [urls[i:i+chunk_size] for i in range(0, len(urls), chunk_size)]

async def extract_batch(urls: List[str], batch_no: int) -> List[Dict[str, Any]]:
    """Extract 1 batch of url with TavilyExtract"""
    log_info(f"🔄 TavilyExtract: Processing batch {batch_no} with {len(urls)} URLs")
    response = await tavily_extract.ainvoke(input={"urls": urls})
    results = response.get("results", [])
    log_success(f"TavilyExtract: Completed batch {batch_no} - {len(results)} pages")
    return results

async def async_extract(url_batches: List[List[str]]) -> List[Document]:
    """Extract all batches concurrently and turn each page into a langchain Document"""
    log_header("DOCUMENT EXTRACTION PHASE")
    tasks = [extract_batch(batch, i+1) for i, batch in enumerate(url_batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_docs = []
    for batch_no, batch_results in enumerate(results, start=1):
        if isinstance(batch_results, Exception):
            log_error(f"TavilyExtract: Batch {batch_no} failed - {batch_results}")
            continue
        for count, result in enumerate(batch_results, start=1):
            if not result.get("raw_content"):
                log_warning(f"TavilyExtract: Skipping {result.get('url')} - no content")
                continue
            log_info(f"appending docs: batch - {batch_no}   page - {count}")
            all_docs.append(
                Document(
                    page_content=result["raw_content"],
                    metadata={"source": result["url"]}
                )
            )

    log_success(f"TavilyExtract: Extracted {len(all_docs)} documents")
    return all_docs

async def index_documents_async(documents: List[Document], batch_size: int = 50):
    """Process documents in batches asynchronously"""
    log_header("Vector storage phase")

    batches = [documents[i:i+batch_size] for i in range(0, len(documents), batch_size)]
    log_info(f"Vector store indexing: Split into {len(batches)} bathes of {batch_size} documents each")

    # Process all batches concurrently
    async def add_batch(batch: List[Document], batch_no: int):
        try:
            log_info(f"Processing batch {batch_no} - ({len(batch)} documents)")
            await asyncio.to_thread(vector_store.add_documents, batch)
            log_success(
                f"Vector store indexing: successfully added batch {batch_no} ({len(batch)} documents)"
            )
        except Exception as e:
            log_error(f"Vector store indexing: failed to add batch {batch_no} - {e}")
            return False
        return True

    tasks = [add_batch(batch, i+1) for i, batch in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    successful = sum(1 for result in results if result is True)

    if successful == len(batches):
        log_success(f"Vector store indexing: All batches processed successfully!")
    else:
        log_warning(f"Vector store indexing: Processed {successful}/{len(batches)} batches successfully")


async def main():
    """Main async function to orchestrate the entire process"""
    log_header("DOCUMENTATION INGESTION PIPELINE")
    log_info(f"llms.text: Reading the documentation index from {LLMS_TXT}", Colors.PURPLE)
    
    urls = get_documentation_urls()
    log_success(f"llms.txt: Found {len(urls)} documentation pages")

    url_batches = chunk_urls(urls, chunk_size=20)
    all_docs = await async_extract(url_batches)

    # split documents into chunks
    log_header("DOCUMENT CHUNKING PHASE")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=200
    )
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(f"Text splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents")

    # Process documents asynchronously
    await index_documents_async(splitted_docs, batch_size=500)

    log_header("PIPELINE COMPLETE")
    log_success("🎉 Documentation ingestion pipeline finished successfully!")
    log_info("📊 Summary:", Colors.BOLD)
    log_info(f"   • URLs found: {len(urls)}")
    log_info(f"   • Documents extracted: {len(all_docs)}")
    log_info(f"   • Chunks created: {len(splitted_docs)}")


if __name__ == "__main__":
    asyncio.run(main())

import asyncio
import os
import ssl
from typing import Any, Dict, List

import certifi
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_chroma import Chroma # to index vectors locally instead of pineconevector
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap

from logger import Colors, log_error, log_header, log_info, log_success, log_warning

load_dotenv()

# Configure SSL context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


embeddings = GoogleGenerativeAIEmbeddings(
    api_key=os.environ["GOOGLE_API_KEY"], 
    model="gemini-embedding-001",
)
#tenemos en openai pero no tenemos en gemini:
#show_progress_bar=False, # poner a true si se quiere ver
#chunk_size=50, -> cada modelo tiene un limite de tokes que se pueden embed
#retry_min_seconds=10, -> permite handle errors, es esperar unas segundos despues de error antes de volver a intentar

#chroma = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
vectorstore = PineconeVectorStore(
    index_name="langchain-docs-2025", embedding=embeddings
)
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crwal = TavilyCrawl()





async def main():
    """Main async function to orchestrate the entire process."""
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(
        "🗺️  TavilyCrawl: Starting to crawl documentation structure from https://python.langchain.com/",
        Colors.PURPLE,
    )
    
    res = tavily_crwal.invoke({
        "url": "https://python.langchain.com/",
        "max_depth": 1, #que tanto se aleja del url base. mas alto, mas lento
        "extract_depth": "advanced", # coge mas data (tablas)
        #"instruction": "content on ai agents", #natural language used by tavily. le 
        #dice al crawler que paginas scrapear y cuales no (en vez de coger todas)
        #nos permite tener un mayor max_depth
    })
    all_docs = [
        Document(page_content=result['raw_content'], metadata={'source': result['url']})
        for result in res['results']
        if result.get("raw_content")
    ]
    #creamos un langchain object (Document)
    #res["results"]
    log_success(
        f"TavilyCrawl: Successfully crawled {len(all_docs)} URLs from documentation site"
    )
    
    
    
if __name__ == "__main__":
    asyncio.run(main())
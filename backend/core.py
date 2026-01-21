import os
from typing import Any, Dict
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

# Initialize embeddings (same as ingestion.py)
embeddings = GoogleGenerativeAIEmbeddings(
    api_key=os.environ["GOOGLE_API_KEY"], 
    model="gemini-embedding-001",
    )

#Initialize vector store
vectorstore = PineconeVectorStore(
    index_name="langchain-docs-2025", embedding=embeddings
)
# Initialize chat model
model = init_chat_model(
    "gemini-2.5-flash",
    model_provider="google_genai"
)

@tool(response_format="content_and_artifact")
# content returns 1 value
# content_and_artifact returns 2 values
# la tool devuelve valores
def retrieve_context(query: str):
    """Retrieve relevant documentation to help answer user queries about LangChain."""
    # Retrieve top 4 most similar documents
    retrieved_docs = vectorstore.as_retriever().invoke(query, k=4) # cogemos 4 docs maximo
    #se puede usar as_retriever o similarity_search, pero este ultimo no se indexa bien en langsmith
    
    # Serialize documents for the model
    serialized = "\n\n".join(
        (f"Source: {doc.metadata.get('source', 'Unknown')}\n\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    
    # Return both serialized content (content) and raw documents (artifact, para el context, no va al llm)
    return serialized, retrieved_docs

#gemini devuelve las cosas diferentes a gpt
def _extract_text(content) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )

    return str(content)


def run_llm(query: str) -> Dict[str, Any]:
    """
    Run the RAG pipeline to answer a query using retrieved documentation.
    
    Args:
        query: The user's question
        
    Returns:
        Dictionary containing:
            - answer: The generated answer
            - context: List of retrieved documents
    """
    # Create the agent with retrieval tool
    system_prompt = (
        "You are a helpful AI assistant that answers questions about LangChain documentation. "
        "You have access to a tool that retrieves relevant documentation. "
        "Use the tool to find relevant information before answering questions. "
        "Write the answer without including URLs or 'Source:' lines in the answer text. "
        "Sources will be shown separately in the UI."
        "If you cannot find the answer in the retrieved documentation, say so."
    )
    
    agent = create_agent(model, tools=[retrieve_context], system_prompt=system_prompt)
    
    # Build messages list
    messages = [{"role": "user", "content": query}]
    
    # Invoke the agent
    response = agent.invoke({"messages": messages})
    
    # Extract the answer from the last AI message
    raw_content = response["messages"][-1].content  #cogemos el last message
    answer = _extract_text(raw_content)
    
    # Extract context documents from ToolMessage artifacts
    context_docs = []
    for message in response["messages"]:
        # Check if this is a ToolMessage with artifact
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            # The artifact should contain the list of Document objects
            if isinstance(message.artifact, list):
                context_docs.extend(message.artifact)
    
    return {
        "answer": answer,
        "context": context_docs
    }

if __name__ == '__main__':
    result = run_llm(query="what are deep agents?")
    print(result)
    
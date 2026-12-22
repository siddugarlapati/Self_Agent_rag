"""
Sets up the vector store for document retrieval.

Using Chroma because it's simple and doesn't need a separate server.
"""

from langchain_chroma import Chroma
from uuid import uuid4
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List


def create_retriever(documents: List[str] = None, k: int = 3, chunk_size: int = 500, chunk_overlap: int = 50):
    """
    Creates a retriever that can find relevant documents.
    
    documents: list of text strings to index
    k: how many documents to return
    chunk_size: size of text chunks
    chunk_overlap: overlap between chunks
    """
    
    # Some default docs if none provided (for testing)
    if documents is None:
        documents = [
            """LangGraph is a library for building stateful, multi-actor applications with LLMs, 
            built on top of LangChain. It extends the LangChain Expression Language with the ability 
            to coordinate multiple chains (or actors) across multiple steps of computation in a 
            cyclic manner. It is inspired by Pregel and Apache Beam.""",
            
            """The main use case for LangGraph is creating agent and multi-agent workflows. 
            Compared to other LangChain agents, LangGraph offers several advantages: cycles, 
            controllability, and persistence. LangGraph allows you to define flows that involve 
            cycles, which are essential for most agentic architectures.""",
            
            """RAG (Retrieval-Augmented Generation) is a technique that combines information 
            retrieval with text generation. It retrieves relevant documents from a knowledge 
            base and uses them as context for generating responses. This grounds the model's 
            outputs in factual information.""",
            
            """Self-RAG improves upon traditional RAG by adding self-reflection and correction 
            mechanisms. The model evaluates the relevance of retrieved documents, checks for 
            hallucinations in generated text, and can trigger additional retrieval or regeneration 
            when quality standards are not met.""",
            
            """LangGraph uses a graph-based approach where nodes represent computations and edges 
            represent the flow of data. This allows for complex control flow including conditional 
            branching, loops, and parallel execution. Each node can be a function, a chain, or 
            even another graph.""",
            
            """In Self-RAG, grading functions evaluate the quality of retrieved documents and 
            generated answers. Document grading checks relevance to the query. Hallucination 
            grading checks if the answer is supported by the documents. Answer grading checks 
            if the response addresses the question.""",
            
            """Vector stores like Chroma enable semantic search by converting documents into 
            embeddings - numerical representations that capture meaning. Similar documents have 
            similar embeddings, allowing retrieval based on semantic similarity rather than 
            just keyword matching.""",
            
            """The state in a LangGraph application is a dictionary that gets passed between 
            nodes. Each node can read from and write to the state. This allows information to 
            flow through the graph and enables nodes to make decisions based on previous steps.""",
        ]
    
    # Convert to Document objects (LangChain format)
    doc_objects = [Document(page_content=doc, metadata={"source": f"document-{i+1}"})
                   for i, doc in enumerate(documents) if isinstance(doc, str) and doc.strip()]
    if not doc_objects:
        from langchain_core.runnables import RunnableLambda
        return RunnableLambda(lambda _: [])
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be less than chunk_size")
    
    # Split into smaller chunks - helps with retrieval accuracy
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,  # characters per chunk
        chunk_overlap=chunk_overlap  # overlap to maintain context
    )
    splits = text_splitter.split_documents(doc_objects)
    
    # Create the vector store with embeddings
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        collection_name=f"self_rag_{uuid4().hex}"
    )
    
    # Return as a retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return retriever


def format_docs(docs: List[Document]) -> str:
    """Combines multiple docs into one string for the prompt"""
    return "\n\n".join(doc.page_content for doc in docs)

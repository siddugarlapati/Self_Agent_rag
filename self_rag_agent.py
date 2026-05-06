"""
Self-RAG Agent with LangGraph

Implements a RAG system that can check its own work and retry when needed.
Based on the Self-RAG paper but simplified for learning purposes.
"""

from typing import List, TypedDict, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import END, StateGraph
import os
import logging
import hashlib
import json
from pathlib import Path

from retriever import create_retriever, format_docs
from graders import (
    create_retrieval_grader,
    create_hallucination_grader,
    create_answer_grader
)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# State that gets passed between nodes
class GraphState(TypedDict):
    """
    The state that flows through the graph.
    Each node can read and modify this.
    """
    question: str  # user's question
    generation: str  # generated answer
    documents: List[str]  # retrieved docs
    web_search: bool  # flag to trigger web search
    retries: int  # how many times we've regenerated
    confidence: Optional[float]  # confidence score for the answer


def create_self_rag_agent(
    documents: List[str] = None, 
    max_retries: int = 2,
    model: str = "gpt-4o-mini",
    enable_cache: bool = True,
    chunk_size: int = 500,
    chunk_overlap: int = 50
):
    """
    Creates the self-correcting RAG agent.
    
    documents: list of strings to use as knowledge base (optional)
    max_retries: how many times to retry generation if checks fail
    model: which LLM to use (gpt-4o-mini, gpt-4, etc)
    enable_cache: whether to cache results
    chunk_size: size of document chunks for retrieval
    chunk_overlap: overlap between chunks
    """
    
    # Set up cache directory
    cache_dir = Path(".cache")
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / "answers_cache.json"
    
    # Load existing cache
    cache = {}
    if enable_cache and cache_file.exists():
        try:
            with open(cache_file, 'r') as f:
                cache = json.load(f)
            logger.info(f"Loaded {len(cache)} cached answers")
        except Exception as e:
            logger.warning(f"Couldn't load cache: {e}")
    
    # Set up all the components we need
    retriever = create_retriever(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    retrieval_grader = create_retrieval_grader()
    hallucination_grader = create_hallucination_grader()
    answer_grader = create_answer_grader()
    
    # Support different models
    llm = ChatOpenAI(model=model, temperature=0.7)
    
    # Simple RAG prompt - just answer based on context
    rag_prompt = ChatPromptTemplate.from_messages([
        ("system", """Answer the question using the context provided. 
        If you don't know, just say so. Keep it concise."""),
        ("human", "Question: {question} \n\nContext: {context}"),
    ])
    
    rag_chain = rag_prompt | llm | StrOutputParser()
    
    # Web search for when local docs aren't enough
    web_search_tool = TavilySearchResults(max_results=3)
    
    
    # Define all the node functions
    # Each node does one step in the process
    def retrieve(state: GraphState) -> GraphState:
        """Get relevant documents from vector store"""
        logger.info("---RETRIEVE---")
        question = state["question"]
        
        # Check cache first
        if enable_cache:
            cache_key = hashlib.md5(question.encode()).hexdigest()
            if cache_key in cache:
                logger.info("Found cached answer!")
                cached = cache[cache_key]
                return {
                    **state,
                    "generation": cached["generation"],
                    "documents": [],
                    "confidence": cached.get("confidence", 0.0),
                    "retries": 0,
                    "_cached": True
                }
        
        # Retrieval
        documents = retriever.invoke(question)
        logger.info(f"Retrieved {len(documents)} documents")
        
        return {
            **state,
            "documents": documents,
            "retries": 0,
            "_cached": False
        }
    
    
    def grade_documents(state: GraphState) -> GraphState:
        """Check if retrieved docs are actually relevant"""
        # Skip if cached
        if state.get("_cached"):
            return state
            
        logger.info("---GRADING DOCUMENTS---")
        question = state["question"]
        documents = state["documents"]
        
        # Check each doc
        filtered_docs = []
        web_search = False
        
        for i, doc in enumerate(documents):
            try:
                score = retrieval_grader.invoke({
                    "question": question,
                    "document": doc.page_content
                })
                
                if score.binary_score == "yes":
                    logger.info(f"  ✓ doc {i+1} relevant")
                    filtered_docs.append(doc)
                else:
                    logger.info(f"  ✗ doc {i+1} not relevant")
            except Exception as e:
                logger.error(f"Error grading doc {i+1}: {e}")
                # Keep doc if grading fails
                filtered_docs.append(doc)
        
        # No good docs? Try web search
        if not filtered_docs:
            logger.info("---NO RELEVANT DOCS, WILL TRY WEB SEARCH---")
            web_search = True
        
        return {
            **state,
            "documents": filtered_docs,
            "web_search": web_search
        }
    
    
    def web_search(state: GraphState) -> GraphState:
        """Search the web when local docs aren't good enough"""
        logger.info("---WEB SEARCH---")
        question = state["question"]
        documents = state.get("documents", [])
        
        try:
            # Search the web
            search_results = web_search_tool.invoke({"query": question})
            
            # Convert to Document format
            from langchain_core.documents import Document
            web_docs = [
                Document(page_content=result["content"])
                for result in search_results
            ]
            
            logger.info(f"Found {len(web_docs)} web results")
            
            # Add to existing docs
            documents.extend(web_docs)
        except Exception as e:
            logger.error(f"Web search error: {e}")
            # Continue without web results
        
        return {
            **state,
            "documents": documents,
            "web_search": False
        }
    
    
    def generate(state: GraphState) -> GraphState:
        """Generate an answer from the documents"""
        # Return cached answer
        if state.get("_cached"):
            return state
            
        logger.info("---GENERATE---")
        question = state["question"]
        documents = state["documents"]
        retries = state.get("retries", 0)
        
        # Adjust temperature based on retries (get more creative if stuck)
        current_temp = 0.7 + (retries * 0.1)
        adjusted_llm = ChatOpenAI(model=model, temperature=min(current_temp, 1.0))
        adjusted_chain = rag_prompt | adjusted_llm | StrOutputParser()
        
        # Combine docs into context string
        context = format_docs(documents)
        
        # Generate the answer
        try:
            generation = adjusted_chain.invoke({
                "question": question,
                "context": context
            })
            logger.info(f"Generated answer (temp={current_temp:.1f})")
        except Exception as e:
            logger.error(f"Generation error: {e}")
            generation = "Sorry, I encountered an error generating the answer."
        
        return {
            **state,
            "generation": generation,
            "retries": retries + 1
        }
    
    
    def grade_generation_v_documents(state: GraphState) -> str:
        """Check if the answer is making stuff up"""
        # Skip if cached
        if state.get("_cached"):
            return "useful"
            
        logger.info("---CHECKING FOR HALLUCINATIONS---")
        question = state["question"]
        documents = state["documents"]
        generation = state["generation"]
        
        # Skip check if no documents (web search case)
        if not documents:
            logger.info("  No docs to check against, skipping")
            return "useful"
        
        context = format_docs(documents)
        
        # Check for hallucinations with error handling
        try:
            score = hallucination_grader.invoke({
                "documents": context,
                "generation": generation
            })
            
            if score.binary_score == "yes":
                logger.info("  ✓ grounded in docs")
                return "useful"
            else:
                logger.info("  ✗ hallucinating, need to regenerate")
                return "not useful"
        except Exception as e:
            logger.error(f"Hallucination check error: {e}")
            # If check fails, assume it's okay
            return "useful"
    
    
    def grade_generation_v_question(state: GraphState) -> str:
        """Check if the answer actually answers the question"""
        logger.info("---CHECKING ANSWER QUALITY---")
        question = state["question"]
        generation = state["generation"]
        retries = state.get("retries", 0)
        
        # Check answer quality with error handling
        try:
            score = answer_grader.invoke({
                "question": question,
                "generation": generation
            })
            
            # Calculate confidence based on checks passed and retries
            confidence = 1.0 if score.binary_score == "yes" else 0.5
            confidence = confidence * (1.0 - (retries * 0.15))  # Lower confidence with more retries
            
            if score.binary_score == "yes":
                logger.info(f"  ✓ answers the question (confidence: {confidence:.2f})")
                
                # Cache the result
                if enable_cache and not state.get("_cached"):
                    cache_key = hashlib.md5(question.encode()).hexdigest()
                    cache[cache_key] = {
                        "generation": generation,
                        "confidence": confidence
                    }
                    try:
                        with open(cache_file, 'w') as f:
                            json.dump(cache, f)
                    except Exception as e:
                        logger.warning(f"Couldn't save cache: {e}")
                
                # Store confidence in state
                state["confidence"] = confidence
                return "useful"
            elif retries < max_retries:
                logger.info(f"  ✗ doesn't answer question, retry {retries}/{max_retries}")
                return "not useful"
            else:
                logger.info(f"  max retries hit, accepting answer anyway")
                state["confidence"] = 0.3  # Low confidence
                return "useful"
        except Exception as e:
            logger.error(f"Answer quality check error: {e}")
            state["confidence"] = 0.5
            return "useful"
    
    
    def decide_to_generate(state: GraphState) -> str:
        """Decide if we need web search or can just generate"""
        if state.get("web_search", False):
            return "web_search"
        else:
            return "generate"
    
    
    # Build the graph structure
    workflow = StateGraph(GraphState)
    
    # Add all the nodes
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("web_search", web_search)
    workflow.add_node("grade_answer", lambda state: state)  # just passes through
    
    # Connect the nodes
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    
    # After grading docs, either search web or generate
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "web_search": "web_search",
            "generate": "generate",
        },
    )
    
    workflow.add_edge("web_search", "generate")
    
    # After generating, check for hallucinations
    workflow.add_conditional_edges(
        "generate",
        grade_generation_v_documents,
        {
            "useful": "grade_answer",
            "not useful": "generate",  # loop back
        },
    )
    
    # Finally check if it answers the question
    workflow.add_conditional_edges(
        "grade_answer",
        grade_generation_v_question,
        {
            "useful": END,
            "not useful": "generate",  # loop back again
        },
    )
    
    # Compile and return
    return workflow.compile()


def visualize_graph(app):
    """Try to visualize the graph (needs graphviz installed)"""
    try:
        from IPython.display import Image, display
        display(Image(app.get_graph().draw_mermaid_png()))
    except Exception as e:
        print(f"Couldn't visualize: {e}")

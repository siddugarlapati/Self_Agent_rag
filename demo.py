"""
Demo script - shows how the Self-RAG agent works.

Run with: python demo.py
Or: python demo.py interactive
"""

import os
from dotenv import load_dotenv
from self_rag_agent import create_self_rag_agent, visualize_graph


def run_demo():
    """Runs some example questions through the agent"""
    
    load_dotenv()
    
    # Make sure we have API keys
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: Need OPENAI_API_KEY in .env file")
        print("Check .env.example for the format")
        return
    
    if not os.getenv("TAVILY_API_KEY"):
        print("Warning: No TAVILY_API_KEY - web search won't work")
        print("Get one free at https://tavily.com/")
    
    print("=" * 80)
    print("Self-RAG Agent Demo")
    print("=" * 80)
    print()
    
    print("Setting up agent...")
    agent = create_self_rag_agent(max_retries=2, enable_cache=True)
    print("Ready!\n")
    
    # Test questions
    questions = [
        "What is LangGraph and how does it differ from LangChain?",
        "How does Self-RAG improve upon traditional RAG systems?",
        "What are the key components of a vector store?",
    ]
    
    for i, question in enumerate(questions, 1):
        print("=" * 80)
        print(f"Q{i}: {question}")
        print("=" * 80)
        print()
        
        try:
            result = agent.invoke({"question": question})
            
            print()
            print("-" * 80)
            print("Answer:")
            print("-" * 80)
            print(result["generation"])
            print()
            confidence = result.get('confidence', 0.0)
            cached = " [CACHED]" if result.get('_cached') else ""
            print(f"(Used {len(result['documents'])} docs, {result.get('retries', 0)} retries, confidence: {confidence:.0%}{cached})")
            print()
            
        except Exception as e:
            print(f"Error: {e}\n")
    
    print("=" * 80)
    print("Done!")
    print("=" * 80)


def interactive_mode():
    """Interactive mode - ask your own questions"""
    
    load_dotenv()
    
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: Need OPENAI_API_KEY in .env file")
        return
    
    print("=" * 80)
    print("Interactive Mode")
    print("=" * 80)
    print("Type 'quit' to exit\n")
    
    print("Loading agent...")
    agent = create_self_rag_agent(max_retries=2, enable_cache=True)
    print("Ready!\n")
    
    while True:
        question = input("Q: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("Bye!")
            break
        
        if not question:
            continue
        
        print()
        
        try:
            result = agent.invoke({"question": question})
            
            print("A:", result["generation"])
            confidence = result.get('confidence', 0.0)
            cached = " [CACHED]" if result.get('_cached') else ""
            print(f"\n({len(result['documents'])} docs, {result.get('retries', 0)} retries, {confidence:.0%}{cached})\n")
            
        except Exception as e:
            print(f"Error: {e}\n")


def custom_documents_demo():
    """Shows how to use your own documents"""
    
    load_dotenv()
    
    print("=" * 80)
    print("Custom Documents Demo")
    print("=" * 80)
    print()
    
    # Example: fictional product docs
    custom_docs = [
        """TechWidget Pro is a revolutionary smart device that combines AI-powered 
        automation with intuitive user controls. It features a 10-inch touchscreen 
        display and supports voice commands in 15 languages.""",
        
        """The TechWidget Pro was released in March 2024 at a retail price of $299. 
        It comes with a 2-year warranty and free software updates for life. The device 
        is available in three colors: midnight black, silver, and rose gold.""",
        
        """Key features of TechWidget Pro include: 24-hour battery life, wireless 
        charging, water resistance (IP68 rating), and integration with major smart 
        home platforms including HomeKit, Alexa, and Google Home.""",
        
        """Customer reviews for TechWidget Pro have been overwhelmingly positive, 
        with an average rating of 4.7 out of 5 stars. Users particularly praise 
        its ease of setup and reliable performance.""",
    ]
    
    print("Loading agent with custom docs...")
    agent = create_self_rag_agent(documents=custom_docs, enable_cache=True)
    print("Ready!\n")
    
    questions = [
        "What is the price of TechWidget Pro?",
        "What colors is TechWidget Pro available in?",
        "How long does the battery last?",
    ]
    
    for question in questions:
        print(f"Q: {question}")
        result = agent.invoke({"question": question})
        print(f"A: {result['generation']}\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
        
        if mode == "interactive":
            interactive_mode()
        elif mode == "custom":
            custom_documents_demo()
        else:
            print(f"Unknown mode: {mode}")
            print("Try: python demo.py interactive")
            print("Or: python demo.py custom")
    else:
        run_demo()

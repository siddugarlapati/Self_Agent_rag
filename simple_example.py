"""
Simplest possible example of using the Self-RAG agent.

Just run: python simple_example.py
"""

from self_rag_agent import create_self_rag_agent
from dotenv import load_dotenv

# Load API keys
load_dotenv()

# Create the agent (uses default settings)
print("Creating agent...")
agent = create_self_rag_agent()

# Ask a question
print("\nAsking question...")
result = agent.invoke({
    "question": "What is LangGraph and why is it useful?"
})

# Print the answer
print("\n" + "="*60)
print("ANSWER:")
print("="*60)
print(result["generation"])
print()
print(f"Verification: {result.get('status', 'unknown')}")
print(f"Documents used: {len(result.get('documents', []))}")
print(f"Generation attempts: {result.get('retries', 0)}")

# That's it!

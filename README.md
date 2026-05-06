# Self-RAG Agent with LangGraph

My implementation of a self-correcting RAG system using LangGraph. This was a learning project to understand how to build agents that can actually check their own work instead of just returning whatever they generate.

## What is this?

So basically, normal RAG systems just grab some documents and generate an answer. But what if the documents aren't relevant? Or what if the AI just makes stuff up? That's what I'm trying to fix here.

This Self-RAG agent adds some checks:
- Grades if documents are actually relevant (before using them)
- Checks if the answer is making stuff up (hallucination detection)
- Verifies the answer actually answers the question
- Can do web search if local docs aren't good enough
- Retries when things don't look right

## How it works

The flow looks something like this:

```
Question 
   ↓
Retrieve documents from vector store
   ↓
Grade each doc (is it relevant?)
   ↓
If no good docs → Web search
   ↓
Generate answer
   ↓
Check: is it hallucinating?
   ↓
Check: does it answer the question?
   ↓
If checks fail → regenerate (with retry limit)
   ↓
Return answer
```

The cool part is it's cyclical - if something fails a check, it loops back and tries again instead of just giving up.

## Setup

**Quick start:** See [QUICKSTART.md](QUICKSTART.md) for a 5-minute setup guide.

First, install the dependencies:
```bash
pip install -r requirements.txt
```

Then you need API keys. Create a `.env` file:
```bash
OPENAI_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here
```

Get them from:
- OpenAI: https://platform.openai.com/api-keys
- Tavily: https://tavily.com/ (free tier works fine for testing)

## Running it

Run the basic demo:
```bash
python demo.py
```

Interactive mode (ask your own questions):
```bash
python demo.py interactive
```

Streamlit UI (nicer interface):
```bash
streamlit run streamlit_app.py
```

Clean up old database files:
```bash
python cleanup.py
```

If you want to use your own documents:
```python
from self_rag_agent import create_self_rag_agent

docs = [
    "Your document text here...",
    "Another document...",
]

# Can customize settings now
agent = create_self_rag_agent(
    documents=docs,
    model="gpt-4o-mini",  # or gpt-4, gpt-4o
    max_retries=2,
    enable_cache=True,
    chunk_size=500
)

result = agent.invoke({"question": "your question"})
print(result["generation"])
print(f"Confidence: {result['confidence']:.0%}")
```

## Files

See [QUICKSTART.md](QUICKSTART.md) for a 5-minute setup guide.

- `self_rag_agent.py` - main agent logic with LangGraph
- `graders.py` - the grading functions (relevance, hallucination, quality)
- `retriever.py` - vector store setup using Chroma
- `demo.py` - examples and interactive mode
- `streamlit_app.py` - web UI for the agent
- `cleanup.py` - removes old database files
- `simple_example.py` - minimal usage example
- `requirements.txt` - dependencies
- `QUICKSTART.md` - 5-minute setup guide

## The Process

**Step 1: Retrieve**  
Gets documents from the vector store based on similarity to the question.

**Step 2: Grade Documents**  
Each document gets scored - is it actually relevant? Filters out the junk.

**Step 3: Web Search (if needed)**  
If all documents got filtered out, it does a web search to find better info.

**Step 4: Generate**  
Creates an answer using the relevant documents as context.

**Step 5: Hallucination Check**  
Makes sure the answer is actually based on the documents and not made up.

**Step 6: Quality Check**  
Verifies the answer actually addresses what was asked.

**Step 7: Retry or Return**  
If checks fail, it regenerates (up to 2 times). Otherwise returns the answer.

## Recent improvements

Based on testing and feedback, I've added:

- **Smarter retries**: Temperature increases with each retry so it tries different approaches
- **Caching**: Repeated questions get instant answers from cache
- **Confidence scores**: Each answer gets a confidence rating based on how many checks it passed
- **Better error handling**: Won't crash if a grading step fails
- **Logging**: Can see what's happening at each step
- **Multiple models**: Can use gpt-4, gpt-4o, or gpt-4o-mini
- **Configurable chunks**: Can adjust chunk size for better retrieval
- **Web UI**: Streamlit interface for easier testing
- **Cleanup tool**: Script to remove old database files

The hallucination checker was too strict initially - adjusted the prompt to be more reasonable.

## Why LangGraph?

I used LangGraph instead of regular LangChain because:
- It supports cycles (loops back when checks fail)
- You can have conditional branching
- State is maintained across steps
- Easier to debug the flow

Regular chains are just linear, but this needs to loop back and retry.

## What I learned

- RAG isn't just retrieve + generate, you need quality checks
- Hallucination detection is actually pretty important
- Web search as a fallback is useful when your docs don't have the answer
- LangGraph's state management makes this way easier than trying to do it manually
- Grading prompts need to be pretty specific or the model is too lenient/strict
- Caching makes a huge difference for repeated questions
- Temperature adjustment on retries helps get unstuck
- Error handling is crucial - things will fail in unexpected ways
- Logging helps a lot with debugging the flow

## Why LangGraph?

I used LangGraph instead of regular LangChain because:
- It supports cycles (loops back when checks fail)
- You can have conditional branching
- State is maintained across steps
- Easier to debug the flow

Regular chains are just linear, but this needs to loop back and retry.

## Issues I ran into

- Initially the hallucination checker was too strict, had to adjust the prompt
- Vector store sometimes returns irrelevant docs even with good embeddings
- Retry logic can make it slow if it keeps failing checks
- Need to balance between quality and speed
- Cache invalidation is tricky - need to clear manually if docs change
- Web search API has rate limits
- Chroma DB creates lots of files that need cleanup

## Possible improvements

Things I might add later:
- Document source citations in answers
- Better streaming support
- Metrics dashboard (response times, cache hit rate)
- Upload custom documents via UI
- Export conversation history
- Unit tests
- Docker container

## Resources I used

- Self-RAG paper: https://arxiv.org/abs/2310.11511
- LangGraph docs: https://langchain-ai.github.io/langgraph/
- LangChain docs: https://python.langchain.com/

## Notes

This is a learning project so the code isn't perfect. There's definitely room for optimization and better error handling. Feel free to fork and improve it!

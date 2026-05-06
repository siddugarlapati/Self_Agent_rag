# Quick Start Guide

Get the Self-RAG agent running in 5 minutes.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Set up API keys

Create a `.env` file:

```bash
OPENAI_API_KEY=sk-your-key-here
TAVILY_API_KEY=tvly-your-key-here
```

Get keys:
- OpenAI: https://platform.openai.com/api-keys
- Tavily: https://tavily.com/ (free tier is fine)

## 3. Run it

**Option A: Demo mode**
```bash
python demo.py
```

**Option B: Interactive mode**
```bash
python demo.py interactive
```

**Option C: Web UI**
```bash
streamlit run streamlit_app.py
```

## 4. Use in your code

```python
from self_rag_agent import create_self_rag_agent

# Create agent
agent = create_self_rag_agent()

# Ask a question
result = agent.invoke({"question": "What is LangGraph?"})

# Get the answer
print(result["generation"])
print(f"Confidence: {result['confidence']:.0%}")
```

## With your own documents

```python
docs = [
    "Your document text here...",
    "Another document...",
]

agent = create_self_rag_agent(documents=docs)
result = agent.invoke({"question": "your question"})
```

## Troubleshooting

**"No API key found"**
- Make sure `.env` file exists in the project root
- Check that the key starts with `sk-` for OpenAI

**"Module not found"**
- Run `pip install -r requirements.txt`

**Slow responses**
- First run is slower (building vector store)
- Enable caching: `create_self_rag_agent(enable_cache=True)`
- Use gpt-4o-mini instead of gpt-4

**Clean up old files**
```bash
python cleanup.py
```

That's it! Check README.md for more details.

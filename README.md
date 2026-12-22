# Self-RAG Agent with LangGraph

An evidence-checked retrieval-augmented generation prototype. The graph retrieves documents, filters for relevance, generates an answer, and tests whether the answer is grounded and responsive. If the evidence or verification is insufficient, it abstains rather than returning unsupported text.

## Architecture

1. Retrieve chunks from an isolated Chroma collection.
2. Grade relevance. A failed grader does not count as a pass.
3. Optionally search the web when no relevant documents remain (opt-in only).
4. Generate from the resulting evidence, then run grounding and usefulness checks.
5. Retry within a bounded budget or abstain. Only verified answers may be cached.

A passed model-based check is not a guarantee of factual correctness. The compatibility field `confidence` indicates whether verification gates passed, not a calibrated probability. Use `status` to display the result.

## Run locally

Python 3.12 recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in .env. Embeddings, retrieved text and questions are sent to OpenAI, so use documents you have permission to process. `TAVILY_API_KEY` is optional; web search is disabled by default.

```bash
python demo.py
streamlit run streamlit_app.py --server.address 127.0.0.1
```

## Custom knowledge base

```python
from dotenv import load_dotenv
from self_rag_agent import create_self_rag_agent

load_dotenv()
agent = create_self_rag_agent(
    documents=["Example product costs 300 rupees."],
    max_retries=2,
)
result = agent.invoke({"question": "What is the price?"})
print(result["generation"], result["status"])
```

`max_retries=2` permits at most three generation attempts. An optional answer cache is bounded, in-memory and scoped to a single graph instance. Create a new instance when documents change. The Streamlit app isolates graph instances per session.

## Verification

```bash
pip install 'pytest>=8,<10'
python -m pytest -q
```

The offline tests use fake retrieval, generation and graders to cover bounded rejection, abstention, cache isolation and opt-in web search. Real provider behavior, answer accuracy and latency need evaluation on your actual dataset. Keep this service local until authentication, rate limiting and a reviewed data handling policy are in place.

## Main modules

- `self_rag_agent.py`: LangGraph flow and fail-closed checks
- `graders.py`: structured-output graders
- `retriever.py`: isolated Chroma retrieval
- `demo.py`, `streamlit_app.py`: CLI and UI entry points

Based on [the Self-RAG paper](https://arxiv.org/abs/2310.11511). This is a learning implementation, not the official paper implementation.

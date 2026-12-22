"""
Simple Streamlit UI for the Self-RAG agent.

Run with: streamlit run streamlit_app.py
"""

import streamlit as st
from self_rag_agent import create_self_rag_agent
from dotenv import load_dotenv
import os

# Load environment
load_dotenv()

# Page config
st.set_page_config(
    page_title="Self-RAG Agent",
    page_icon="🤖",
    layout="wide"
)

# Title
st.title("🤖 Self-RAG Agent")
st.markdown("Ask questions and get answers with quality checks!")

# Sidebar for settings
with st.sidebar:
    st.header("Settings")
    
    model = st.selectbox(
        "Model",
        ["gpt-4o-mini", "gpt-4o", "gpt-4"],
        index=0
    )
    
    max_retries = st.slider("Max Retries", 0, 5, 2)
    
    enable_cache = st.checkbox("Session-only answer cache", value=False)
    enable_web_search = st.checkbox("Send questions to Tavily when evidence is missing", value=False)
    
    chunk_size = st.slider("Chunk Size", 200, 1000, 500, step=50)
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This agent:
    - Retrieves relevant docs
    - Checks for hallucinations
    - Verifies answer quality
    - Retries if needed
    """)

# Check for API keys
if not os.getenv("OPENAI_API_KEY"):
    st.error("⚠️ OPENAI_API_KEY not found in .env file")
    st.stop()

# Keep the graph private to this browser session; rebuild when settings change.
settings = (model, max_retries, enable_cache, chunk_size, enable_web_search)
if st.session_state.get("agent_settings") != settings:
    try:
        st.session_state.agent = create_self_rag_agent(
            max_retries=max_retries, model=model, enable_cache=enable_cache,
            chunk_size=chunk_size, enable_web_search=enable_web_search,
        )
        st.session_state.agent_settings = settings
    except Exception:
        st.error("Could not initialize the agent. Check your model and search settings.")
        st.stop()
agent = st.session_state.agent

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "status" in message:
            st.caption(f"Verification: {message['status']}")

# Chat input
if question := st.chat_input("Ask a question..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = agent.invoke({"question": question})
                answer = result["generation"]
                status = result.get("status", "unknown")
                
                st.markdown(answer)
                st.caption(f"Verification: {status}")
                
                # Show details in expander
                with st.expander("Details"):
                    st.write(f"**Documents used:** {len(result.get('documents', []))}")
                    st.write(f"**Generation attempts:** {result.get('retries', 0)}")
                    if result.get('cached'):
                        st.info("📦 Cached result")
                
                # Add to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "status": status
                })
                
            except Exception as e:
                st.error("Unable to complete the request safely. Please try again.")

# Clear chat button
if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.session_state.pop("agent_settings", None)
    st.rerun()

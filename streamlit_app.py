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
    
    enable_cache = st.checkbox("Enable Cache", value=True)
    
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

# Initialize agent (with caching)
@st.cache_resource
def get_agent(_model, _max_retries, _enable_cache, _chunk_size):
    return create_self_rag_agent(
        max_retries=_max_retries,
        model=_model,
        enable_cache=_enable_cache,
        chunk_size=_chunk_size
    )

agent = get_agent(model, max_retries, enable_cache, chunk_size)

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "confidence" in message:
            st.caption(f"Confidence: {message['confidence']:.0%}")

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
                confidence = result.get("confidence", 0.0)
                
                st.markdown(answer)
                st.caption(f"Confidence: {confidence:.0%}")
                
                # Show details in expander
                with st.expander("Details"):
                    st.write(f"**Documents used:** {len(result.get('documents', []))}")
                    st.write(f"**Retries:** {result.get('retries', 0)}")
                    if result.get('_cached'):
                        st.info("📦 Cached result")
                
                # Add to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "confidence": confidence
                })
                
            except Exception as e:
                st.error(f"Error: {e}")

# Clear chat button
if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()

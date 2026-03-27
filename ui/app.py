"""Streamlit UI for the PubMed RAG system.

A polished, aesthetic interface for querying medical literature.

Usage:
    streamlit run ui/app.py
"""

import httpx
import streamlit as st

# --- Page config ---
st.set_page_config(
    page_title="PubMed RAG",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for a clean, modern look ---
st.markdown("""
<style>
    /* Main container */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }

    /* Header styling */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 1rem 0;
    }
    .main-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        font-size: 1.05rem;
        color: #555;
        margin-top: 0;
    }

    /* Answer card */
    .answer-card {
        background: linear-gradient(135deg, #f8f9fc 0%, #eef1f8 100%);
        border-left: 4px solid #4361ee;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .answer-card h3 {
        color: #4361ee;
        margin-top: 0;
        font-size: 1.1rem;
    }
    .answer-text {
        color: #2b2d42;
        font-size: 1rem;
        line-height: 1.7;
    }

    /* Source card */
    .source-card {
        background: #ffffff;
        border: 1px solid #e0e4ef;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.6rem 0;
        transition: box-shadow 0.2s;
    }
    .source-card:hover {
        box-shadow: 0 2px 12px rgba(67, 97, 238, 0.12);
    }
    .source-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
    }
    .source-pubid {
        font-weight: 600;
        color: #4361ee;
        font-size: 0.95rem;
    }
    .source-section {
        background: #eef1f8;
        color: #4361ee;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .source-score {
        background: #e8f5e9;
        color: #2e7d32;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .source-text {
        color: #444;
        font-size: 0.92rem;
        line-height: 1.6;
    }

    /* Stats bar */
    .stats-bar {
        display: flex;
        gap: 1.5rem;
        padding: 0.8rem 0;
        margin-top: 0.5rem;
    }
    .stat-item {
        display: flex;
        align-items: center;
        gap: 0.4rem;
        color: #666;
        font-size: 0.85rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #f8f9fc;
    }
    .sidebar-section {
        padding: 0.5rem 0;
    }
    .sidebar-section h4 {
        color: #4361ee;
        font-size: 0.9rem;
        margin-bottom: 0.3rem;
    }

    /* Input styling */
    .stTextInput > div > div > input {
        font-size: 1.05rem;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Example queries */
    .example-query {
        background: #f0f2f6;
        border-radius: 6px;
        padding: 0.5rem 0.8rem;
        margin: 0.3rem 0;
        cursor: pointer;
        font-size: 0.88rem;
        color: #333;
        border: 1px solid transparent;
        transition: all 0.2s;
    }
    .example-query:hover {
        border-color: #4361ee;
        background: #eef1f8;
    }
</style>
""", unsafe_allow_html=True)

# --- Constants ---
API_BASE = "http://localhost:8000"

EXAMPLE_QUERIES = [
    "What are the effects of chemotherapy on brain tumor patients?",
    "Does exercise improve outcomes in heart failure patients?",
    "What is the role of gut microbiome in autoimmune diseases?",
    "How effective is immunotherapy for lung cancer treatment?",
    "What are the risk factors for developing Alzheimer's disease?",
]


def query_api(question: str, top_k: int) -> dict | None:
    """Call the FastAPI backend."""
    try:
        resp = httpx.post(
            f"{API_BASE}/query",
            json={"question": question, "top_k": top_k},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        st.error(
            "Cannot connect to the API server. "
            "Start it with: `uvicorn api.main:app --port 8000`"
        )
        return None
    except httpx.HTTPStatusError as e:
        st.error(f"API error: {e.response.status_code} — {e.response.text}")
        return None


def check_health() -> dict | None:
    """Check API health."""
    try:
        resp = httpx.get(f"{API_BASE}/health", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


# --- Header ---
st.markdown("""
<div class="main-header">
    <h1>🔬 PubMed RAG</h1>
    <p>Ask questions about medical literature — powered by retrieval-augmented generation</p>
</div>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Settings")

    top_k = st.slider(
        "Number of sources",
        min_value=1,
        max_value=15,
        value=5,
        help="How many chunks to retrieve for context",
    )

    st.divider()

    # Health check
    health = check_health()
    if health:
        st.markdown("### System Status")
        st.markdown(f"**Status:** :green[Healthy]")
        st.markdown(f"**LLM:** `{health['llm_provider']}`")
        st.markdown(f"**Index size:** {health['index_size']:,} chunks")
        st.markdown(f"**Hybrid search:** {'On' if health['hybrid_search'] else 'Off'}")
        st.markdown(f"**Reranker:** {'On' if health['reranker'] else 'Off'}")
    else:
        st.markdown("### System Status")
        st.markdown("**Status:** :red[Offline]")
        st.caption("Start the API: `uvicorn api.main:app --port 8000`")

    st.divider()

    st.markdown("### Example Queries")
    for eq in EXAMPLE_QUERIES:
        if st.button(eq, key=eq, use_container_width=True):
            st.session_state["query_input"] = eq

    st.divider()
    st.caption("Built with FAISS, BGE, and Ollama/OpenAI")

# --- Main content ---
col1, col2 = st.columns([5, 1])
with col1:
    query_input = st.text_input(
        "Ask a medical question",
        value=st.session_state.get("query_input", ""),
        placeholder="e.g., What are the effects of chemotherapy on brain tumor patients?",
        label_visibility="collapsed",
    )
with col2:
    search_clicked = st.button("Search", type="primary", use_container_width=True)

# --- Process query ---
if search_clicked and query_input.strip():
    with st.spinner("Searching PubMed abstracts and generating answer..."):
        result = query_api(query_input.strip(), top_k)

    if result:
        # Stats bar
        latency = result.get("latency_ms", 0)
        n_sources = len(result.get("sources", []))
        provider = result.get("llm_provider", "unknown")

        st.markdown(f"""
        <div class="stats-bar">
            <div class="stat-item">⚡ {latency:.0f}ms</div>
            <div class="stat-item">📄 {n_sources} sources</div>
            <div class="stat-item">🤖 {provider}</div>
        </div>
        """, unsafe_allow_html=True)

        # Answer card
        answer = result.get("answer", "No answer generated.")
        st.markdown(f"""
        <div class="answer-card">
            <h3>Answer</h3>
            <div class="answer-text">{answer}</div>
        </div>
        """, unsafe_allow_html=True)

        # Sources
        sources = result.get("sources", [])
        if sources:
            st.markdown(f"#### Sources ({len(sources)})")

            for i, src in enumerate(sources, 1):
                chunk = src.get("chunk", {})
                pubid = chunk.get("pubid", "N/A")
                section = chunk.get("section", "")
                text = chunk.get("text", "")
                score = src.get("score", 0)

                section_badge = (
                    f'<span class="source-section">{section}</span>'
                    if section
                    else ""
                )

                st.markdown(f"""
                <div class="source-card">
                    <div class="source-header">
                        <span class="source-pubid">📑 PubID: {pubid}</span>
                        <div>
                            {section_badge}
                            <span class="source-score">Score: {score:.4f}</span>
                        </div>
                    </div>
                    <div class="source-text">{text}</div>
                </div>
                """, unsafe_allow_html=True)

elif search_clicked:
    st.warning("Please enter a question.")

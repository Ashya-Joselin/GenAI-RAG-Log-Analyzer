import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Log Analyzer AI",
    page_icon="🔍",
    layout="wide",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@300;600;800&display=swap');
    html, body, [class*="css"] { font-family: 'Sora', sans-serif; }
    .stApp { background: #0d0f14; color: #e2e8f0; }
    .hero-title {
        font-size: 2.6rem; font-weight: 800; letter-spacing: -0.03em;
        background: linear-gradient(120deg, #38bdf8 0%, #818cf8 60%, #f472b6 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-sub { color: #64748b; font-size: 0.95rem; font-weight: 300; margin-bottom: 2rem; }
    .answer-card {
        background: linear-gradient(135deg, #1e2433 0%, #151922 100%);
        border: 1px solid #2d3748; border-left: 3px solid #38bdf8;
        border-radius: 10px; padding: 1.2rem 1.5rem;
        font-size: 1.05rem; line-height: 1.7; margin-top: 1rem;
    }
    .badge {
        display: inline-block; background: #1e293b; border: 1px solid #334155;
        border-radius: 20px; padding: 2px 12px; font-size: 0.75rem;
        color: #94a3b8; margin-right: 0.5rem;
    }
    .source-chunk {
        background: #12151d; border: 1px solid #1e2d3d; border-radius: 8px;
        padding: 0.75rem 1rem; font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem; color: #94a3b8; white-space: pre-wrap; word-break: break-all;
    }
    .stTextInput > div > div > input {
        background: #1a1f2e !important; border: 1px solid #2d3748 !important;
        border-radius: 8px !important; color: #e2e8f0 !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 2px rgba(56,189,248,0.15) !important;
    }
    hr { border-color: #1e2d3d; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero-title">Log Analyzer AI</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Upload a log file, then ask anything about it</div>', unsafe_allow_html=True)


@st.cache_data(ttl=10)
def check_backend():
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.status_code == 200
    except:
        return False


if not check_backend():
    st.error("Cannot reach backend. Run: uvicorn api:app --reload")
    st.stop()

st.markdown("---")

uploaded_file = st.file_uploader("Upload log file", type=["txt"])

if uploaded_file:
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/plain")}

    with st.spinner("Uploading and indexing..."):
        try:
            response = requests.post(f"{API_URL}/upload", files=files, timeout=60)
        except:
            st.error("Backend connection lost")
            st.stop()

    if response.status_code == 201:
        data = response.json()
        st.success(f"{data['file_name']} indexed — {data['chunks_indexed']} chunks")
        st.session_state["index_ready"] = True
    else:
        st.error(response.text)

st.markdown("---")

index_ready = st.session_state.get("index_ready", False)

query = st.text_input(
    "Ask about the logs",
    placeholder="e.g. Were there any security threats?",
    disabled=not index_ready,
)

if not index_ready:
    st.caption("Upload a log file to enable queries")

if query and index_ready:
    with st.spinner("Analyzing..."):
        try:
            response = requests.post(
                f"{API_URL}/analyze",
                json={"query": query},
                timeout=60,
            )
        except:
            st.error("Backend connection lost")
            st.stop()

    if response.status_code == 200:
        data = response.json()

        st.markdown("#### Answer")
        st.markdown(
            f'<div class="answer-card">{data["answer"]}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<span class="badge">{data["latency_seconds"]}s</span>'
            f'<span class="badge">{data["chunks_retrieved"]} chunks</span>',
            unsafe_allow_html=True,
        )

        classified = data.get("classified", {})

        if any(classified.values()):
            with st.expander("Classified log lines"):
                for category, lines in classified.items():
                    if lines:
                        st.markdown(f"**{category.capitalize()}**")
                        for line in lines:
                            st.markdown(
                                f'<div class="source-chunk">{line}</div>',
                                unsafe_allow_html=True,
                            )
    else:
        st.error(response.text)
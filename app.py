import os
import streamlit as st
from rag_pipeline import query, ingest, load_dataset, load_index, INDEX_PATH

DATASET_PATH = "FO_Intelligence_Dataset_Template.xlsx"

def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY", "")

st.set_page_config(page_title="Family Office Intelligence", page_icon="🏦", layout="wide")

st.markdown("""
<style>
.header {
    background: linear-gradient(135deg, #1B4F72, #2E86C1);
    padding: 2rem;
    border-radius: 10px;
    color: white;
    margin-bottom: 1.5rem;
}
.answer-box {
    background: #f0fff4;
    border-left: 4px solid #27ae60;
    padding: 1rem 1.5rem;
    border-radius: 0 8px 8px 0;
    margin: 1rem 0;
    color: #1a1a1a !important;
    font-size: 15px;
    line-height: 1.6;
}
.answer-box * {
    color: #1a1a1a !important;
}
.tag {
    background: #e3f2fd;
    border: 1px solid #1976d2;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 12px;
    color: #1565c0 !important;
    display: inline-block;
    margin: 2px;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    top_k     = st.slider("Records to retrieve", 3, 15, 8)
    show_docs = st.checkbox("Show retrieved records", True)

    st.markdown("---")
    if st.button("🔄 Re-ingest Dataset", type="secondary"):
        with st.spinner("Re-embedding dataset..."):
            try:
                ingest(DATASET_PATH)
                st.success("Done.")
            except Exception as e:
                st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown("""**Stack**
- NumPy cosine similarity (vector search)
- all-MiniLM-L6-v2 (embeddings)
- Llama 3.1 70B via Groq (LLM)
- Streamlit (interface)""")

st.markdown("""
<div class="header">
    <h1 style="margin:0">🏦 Family Office Intelligence</h1>
    <p style="margin:4px 0 0; opacity:0.9">Query 262 verified SEC-registered family offices using natural language</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Records", "262")
col2.metric("Source", "SEC Form ADV")
col3.metric("Fields per Record", "57")
col4.metric("LLM", "Llama 3.1 70B")

st.markdown("---")


def run_query(question):
    api_key = get_api_key()
    if not api_key:
        st.error("GROQ_API_KEY not configured. Add it in Streamlit Cloud → App settings → Secrets.")
        return

    if not os.path.exists(INDEX_PATH):
        with st.spinner("Building index for the first time — takes about 60 seconds..."):
            try:
                ingest(DATASET_PATH)
            except Exception as e:
                st.error(f"Failed to ingest dataset: {e}")
                return

    try:
        index = load_index()
    except Exception as e:
        st.error(f"Could not load index: {e}")
        return

    with st.spinner("Searching and generating answer..."):
        result = query(question, index=index, top_k=top_k, api_key=api_key)

    st.markdown("### Answer")
    answer_html = result["answer"].replace("\n", "<br>")
    st.markdown(f'<div class="answer-box">{answer_html}</div>', unsafe_allow_html=True)

    st.markdown(
        "**Sources:** " + "  ".join(f'<span class="tag">{s}</span>' for s in result["sources"] if s),
        unsafe_allow_html=True
    )

    if show_docs:
        with st.expander(f"View {len(result['docs'])} retrieved records"):
            for i, (doc, score) in enumerate(zip(result["docs"], result["distances"])):
                st.markdown(f"**Record {i+1} — Score: {round(score, 3)}**")
                st.code(doc[:600] + ("..." if len(doc) > 600 else ""), language=None)
                st.markdown("---")


st.markdown("### 💡 Example queries")

examples = [
    "Which family offices are in Florida with AUM above $500M?",
    "Show me the largest family offices by AUM in the dataset",
    "Find all multi-family offices and their key contacts",
    "Which family offices in Texas have websites and phone numbers?",
    "Show me family offices with AUM between $1B and $5B",
    "Which family offices are based in New York?",
]

cols = st.columns(3)
for i, q in enumerate(examples):
    if cols[i % 3].button(q, key=f"ex{i}", use_container_width=True):
        run_query(q)

st.markdown("---")
st.markdown("### 🔍 Ask a question")

with st.form("query_form"):
    user_q = st.text_area(
        "Enter your query",
        height=80,
        placeholder="e.g. Which family offices in Colorado have AUM above $1B?",
        label_visibility="collapsed"
    )
    submitted = st.form_submit_button("Search", type="primary")

if submitted and user_q.strip():
    run_query(user_q.strip())

st.markdown("---")
st.markdown("### Dataset preview")
try:
    df = load_dataset(DATASET_PATH)
    display_cols = [c for c in df.columns if any(
        k in c.lower() for k in ["name", "type", "city", "state", "aum", "website"]
    )][:6]
    st.dataframe(df[display_cols].head(20), use_container_width=True)
except Exception as e:
    st.warning(f"Could not load dataset preview: {e}")
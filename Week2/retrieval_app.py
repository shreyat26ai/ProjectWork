"""
Streamlit chat interface for the retrieval workflow.

Run:
    streamlit run retrieval_app.py
"""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from ingestion_workflow import BASE_DIR, DOCS_DIR, LOADERS
from retrieval_workflow import DEFAULT_TOP_K, ask, build_graph, list_documents

load_dotenv(BASE_DIR / ".env")

st.set_page_config(page_title="Company docs Q&A", page_icon="📄", layout="wide")


@st.cache_resource
def get_graph():
    return build_graph()


@st.cache_data(ttl=300, show_spinner="Loading document list from Pinecone…")
def get_documents() -> dict[str, str]:
    """{file: department} for documents that are in Pinecone AND in the Company_Docs folder."""
    local = {p.name for p in DOCS_DIR.rglob("*")
             if p.is_file() and p.suffix.lower() in LOADERS and not p.name.startswith("~$")}
    return {name: dept for name, dept in list_documents().items() if name in local}


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Search settings")
    try:
        documents = get_documents()
    except Exception as exc:
        st.error(f"Could not reach Pinecone: {exc}")
        st.stop()

    departments = sorted(set(documents.values()))
    department = st.selectbox("Department", ["All"] + departments)

    if not documents:
        st.warning("None of the files in Company_Docs are in Pinecone yet. "
                   "Run `python ingestion_workflow.py --no-llm` first.")
        st.stop()

    available = [d for d, dept in documents.items() if department in ("All", dept)]
    selected = st.multiselect(
        "Documents",
        available,
        default=available,
        format_func=lambda d: f"{d} ({documents[d]})",
        help="Only these documents are searched. Leave empty to search all Company_Docs files.",
    )
    # never search outside Company_Docs, even with nothing selected
    search_sources = selected or available

    top_k = st.slider("Chunks to retrieve", 1, 15, DEFAULT_TOP_K)

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    if st.button("Refresh document list"):
        get_documents.clear()
        st.rerun()

    st.caption(f"{len(documents)} documents from Company_Docs.")


# ---------------------------------------------------------------- chat
st.title("Company docs Q&A")
st.caption("Answers come only from the documents stored in Pinecone, with the chunks they cite.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(matches: list[dict]) -> None:
    if not matches:
        return
    with st.expander(f"Sources ({len(matches)})"):
        st.dataframe(
            [{
                "score": round(m["score"], 3),
                "chunk": m["id"],
                "document": m["source"],
                "page": int(m["page"]) if m["page"] is not None else None,
                "department": m["department"],
            } for m in matches],
            hide_index=True,
            width="stretch",
        )


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            show_sources(msg.get("matches", []))

if question := st.chat_input("Ask a question about the company documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents…"):
            try:
                result = ask(
                    get_graph(),
                    question,
                    department=None if department == "All" else department,
                    top_k=top_k,
                    sources=search_sources,
                )
                answer, matches = result["answer"], result.get("matches", [])
            except Exception as exc:
                answer, matches = f"Something went wrong: {exc}", []
        st.markdown(answer)
        show_sources(matches)

    st.session_state.messages.append({"role": "assistant", "content": answer, "matches": matches})

"""
Streamlit view of the retrieval workflow, step by step.

Ask one question and watch it move through the LangGraph steps, then inspect the chunks
that were retrieved and which of them the answer cites. For everyday use, see the chat
page in retrieval_app.py.

Run:
    streamlit run retrieval_steps_app.py --server.port 8504
"""

from __future__ import annotations

import time

import streamlit as st
from dotenv import load_dotenv

from ingestion_workflow import BASE_DIR, DOCS_DIR, LOADERS
from retrieval_workflow import (DEFAULT_TOP_K, MIN_SCORE, NO_ANSWER_TEXT, build_graph,
                                list_documents, route_after_retrieve)

load_dotenv(BASE_DIR / ".env")

st.set_page_config(page_title="Retrieval steps", page_icon="🔎", layout="wide")

# node name in the graph -> (title, what it does)
STEPS = {
    "embed_query": ("Embed question", "Turn it into a vector"),
    "retrieve": ("Retrieve", "Find similar chunks"),
    "generate_answer": ("Generate answer", "Answer from the chunks"),
    "no_answer": ("No answer", "Reply with the default text"),
}
# status -> (fill, border, label)
STYLES = {
    "pending": ("#f1f3f5", "#adb5bd", "Waiting"),
    "running": ("#fff3bf", "#f08c00", "Running"),
    "done": ("#d3f9d8", "#2f9e44", "Done"),
    "failed": ("#ffe3e3", "#e03131", "Failed"),
    "skipped": ("#ffffff", "#ced4da", "Not used"),
}
# (from, to, label)
EDGES = [
    ("start", "embed_query", ""),
    ("embed_query", "retrieve", ""),
    ("retrieve", "generate_answer", "chunks found"),
    ("retrieve", "no_answer", f"none scored {MIN_SCORE:.2f}+"),
    ("generate_answer", "end", ""),
    ("no_answer", "end", ""),
]


@st.cache_resource
def get_graph():
    return build_graph()


@st.cache_data(ttl=300, show_spinner="Loading document list from Pinecone…")
def get_documents() -> dict[str, str]:
    """{file: department} for documents in Pinecone AND in Company_Docs, as in the chat page."""
    local = {p.name for p in DOCS_DIR.rglob("*")
             if p.is_file() and p.suffix.lower() in LOADERS and not p.name.startswith("~$")}
    return {name: dept for name, dept in list_documents().items() if name in local}


def workflow_dot(status: dict[str, str], details: dict[str, str]) -> str:
    """Graphviz source for the workflow, with the branch that was not taken greyed out."""
    lines = [
        "digraph {", 'rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.5;',
        'node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=12 margin="0.18,0.12"];',
        'edge [color="#868e96" fontname="Helvetica" fontsize=10 fontcolor="#868e96"];',
        'start [label="Question" shape=oval style=filled fillcolor="#e7f5ff" color="#1c7ed6"];',
        'end [label="Reply" shape=oval style=filled fillcolor="#e7f5ff" color="#1c7ed6"];',
    ]
    for name, (title, purpose) in STEPS.items():
        fill, border, label = STYLES[status[name]]
        skipped = status[name] == "skipped"
        lines.append(f'{name} [label="{title}\\n{details.get(name, purpose)}\\n{label}" '
                     f'fillcolor="{fill}" color="{border}" '
                     f'fontcolor="{"#868e96" if skipped else "#212529"}" '
                     f'style="rounded,filled{",dashed" if skipped else ""}"];')
    for a, b, label in EDGES:
        unused = "skipped" in (status.get(a), status.get(b))
        style = ' style=dashed color="#dee2e6"' if unused else ""
        lines.append(f'{a} -> {b} [label="{label}"{style}];')
    return "\n".join(lines + ["}"])


def describe(name: str, state: dict) -> str:
    """Short result shown inside a finished step."""
    if name == "embed_query":
        return f"{len(state['query_vector'])} numbers"
    if name == "retrieve":
        matches = state["matches"]
        if not matches:
            return "0 chunks kept"
        return f"{len(matches)} chunks, best score {max(m['score'] for m in matches):.2f}"
    if name == "generate_answer":
        if NO_ANSWER_TEXT in state["answer"]:
            return "Answer not in the chunks"
        n = len(cited_ids(state))
        return f"{n} chunk{'' if n == 1 else 's'} cited"
    return "Default text sent"


def cited_ids(state: dict) -> set[str]:
    return {m["id"] for m in state.get("matches", []) if m["id"] in state.get("answer", "")}


def run_question(inputs: dict, diagram) -> dict:
    """Run the real LangGraph workflow and redraw the diagram after every step."""
    status = dict.fromkeys(STEPS, "pending")
    details, seconds, state, error = {}, {}, dict(inputs), None

    status["embed_query"] = "running"
    diagram.graphviz_chart(workflow_dot(status, details))
    last = time.perf_counter()
    try:
        for event in get_graph().stream(inputs, stream_mode="updates"):
            now = time.perf_counter()
            for name, update in event.items():
                state.update(update or {})
                status[name], details[name] = "done", describe(name, state)
                seconds[name] = now - last
                if name == "embed_query":
                    status["retrieve"] = "running"
                elif name == "retrieve":
                    chosen = route_after_retrieve(state)       # same rule the graph uses
                    other = "no_answer" if chosen == "generate_answer" else "generate_answer"
                    status[chosen], status[other] = "running", "skipped"
            last = now
            diagram.graphviz_chart(workflow_dot(status, details))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        status = {n: "failed" if s == "running" else s for n, s in status.items()}
        diagram.graphviz_chart(workflow_dot(status, details))
    return {"status": status, "details": details, "seconds": seconds, "state": state, "error": error}


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Search settings")
    try:
        documents = get_documents()
    except Exception as exc:
        st.error(f"Could not reach Pinecone: {exc}")
        st.stop()
    if not documents:
        st.warning("None of the files in Company_Docs are in Pinecone yet. Run the ingestion workflow first.")
        st.stop()

    department = st.selectbox("Department", ["All"] + sorted(set(documents.values())))
    available = [d for d, dept in documents.items() if department in ("All", dept)]
    selected = st.multiselect("Documents", available, default=available,
                              help="Leave empty to search all Company_Docs files.")
    top_k = st.slider("Chunks to retrieve", 1, 15, DEFAULT_TOP_K)
    st.caption(f"Chunks scoring under {MIN_SCORE:.2f} are dropped.")


# ---------------------------------------------------------------- main page
st.title("Retrieval steps")
st.caption("See how a question about the company documents becomes an answer.")

with st.form("ask"):
    question = st.text_input("Question", placeholder="for example: How long must I stay after welding?")
    submitted = st.form_submit_button("Run question", type="primary")

diagram = st.empty()
if submitted and question.strip():
    st.session_state.run = run_question({
        "question": question.strip(),
        "department": None if department == "All" else department,
        "sources": selected or available,      # never search outside Company_Docs
        "top_k": top_k,
    }, diagram)
else:
    if submitted:
        st.warning("Type a question first.")
    previous = st.session_state.get("run")
    diagram.graphviz_chart(workflow_dot(previous["status"], previous["details"]) if previous
                           else workflow_dot(dict.fromkeys(STEPS, "pending"), {}))

run = st.session_state.get("run")
if not run:
    st.stop()

# ---------------------------------------------------------------- results
state = run["state"]
matches, cited = state.get("matches", []), cited_ids(state)

st.subheader(state["question"])
st.caption(f"Searched {len(state['sources'])} documents for up to {state['top_k']} chunks.")
if run["error"]:
    st.error(f"The run stopped: {run['error']}")
if state.get("answer"):
    st.markdown(state["answer"].replace("$", "\\$"))      # keep dollar amounts from rendering as math

cols = st.columns(4)
cols[0].metric("Chunks kept", len(matches))
cols[1].metric("Best score", f"{max(m['score'] for m in matches):.2f}" if matches else "None")
cols[2].metric("Chunks cited", len(cited))
cols[3].metric("Time", f"{sum(run['seconds'].values()):.1f} s")

tab_chunks, tab_times = st.tabs(["Retrieved chunks", "Time per step"])

with tab_chunks:
    if not matches:
        st.write("No chunks to show.")
    for rank, m in enumerate(matches, start=1):
        page = f", page {m['page']:.0f}" if m["page"] is not None else ""
        mark = " (cited)" if m["id"] in cited else ""
        with st.expander(f"{rank}. {m['id']}{page}, score {m['score']:.3f}{mark}"):
            st.caption(f"{m['source']}, {m['department']}")
            st.text(m["text"])

with tab_times:
    st.dataframe([{"step": STEPS[n][0], "seconds": round(s, 2)} for n, s in run["seconds"].items()],
                 hide_index=True, width="stretch")

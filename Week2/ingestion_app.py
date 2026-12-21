"""
Streamlit interface for the ingestion workflow.

Shows the LangGraph steps as a diagram, runs them with live status, and lets you browse
the documents, chunks and summaries they produce.

Run:
    streamlit run ingestion_app.py --server.port 8503
"""

from __future__ import annotations

import time

import streamlit as st
from dotenv import load_dotenv

from ingestion_workflow import BASE_DIR, DOCS_DIR, LOADERS, DeptOwner, build_graph

load_dotenv(BASE_DIR / ".env")

st.set_page_config(page_title="Document ingestion", page_icon="📥", layout="wide")

# node name in the graph -> (title, what it does)
STEPS = {
    "load_documents": ("Load", "Read the files"),
    "split_documents": ("Split", "Cut into chunks"),
    "embed_and_store": ("Embed and store", "Save vectors to Pinecone"),
    "summarize_documents": ("Summarize", "One summary per file"),
    "build_overview": ("Overview", "Summary of the whole set"),
}
# status -> (fill, border, label)
STYLES = {
    "pending": ("#f1f3f5", "#adb5bd", "Waiting"),
    "running": ("#fff3bf", "#f08c00", "Running"),
    "done": ("#d3f9d8", "#2f9e44", "Done"),
    "failed": ("#ffe3e3", "#e03131", "Failed"),
    "skipped": ("#ffffff", "#ced4da", "Skipped"),
}


def list_files() -> list:
    return sorted(p for p in DOCS_DIR.rglob("*")
                  if p.is_file() and p.suffix.lower() in LOADERS and not p.name.startswith("~$"))


def enabled_steps(use_embed: bool, use_llm: bool) -> list[str]:
    steps = ["load_documents", "split_documents"]
    if use_embed:
        steps.append("embed_and_store")
    if use_llm:
        steps += ["summarize_documents", "build_overview"]
    return steps


def initial_status(steps: list[str]) -> dict[str, str]:
    return {name: "pending" if name in steps else "skipped" for name in STEPS}


def workflow_dot(status: dict[str, str], details: dict[str, str]) -> str:
    """Graphviz source for the workflow; the path skips over steps that are turned off."""
    lines = [
        "digraph {", 'rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.35;',
        'node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=12 margin="0.18,0.12"];',
        'edge [color="#868e96"];',
        'start [label="Company_Docs" shape=folder style=filled fillcolor="#e7f5ff" color="#1c7ed6"];',
        'end [label="Finished" shape=oval style=filled fillcolor="#e7f5ff" color="#1c7ed6"];',
    ]
    for name, (title, purpose) in STEPS.items():
        fill, border, label = STYLES[status[name]]
        style = "rounded,filled,dashed" if status[name] == "skipped" else "rounded,filled"
        font = "#868e96" if status[name] == "skipped" else "#212529"
        text = f"{title}\\n{details.get(name, purpose)}\\n{label}"
        lines.append(f'{name} [label="{text}" fillcolor="{fill}" color="{border}" '
                     f'fontcolor="{font}" style="{style}"];')
    active = ["start"] + [n for n in STEPS if status[n] != "skipped"] + ["end"]
    lines += [f"{a} -> {b};" for a, b in zip(active, active[1:])]
    # keep skipped steps in their place in the row
    full = ["start", *STEPS, "end"]
    drawn = set(zip(active, active[1:]))
    lines += [f"{a} -> {b} [style=dashed color=\"#dee2e6\"];"
              for a, b in zip(full, full[1:]) if (a, b) not in drawn]
    return "\n".join(lines + ["}"])


def describe(name: str, update: dict) -> str:
    """Short result shown inside a finished step."""
    if name == "load_documents":
        docs = update.get("documents", [])
        return f"{len({d.metadata['source'] for d in docs})} files, {len(docs)} sections"
    if name == "split_documents":
        return f"{len(update.get('chunks', []))} chunks"
    if name == "embed_and_store":
        return f"{update.get('stored', 0)} vectors stored"
    if name == "summarize_documents":
        return f"{len(update.get('summaries', {}))} summaries"
    return "Overview written"


def run_workflow(use_embed: bool, use_llm: bool, diagram) -> dict:
    """Run the real LangGraph workflow and redraw the diagram after every step."""
    steps = enabled_steps(use_embed, use_llm)
    status, details, state = initial_status(steps), {}, {}
    error, start = None, time.perf_counter()

    status[steps[0]] = "running"
    diagram.graphviz_chart(workflow_dot(status, details))
    try:
        inputs = {"docs_dir": str(DOCS_DIR), "use_embed": use_embed, "use_llm": use_llm}
        for event in build_graph().stream(inputs, stream_mode="updates"):
            for name, update in event.items():
                update = update or {}
                state.update(update)
                status[name], details[name] = "done", describe(name, update)
                following = steps[steps.index(name) + 1:]
                if following:
                    status[following[0]] = "running"
            diagram.graphviz_chart(workflow_dot(status, details))
        # the graph ends early when there is nothing to process
        status = {n: "skipped" if s in ("pending", "running") else s for n, s in status.items()}
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        status = {n: "failed" if s == "running" else s for n, s in status.items()}

    diagram.graphviz_chart(workflow_dot(status, details))
    return {"status": status, "details": details, "state": state, "error": error,
            "seconds": time.perf_counter() - start}


# ---------------------------------------------------------------- sidebar
files = list_files()

with st.sidebar:
    st.header("Run settings")
    use_embed = st.toggle("Save to Pinecone", value=False,
                          help="Embeds every chunk and replaces the stored vectors for these files.")
    use_llm = st.toggle("Write summaries", value=False,
                        help="Uses the chat model to summarize each file and the whole set.")
    if use_embed:
        st.warning("This replaces the vectors the chat app searches for these files.")
    elif not use_llm:
        st.info("Preview only: reads and splits the files. No API calls, nothing is saved.")

    label = "Run and save to Pinecone" if use_embed else "Run" if use_llm else "Run preview"
    run_clicked = st.button(label, type="primary", disabled=not files, width="stretch")


# ---------------------------------------------------------------- main page
st.title("Document ingestion")
st.caption("Turns the files in Company_Docs into searchable chunks for the Q&A chat.")

diagram = st.empty()
if run_clicked:
    st.session_state.run = run_workflow(use_embed, use_llm, diagram)
run = st.session_state.get("run")
if run and not run_clicked:
    diagram.graphviz_chart(workflow_dot(run["status"], run["details"]))
elif not run:
    diagram.graphviz_chart(workflow_dot(initial_status(enabled_steps(use_embed, use_llm)), {}))

if not files:
    st.warning("There are no supported files in Company_Docs. Add a .pdf, .docx, .txt or .md file.")
    st.stop()

if not run:
    st.subheader("Files to ingest")
    st.dataframe(
        [{"file": p.name, "department": DeptOwner.get(p.name, "Unknown"),
          "size (KB)": round(p.stat().st_size / 1024, 1)} for p in files],
        hide_index=True, width="stretch",
    )
    st.stop()

# ---------------------------------------------------------------- results
state = run["state"]
documents, chunks = state.get("documents", []), state.get("chunks", [])

if run["error"]:
    st.error(f"The run stopped: {run['error']}")
    if run["status"]["embed_and_store"] == "failed":
        st.warning("Old vectors are removed before new ones are saved, so some files may be missing "
                   "from the chat. Fix the problem and run again.")
for err in state.get("errors", []):
    st.error(f"Could not read {err}")

cols = st.columns(4)
cols[0].metric("Files", len({d.metadata["source"] for d in documents}))
cols[1].metric("Chunks", len(chunks))
cols[2].metric("Vectors saved", state.get("stored", 0))
cols[3].metric("Time", f"{run['seconds']:.1f} s")

tab_files, tab_chunks, tab_summaries = st.tabs(["Files", "Chunks", "Summaries"])

with tab_files:
    rows = []
    for source in sorted({d.metadata["source"] for d in documents}):
        sizes = [len(c.page_content) for c in chunks if c.metadata["source"] == source]
        rows.append({
            "file": source,
            "department": DeptOwner.get(source, "Unknown"),
            "sections": sum(d.metadata["source"] == source for d in documents),
            "chunks": len(sizes),
            "average chunk (characters)": round(sum(sizes) / len(sizes)) if sizes else 0,
        })
    st.dataframe(rows, hide_index=True, width="stretch")

with tab_chunks:
    if chunks:
        source = st.selectbox("File", sorted({c.metadata["source"] for c in chunks}))
        search = st.text_input("Find text in chunks", placeholder="for example: safety glasses")
        # number chunks the same way embed_and_store does, so ids match the chat's citations
        stem = source.rsplit(".", 1)[0]
        numbered = [(f"{stem}-{n:03d}", c)
                    for n, c in enumerate(c for c in chunks if c.metadata["source"] == source)]
        shown = [(cid, c) for cid, c in numbered if search.lower() in c.page_content.lower()]
        st.caption(f"{len(shown)} of {len(numbered)} chunks")
        for cid, c in shown:
            page = f", page {c.metadata['page']}" if "page" in c.metadata else ""
            with st.expander(f"{cid}{page} ({len(c.page_content)} characters)"):
                st.text(c.page_content)
    else:
        st.write("No chunks were produced.")

with tab_summaries:
    if state.get("overview"):
        st.subheader("Overview")
        st.markdown(state["overview"])
    for name, summary in state.get("summaries", {}).items():
        with st.expander(name):
            st.markdown(summary)
    if not state.get("summaries"):
        st.write("Turn on **Write summaries** in the sidebar and run again to see summaries here.")

"""
LangGraph workflow that reads every document under Company_Docs/.

Graph:  load_documents -> split_documents -> embed_and_store -> summarize_documents -> build_overview

Usage:
    python ingestion_workflow.py                       # read + chunk + embed/store + LLM summaries
    python ingestion_workflow.py --no-llm              # read + chunk + embed/store, no summaries
    python ingestion_workflow.py --no-llm --no-embed   # read + chunk only (no API calls)
    python ingestion_workflow.py --show-embeddings     # print vectors stored in Pinecone

Env (.env):
    OPENROUTER_API_KEY   required unless both --no-llm and --no-embed
    OPENROUTER_MODEL     optional, default "openai/gpt-4o-mini"
    PINECONE_API_KEY     required unless --no-embed
    PINECONE_INDEX_NAME  required unless --no-embed
    PINECONE_NAMESPACE   optional, default "company-docs"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TypedDict

from docx import Document as DocxFile
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from pinecone import Pinecone
from pypdf import PdfReader

BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "Company_Docs"

# file name -> department that owns it
DeptOwner = {
    "HF_employee_handbook.docx": "HR",
    "HFEquip_manual.docx": "Engineering",
    "HFMaintenance_log.pdf": "IT",
}

# Must match the vectors already in the Pinecone index (512-dim, cosine).
EMBED_MODEL = "openai/text-embedding-3-small"
EMBED_DIMENSIONS = 512
EMBED_BATCH = 100
DEFAULT_NAMESPACE = "company-docs"


# ---------------------------------------------------------------- state
class DocState(TypedDict, total=False):
    docs_dir: str
    use_llm: bool
    use_embed: bool
    documents: list[Document]          # one per page (PDF) / per file (DOCX)
    chunks: list[Document]
    stored: int                        # vectors upserted to Pinecone
    summaries: dict[str, str]          # file name -> summary
    overview: str
    errors: list[str]


# ---------------------------------------------------------------- loaders
def read_pdf(path: Path) -> list[Document]:
    reader = PdfReader(str(path))
    return [
        Document(page_content=text, metadata={"source": path.name, "page": i + 1, "type": "pdf"})
        for i, page in enumerate(reader.pages)
        if (text := (page.extract_text() or "").strip())
    ]


def read_docx(path: Path) -> list[Document]:
    doc = DocxFile(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:  # keep table content too
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    text = "\n".join(parts).strip()
    return [Document(page_content=text, metadata={"source": path.name, "type": "docx"})] if text else []


def read_txt(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [Document(page_content=text, metadata={"source": path.name, "type": "txt"})] if text else []


LOADERS = {".pdf": read_pdf, ".docx": read_docx, ".txt": read_txt, ".md": read_txt}


# ---------------------------------------------------------------- nodes
def load_documents(state: DocState) -> DocState:
    docs_dir = Path(state.get("docs_dir") or DOCS_DIR)
    documents, errors = [], []
    for path in sorted(docs_dir.rglob("*")):
        loader = LOADERS.get(path.suffix.lower())
        if not path.is_file() or loader is None or path.name.startswith("~$"):
            continue
        try:
            loaded = loader(path)
            documents.extend(loaded)
            print(f"  loaded {path.name}: {len(loaded)} section(s)")
        except Exception as exc:  # keep going if one file is bad
            errors.append(f"{path.name}: {exc}")
    return {"documents": documents, "errors": errors}


def split_documents(state: DocState) -> DocState:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(state["documents"])
    print(f"  split into {len(chunks)} chunks")
    return {"chunks": chunks}


def embed_and_store(state: DocState) -> DocState:
    """Embed every chunk and upsert it to Pinecone.

    Ids follow the index's existing convention, "<file stem>-NNN". Before writing a
    file's chunks, that file's old vectors are deleted, so a re-run never leaves stale
    chunks behind. Vectors from other files are not touched.
    """
    chunks = state["chunks"]
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")
    index = Pinecone(api_key=os.environ["PINECONE_API_KEY"]).Index(os.environ["PINECONE_INDEX_NAME"])
    namespace = os.getenv("PINECONE_NAMESPACE", DEFAULT_NAMESPACE)

    # ids and metadata
    records, counters = [], {}
    for ch in chunks:
        source = ch.metadata["source"]
        n = counters[source] = counters.get(source, -1) + 1
        chunk_id = f"{Path(source).stem}-{n:03d}"
        metadata = {
            "chunk_id": chunk_id,
            "source": source,
            "department": DeptOwner.get(source, "Unknown"),
            "type": ch.metadata.get("type", ""),
            "text": ch.page_content,
        }
        if "page" in ch.metadata:
            metadata["page"] = ch.metadata["page"]
        records.append((chunk_id, ch.page_content, metadata))

    # drop each file's previous vectors
    for source in counters:
        old_ids = [getattr(x, "id", x)
                   for page in index.list(prefix=f"{Path(source).stem}-", namespace=namespace)
                   for x in page]
        if old_ids:
            index.delete(ids=old_ids, namespace=namespace)
            print(f"  removed {len(old_ids)} old vectors for {source}")

    # embed + upsert in batches
    stored = []
    for start in range(0, len(records), EMBED_BATCH):
        batch = records[start:start + EMBED_BATCH]
        resp = client.embeddings.create(model=EMBED_MODEL, input=[t for _, t, _ in batch],
                                        dimensions=EMBED_DIMENSIONS)
        vectors = [{"id": cid, "values": e.embedding, "metadata": md}
                   for (cid, _, md), e in zip(batch, resp.data)]
        index.upsert(vectors=vectors, namespace=namespace)
        stored.extend(vectors)

    for source, n in counters.items():
        print(f"\n  stored {n + 1} vectors for {source} ({DeptOwner.get(source, 'Unknown')})")
        for v in stored:
            if v["metadata"]["source"] == source:
                _print_vector(v["id"], v["values"], v["metadata"].get("page"))
    return {"stored": len(records)}


def _print_vector(vid: str, values: list[float], page=None, n_values: int = 8) -> None:
    """Print one embedding: id, length, L2 norm and its first n_values numbers."""
    norm = sum(x * x for x in values) ** 0.5
    head = ", ".join(f"{x:+.4f}" for x in values[:n_values])
    loc = f" p.{page:.0f}" if page is not None else ""
    print(f"    {vid}{loc}  dim={len(values)}  norm={norm:.3f}")
    print(f"        [{head}, ...]")


def _llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
    )


def summarize_documents(state: DocState) -> DocState:
    by_source: dict[str, list[str]] = {}
    for d in state["documents"]:
        by_source.setdefault(d.metadata["source"], []).append(d.page_content)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You summarize internal company documents accurately and concisely."),
        ("human", "Document: {name}\n\n{text}\n\n"
                  "Write a summary: purpose of the document, key points as bullets, "
                  "and any important numbers, dates, or action items."),
    ])
    chain = prompt | _llm()

    summaries = {}
    for name, pages in by_source.items():
        text = "\n\n".join(pages)[:60_000]  # stay well inside the context window
        summaries[name] = chain.invoke({"name": name, "text": text}).content
        print(f"  summarized {name}")
    return {"summaries": summaries}


def build_overview(state: DocState) -> DocState:
    joined = "\n\n".join(f"### {n}\n{s}" for n, s in state["summaries"].items())
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You write short executive overviews of company document sets."),
        ("human", "Here are summaries of documents in a company folder:\n\n{joined}\n\n"
                  "Write a brief overview of what this document set covers and how the documents relate."),
    ])
    overview = (prompt | _llm()).invoke({"joined": joined}).content
    return {"overview": overview}


def route_after_split(state: DocState) -> str:
    if state.get("use_embed", True) and state.get("chunks"):
        return "embed_and_store"
    return route_after_store(state)


def route_after_store(state: DocState) -> str:
    return "summarize_documents" if state.get("use_llm", True) and state.get("documents") else END


# ---------------------------------------------------------------- graph
def build_graph():
    g = StateGraph(DocState)
    g.add_node("load_documents", load_documents)
    g.add_node("split_documents", split_documents)
    g.add_node("embed_and_store", embed_and_store)
    g.add_node("summarize_documents", summarize_documents)
    g.add_node("build_overview", build_overview)

    g.add_edge(START, "load_documents")
    g.add_edge("load_documents", "split_documents")
    g.add_conditional_edges("split_documents", route_after_split,
                            ["embed_and_store", "summarize_documents", END])
    g.add_conditional_edges("embed_and_store", route_after_store, ["summarize_documents", END])
    g.add_edge("summarize_documents", "build_overview")
    g.add_edge("build_overview", END)
    return g.compile()


# ---------------------------------------------------------------- inspect
def show_embeddings(docs_dir: Path = DOCS_DIR, n_values: int = 8) -> None:
    """Print the vectors stored in Pinecone for the files in docs_dir.

    Reads them back from the index (no new embedding calls). For each chunk shows its id,
    department, vector length, L2 norm and the first n_values numbers (no document text).
    """
    index = Pinecone(api_key=os.environ["PINECONE_API_KEY"]).Index(os.environ["PINECONE_INDEX_NAME"])
    namespace = os.getenv("PINECONE_NAMESPACE", DEFAULT_NAMESPACE)
    files = sorted(p for p in Path(docs_dir).rglob("*")
                   if p.is_file() and p.suffix.lower() in LOADERS and not p.name.startswith("~$"))

    total = 0
    for path in files:
        ids = sorted(getattr(x, "id", x)
                     for page in index.list(prefix=f"{path.stem}-", namespace=namespace)
                     for x in page)
        print(f"\n=== {path.name} ({DeptOwner.get(path.name, 'Unknown')}): {len(ids)} vectors ===")
        for start in range(0, len(ids), 100):
            fetched = index.fetch(ids=ids[start:start + 100], namespace=namespace).vectors
            for vid in ids[start:start + 100]:
                v = fetched[vid]
                _print_vector(vid, list(v.values), (v.metadata or {}).get("page"), n_values)
        total += len(ids)
    print(f"\n{total} vectors shown from index '{os.environ['PINECONE_INDEX_NAME']}', "
          f"namespace '{namespace}'")


def main():
    load_dotenv(BASE_DIR / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-dir", default=str(DOCS_DIR))
    ap.add_argument("--no-llm", action="store_true", help="skip LLM summaries")
    ap.add_argument("--no-embed", action="store_true", help="skip embedding and storing in Pinecone")
    ap.add_argument("--show-embeddings", action="store_true",
                    help="only print the vectors already stored in Pinecone, then exit")
    args = ap.parse_args()

    if args.show_embeddings:
        show_embeddings(Path(args.docs_dir))
        return

    graph = build_graph()
    print("Running workflow...")
    result = graph.invoke({"docs_dir": args.docs_dir, "use_llm": not args.no_llm,
                           "use_embed": not args.no_embed})

    print(f"\nDocuments: {len({d.metadata['source'] for d in result['documents']})} files, "
          f"{len(result['documents'])} sections, {len(result['chunks'])} chunks, "
          f"{result.get('stored', 0)} vectors stored in Pinecone")
    for err in result.get("errors", []):
        print(f"  ERROR {err}")

    if args.no_llm:
        return

    for name, summary in result["summaries"].items():
        print(f"\n=== {name} ===\n{summary}")
    print(f"\n=== OVERVIEW ===\n{result['overview']}")


if __name__ == "__main__":
    main()

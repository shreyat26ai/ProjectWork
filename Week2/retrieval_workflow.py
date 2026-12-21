"""
LangGraph workflow that answers questions from the documents stored in Pinecone
by ingestion_workflow.py.

Graph:  embed_query -> retrieve -> generate_answer   (relevant chunks found)
                                -> no_answer         (nothing scored >= MIN_SCORE)

Usage:
    python retrieval_workflow.py "How often is the laser cutter serviced?"
    python retrieval_workflow.py "What is the PTO policy?" --department HR
    python retrieval_workflow.py --top-k 8 "..."
    python retrieval_workflow.py                 # interactive: ask questions until you type 'exit'

Env (.env):
    OPENROUTER_API_KEY   required
    OPENROUTER_MODEL     optional, default "openai/gpt-4o-mini"
    PINECONE_API_KEY     required
    PINECONE_INDEX_NAME  required
    PINECONE_NAMESPACE   optional, default "company-docs"
"""

from __future__ import annotations

import argparse
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from pinecone import Pinecone

# Same embedding settings as ingestion, so query and document vectors are comparable.
from ingestion_workflow import (BASE_DIR, DEFAULT_NAMESPACE, EMBED_DIMENSIONS,
                                EMBED_MODEL)

DEFAULT_TOP_K = 5
MIN_SCORE = 0.30          # matches below this cosine score are treated as not relevant
NO_ANSWER_TEXT = "Sorry, I don't have this data available."


# ---------------------------------------------------------------- state
class RetrievalState(TypedDict, total=False):
    question: str
    department: str | None             # optional metadata filter, e.g. "HR"
    sources: list[str] | None          # optional: only these files, e.g. ["HFEquip_manual.docx"]
    top_k: int
    query_vector: list[float]
    matches: list[dict]                # id, score, source, department, page, text
    answer: str


# ---------------------------------------------------------------- clients
def _openrouter() -> OpenAI:
    return OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")


def _index():
    return Pinecone(api_key=os.environ["PINECONE_API_KEY"]).Index(os.environ["PINECONE_INDEX_NAME"])


def _llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
    )


# ---------------------------------------------------------------- nodes
def embed_query(state: RetrievalState) -> RetrievalState:
    resp = _openrouter().embeddings.create(model=EMBED_MODEL, input=[state["question"]],
                                           dimensions=EMBED_DIMENSIONS)
    return {"query_vector": resp.data[0].embedding}


def retrieve(state: RetrievalState) -> RetrievalState:
    conditions = []
    if state.get("department"):
        conditions.append({"department": {"$eq": state["department"]}})
    if state.get("sources"):
        conditions.append({"source": {"$in": list(state["sources"])}})
    kwargs = {}
    if conditions:
        kwargs["filter"] = conditions[0] if len(conditions) == 1 else {"$and": conditions}
    result = _index().query(
        vector=state["query_vector"],
        top_k=state.get("top_k") or DEFAULT_TOP_K,
        namespace=os.getenv("PINECONE_NAMESPACE", DEFAULT_NAMESPACE),
        include_metadata=True,
        **kwargs,
    )
    matches = []
    for m in result.matches:
        if m.score < MIN_SCORE:
            continue
        md = m.metadata or {}
        matches.append({
            "id": m.id,
            "score": m.score,
            "source": md.get("source", ""),
            "department": md.get("department", "Unknown"),
            "page": md.get("page"),
            "text": md.get("text", ""),
        })
    return {"matches": matches}


def generate_answer(state: RetrievalState) -> RetrievalState:
    context = "\n\n".join(
        f"[{m['id']}] (source: {m['source']}"
        f"{', page ' + format(m['page'], '.0f') if m['page'] is not None else ''}"
        f", department: {m['department']})\n{m['text']}"
        for m in state["matches"]
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You answer questions about internal company documents. Use only the "
                   "context provided. Cite the chunk ids you used in square brackets, e.g. "
                   "[HFEquip_manual-003]. If the context does not contain the answer, reply "
                   f"with exactly: {NO_ANSWER_TEXT} Do not guess."),
        ("human", "Context:\n\n{context}\n\nQuestion: {question}"),
    ])
    answer = (prompt | _llm()).invoke({"context": context, "question": state["question"]}).content
    return {"answer": answer}


def no_answer(state: RetrievalState) -> RetrievalState:
    return {"answer": NO_ANSWER_TEXT}


def route_after_retrieve(state: RetrievalState) -> str:
    return "generate_answer" if state.get("matches") else "no_answer"


# ---------------------------------------------------------------- graph
def build_graph():
    g = StateGraph(RetrievalState)
    g.add_node("embed_query", embed_query)
    g.add_node("retrieve", retrieve)
    g.add_node("generate_answer", generate_answer)
    g.add_node("no_answer", no_answer)

    g.add_edge(START, "embed_query")
    g.add_edge("embed_query", "retrieve")
    g.add_conditional_edges("retrieve", route_after_retrieve, ["generate_answer", "no_answer"])
    g.add_edge("generate_answer", END)
    g.add_edge("no_answer", END)
    return g.compile()


def ask(graph, question: str, department: str | None = None, top_k: int = DEFAULT_TOP_K,
        sources: list[str] | None = None) -> dict:
    """Run one question through the workflow and return the final state."""
    return graph.invoke({"question": question, "department": department, "top_k": top_k,
                         "sources": sources})


def list_documents() -> dict[str, str]:
    """Return {source file: department} for every document stored in the index."""
    index = _index()
    namespace = os.getenv("PINECONE_NAMESPACE", DEFAULT_NAMESPACE)
    ids = [getattr(x, "id", x) for page in index.list(namespace=namespace) for x in page]
    docs: dict[str, str] = {}
    for start in range(0, len(ids), 100):
        for v in index.fetch(ids=ids[start:start + 100], namespace=namespace).vectors.values():
            md = v.metadata or {}
            if md.get("source"):
                docs.setdefault(md["source"], md.get("department", "Unknown"))
    return dict(sorted(docs.items()))


def print_result(result: dict) -> None:
    print(f"\nAnswer:\n{result['answer']}")
    if result.get("matches"):
        print("\nSources:")
        for m in result["matches"]:
            page = f" p.{m['page']:.0f}" if m["page"] is not None else ""
            print(f"  {m['score']:.3f}  {m['id']}{page}  ({m['department']})")


def main():
    load_dotenv(BASE_DIR / ".env")
    ap = argparse.ArgumentParser(description="Ask questions about the company documents.")
    ap.add_argument("question", nargs="*", help="question to ask; omit for interactive mode")
    ap.add_argument("--department", help="only search documents owned by this department, e.g. HR, IT")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="number of chunks to retrieve")
    args = ap.parse_args()

    graph = build_graph()

    if args.question:
        print_result(ask(graph, " ".join(args.question), args.department, args.top_k))
        return

    print("Ask a question about the company documents (type 'exit' to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        if question:
            print_result(ask(graph, question, args.department, args.top_k))


if __name__ == "__main__":
    main()

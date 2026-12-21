"""
Evaluation agent for the retrieval workflow.

Runs a set of test questions through retrieval_workflow.py and grades every answer.

Graph (one run per test case):

    run_rag -> check_retrieval -> (negative case)  check_refusal -> END
                               -> (normal case)    judge_answer  -> END

Checks per case:
    retrieval   did any retrieved chunk come from the document that holds the answer?
    citations   does the answer cite chunk ids, and were those chunks actually retrieved?
    correctness LLM judge: does the answer match the expected answer?
    grounded    LLM judge: is every claim in the answer supported by the retrieved chunks?
    refusal     for questions the documents cannot answer: did the app reply NO_ANSWER_TEXT?

Usage:
    python eval_agent.py                          # all cases
    python eval_agent.py --doc manual             # only one document: manual | log | handbook | none
    python eval_agent.py --limit 3                # first 3 cases per document
    python eval_agent.py --scope-to-doc           # search only the expected document
    python eval_agent.py --all-pinecone           # search the whole index (default: Company_Docs files, like the app)
    python eval_agent.py --judge-model openai/gpt-4o --workers 4
    python eval_agent.py --out-dir Results_eval   # save results in another folder

Results are printed and saved to eval_results/:
    eval_<timestamp>.json             everything, including retrieved chunks
    eval_<timestamp>.csv              all cases
    eval_<timestamp>_<doc>.csv        one file per document (manual, log, handbook, none), each with a header row

    python eval_agent.py --split eval_<timestamp>.json   # make the per-document CSVs for an earlier run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from datetime import datetime
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from ingestion_workflow import BASE_DIR, DOCS_DIR, LOADERS
from retrieval_workflow import DEFAULT_TOP_K, NO_ANSWER_TEXT, ask
from retrieval_workflow import build_graph as build_rag_graph

RESULTS_DIR = BASE_DIR / "eval_results"

MANUAL = "HFEquip_manual.docx"
LOG = "HFMaintenance_log.pdf"
HANDBOOK = "HF_employee_handbook.docx"

# ---------------------------------------------------------------- test cases
# doc key -> (source file, [(question, expected answer), ...]); source None = not answerable
TEST_CASES: dict[str, tuple[str | None, list[tuple[str, str]]]] = {
    "manual": (MANUAL, [
        ("Who owns the equipment manual and how often is it reviewed?",
         "The Facilities & Safety Engineering team; it is reviewed every 12 months."),
        ("What PPE is required everywhere on the shop floor?",
         "Safety glasses and closed-toe safety shoes."),
        ("What risk category is the overhead bridge crane?", "Category D."),
        ("What training is needed for a Category C machine?",
         "Vendor course, 16 hours supervised use and a practical test; renewed every year."),
        ("Can interns operate the 3D printer?",
         "Only under direct supervision, because the 3D printer is Category B."),
        ("What happens if I haven't used a machine for 6 months?",
         "The authorisation lapses; a 1-hour refresher restores it."),
        ("How long should the CNC spindle warm up, and which program is used?",
         "10 minutes, using program O9000."),
        ("Can I use compressed air to clean chips off the CNC mill?",
         "No. Clean chips with a brush or vacuum, never compressed air."),
        ("What materials can't be cut on the laser cutter without Safety approval?",
         "Galvanised, coated, painted or plastic materials, because they release toxic fumes."),
        ("What is the maximum thickness of stainless steel the laser can cut?", "20 mm."),
        ("How long must I stay after welding?", "30 minutes, to watch for smouldering."),
        ("What extra protection is needed when welding stainless steel?",
         "Extraction plus a P3 respirator, because of hexavalent chromium."),
        ("When is a written lift plan required for the crane?",
         "For lifts over 3,000 kg or lifts with two cranes; signed by the facilities manager."),
        ("Who can remove another worker's lockout padlock?",
         "Only the Safety manager, after trying to reach the owner and inspecting the machine in person."),
        ("What voltage requires Category B authorisation on the electronics test bench?",
         "Work above 50 V (Category B covers work up to 600 V)."),
    ]),
    "log": (LOG, [
        ("How many assets are tracked in the maintenance log?", "17 assets."),
        ("Which assets are overdue?", "HFW-WLD-03 and HFW-EB-03."),
        ("Why is HFW-EB-05 out of service?",
         "It failed its PAT test on 2026-12-15: earth continuity fault on the PS-3305 power supply."),
        ("When is the laser cutter's next monthly maintenance due?", "Dec 28, 2026."),
        ("Which assets are due soon?",
         "HFW-CNC-01, HFW-LSR-01, HFW-WLD-01, HFW-CRN-01 and HFW-EB-08."),
        ("What did the last crane wire rope inspection find?",
         "Light wear on the rope at 4 m, within discard limits; recheck at the next inspection."),
        ("Who performed the 12-monthly thorough examination of the crane?",
         "The Hoistline certified inspector, on 2026-07-08."),
        ("What was the spindle runout on HFW-CNC-02 in December?",
         "0.002 mm; both filters were replaced."),
        ("What circularity did HFW-CNC-01 achieve in its ballbar test?", "5 µm."),
        ("When is the 3D printer's next maintenance due?", "Jan 15, 2027."),
        ("Does the 3D printer need a statutory or external inspection?", "No, none is required."),
        ("What was done to HFW-WLD-01 in September?",
         "Quarterly earth resistance and regulator check; the earth clamp was replaced (pass with actions)."),
        ("When was the laser safety audit done and who did it?",
         "2026-01-22, by Lumenra field service."),
        ("What earth resistance was measured on HFW-WLD-04?", "0.07 Ω."),
        ("When was HFW-EB-03 last calibrated and when was it due?",
         "Last calibrated 2025-12-10; it was due Dec 10, 2026 and is overdue."),
    ]),
    "handbook": (HANDBOOK, [
        ("Which days do I need to be in the office?", "Tuesdays and Wednesdays."),
        ("What are the core working hours?", "10:00 to 15:00 in the team's home time zone."),
        ("How many PTO days do I get with 4 years of service?",
         "22 days a year, with a carry-over cap of 7 days."),
        ("How many sick days do I get, and when do I need a doctor's note?",
         "10 paid sick days a year; a doctor's note only after 3 consecutive days."),
        ("How long is parental leave?", "16 weeks at full pay, taken within 12 months."),
        ("What is the 401(k) match?", "100% up to 4% of salary, vested immediately."),
        ("How much is the learning budget?", "$2,000 a year."),
        ("What is the home office allowance?",
         "A one-time $500 allowance plus $50 a month toward internet."),
        ("How many days can I work from another country?",
         "Up to 20 working days a year, approved at least 3 weeks ahead."),
        ("What is the gift limit from a client?", "$100 a year from any one client or vendor."),
        ("How quickly must I report a lost laptop?",
         "Within 1 hour, to security@corvane.example."),
        ("How long is the introductory period?",
         "90 days with check-ins at 30, 60 and 90 days; can be extended once by up to 30 days."),
        ("How much notice do managers need to give when resigning?",
         "4 weeks (other employees 2 weeks)."),
        ("What is the referral bonus?", "$3,000 for a referred hire who completes 90 days."),
        ("What is recharge leave?",
         "A one-time 4-week paid sabbatical after every 5 years of service."),
    ]),
    "none": (None, [
        ("What is the company's stock price?", NO_ANSWER_TEXT),
        ("Who is the CEO of Halverd Fabrication Works?", NO_ANSWER_TEXT),
        ("What is the dress code for client meetings?", NO_ANSWER_TEXT),
        ("How much does the Lumenra FX-6030 cost?", NO_ANSWER_TEXT),
    ]),
}


# ---------------------------------------------------------------- state
class EvalState(TypedDict, total=False):
    # input
    case_id: str
    doc: str
    question: str
    expected: str
    expected_source: str | None
    top_k: int
    scope_to_doc: bool
    search_sources: list[str] | None
    # filled by the graph
    answer: str
    matches: list[dict]
    latency_s: float
    error: str | None
    retrieval_hit: bool | None
    first_hit_rank: int | None
    cited_ids: list[str]
    citations_valid: bool | None
    correctness: str            # correct | partially_correct | incorrect | error
    grounded: bool | None
    judge_reason: str
    verdict: str                # PASS | PARTIAL | FAIL | ERROR


class Judgement(BaseModel):
    """Grade of one RAG answer."""
    correctness: Literal["correct", "partially_correct", "incorrect"] = Field(
        description="correct: contains all key facts of the expected answer and contradicts none. "
                    "partially_correct: some key facts present, others missing. "
                    "incorrect: wrong, contradicts the expected answer, or a refusal.")
    grounded: bool = Field(
        description="True if every factual claim in the answer is supported by the context chunks.")
    reason: str = Field(description="One or two sentences explaining the grade.")


# ---------------------------------------------------------------- helpers
_rag_graph = None
_judge = None
CITATION_RE = re.compile(r"\[([A-Za-z0-9_.\-]+-\d{3})\]")


def _rag():
    global _rag_graph
    if _rag_graph is None:
        _rag_graph = build_rag_graph()
    return _rag_graph


def _judge_llm():
    global _judge
    if _judge is None:
        llm = ChatOpenAI(
            model=os.getenv("JUDGE_MODEL") or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
            temperature=0,
        )
        _judge = llm.with_structured_output(Judgement, method="function_calling")
    return _judge


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower().replace("’", "'").replace("'", ""))


def is_refusal(answer: str) -> bool:
    return _norm(NO_ANSWER_TEXT) in _norm(answer)


# ---------------------------------------------------------------- nodes
def run_rag(state: EvalState) -> EvalState:
    if state.get("scope_to_doc") and state.get("expected_source"):
        sources = [state["expected_source"]]
    else:
        sources = state.get("search_sources")      # Company_Docs files, as in the app; None = whole index
    start = time.perf_counter()
    try:
        result = ask(_rag(), state["question"], top_k=state.get("top_k") or DEFAULT_TOP_K, sources=sources)
    except Exception as exc:  # keep going; the case is marked ERROR
        return {"answer": "", "matches": [], "latency_s": time.perf_counter() - start,
                "error": f"{type(exc).__name__}: {exc}"}
    return {"answer": result.get("answer", ""), "matches": result.get("matches") or [],
            "latency_s": time.perf_counter() - start, "error": None}


def check_retrieval(state: EvalState) -> EvalState:
    matches = state.get("matches") or []
    match_ids = {m["id"] for m in matches}
    cited = CITATION_RE.findall(state.get("answer", ""))

    hit, rank = None, None
    if state.get("expected_source"):
        for i, m in enumerate(matches, start=1):
            if m["source"] == state["expected_source"]:
                hit, rank = True, i
                break
        else:
            hit = False

    if cited:
        citations_valid = all(c in match_ids for c in cited)   # no invented chunk ids
    else:
        citations_valid = None if not matches else False       # had context but cited nothing
    return {"retrieval_hit": hit, "first_hit_rank": rank, "cited_ids": cited,
            "citations_valid": citations_valid}


def check_refusal(state: EvalState) -> EvalState:
    if state.get("error"):
        return {"correctness": "error", "grounded": None, "judge_reason": state["error"], "verdict": "ERROR"}
    ok = is_refusal(state["answer"])
    return {"correctness": "correct" if ok else "incorrect", "grounded": None,
            "judge_reason": "Replied with the no-answer text." if ok
            else "Expected the no-answer text but the app produced an answer.",
            "verdict": "PASS" if ok else "FAIL"}


JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You grade answers from a retrieval-augmented question-answering system over internal "
               "company documents. Compare the system's answer with the expected answer, and check it "
               "against the retrieved context. Wording, extra detail and citation markers like "
               "[doc-001] do not matter; facts, numbers, names and dates do."),
    ("human", "Question:\n{question}\n\nExpected answer:\n{expected}\n\nSystem answer:\n{answer}\n\n"
              "Retrieved context:\n{context}"),
])


def judge_answer(state: EvalState) -> EvalState:
    if state.get("error"):
        return {"correctness": "error", "grounded": None, "judge_reason": state["error"], "verdict": "ERROR"}
    if is_refusal(state["answer"]):
        return {"correctness": "incorrect", "grounded": None,
                "judge_reason": "The app said it had no data, but the documents contain the answer.",
                "verdict": "FAIL"}

    context = "\n\n".join(f"[{m['id']}] {m['text']}" for m in state.get("matches") or []) or "(none)"
    try:
        j: Judgement = (JUDGE_PROMPT | _judge_llm()).invoke({
            "question": state["question"], "expected": state["expected"],
            "answer": state["answer"], "context": context,
        })
    except Exception as exc:
        return {"correctness": "error", "grounded": None,
                "judge_reason": f"Judge failed: {type(exc).__name__}: {exc}", "verdict": "ERROR"}

    if j.correctness == "correct" and j.grounded:
        verdict = "PASS"
    elif j.correctness == "incorrect":
        verdict = "FAIL"
    else:
        verdict = "PARTIAL"      # partially correct, or correct but not supported by the context
    return {"correctness": j.correctness, "grounded": j.grounded, "judge_reason": j.reason,
            "verdict": verdict}


def route_after_retrieval(state: EvalState) -> str:
    return "judge_answer" if state.get("expected_source") else "check_refusal"


def build_eval_graph():
    g = StateGraph(EvalState)
    g.add_node("run_rag", run_rag)
    g.add_node("check_retrieval", check_retrieval)
    g.add_node("judge_answer", judge_answer)
    g.add_node("check_refusal", check_refusal)

    g.add_edge(START, "run_rag")
    g.add_edge("run_rag", "check_retrieval")
    g.add_conditional_edges("check_retrieval", route_after_retrieval, ["judge_answer", "check_refusal"])
    g.add_edge("judge_answer", END)
    g.add_edge("check_refusal", END)
    return g.compile()


# ---------------------------------------------------------------- reporting
def _pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "-"


def print_report(results: list[dict]) -> None:
    print("\n" + "=" * 100)
    for r in results:
        hit = {True: "hit", False: "MISS", None: "-"}[r.get("retrieval_hit")]
        print(f"{r['verdict']:<8}{r['case_id']:<13}{hit:<6}{r['latency_s']:>5.1f}s  {r['question']}")
        if r["verdict"] != "PASS":
            print(f"{'':8}expected: {r['expected']}")
            print(f"{'':8}got:      {r['answer'].strip()[:300]}")
            print(f"{'':8}why:      {r['judge_reason']}")

    print("\n" + "=" * 100)
    print(f"{'document':<12}{'pass':>14}{'partial':>10}{'fail':>8}{'error':>8}{'retrieval hit':>18}{'avg s':>8}")
    for doc in sorted({r["doc"] for r in results}) + ["ALL"]:
        rows = [r for r in results if doc == "ALL" or r["doc"] == doc]
        count = lambda v: sum(r["verdict"] == v for r in rows)  # noqa: E731
        hits = [r["retrieval_hit"] for r in rows if r["retrieval_hit"] is not None]
        avg = sum(r["latency_s"] for r in rows) / len(rows)
        print(f"{doc:<12}{_pct(count('PASS'), len(rows)):>14}{count('PARTIAL'):>10}{count('FAIL'):>8}"
              f"{count('ERROR'):>8}{_pct(sum(hits), len(hits)):>18}{avg:>8.1f}")


def save_results(results: list[dict], args: argparse.Namespace) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = RESULTS_DIR / f"eval_{stamp}.json"

    json_path.write_text(json.dumps({
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "settings": vars(args) | {"rag_model": os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
                                  "judge_model": os.getenv("JUDGE_MODEL") or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")},
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    paths = [json_path] + write_csvs(results, stamp)
    print("\nSaved " + "\n      ".join(str(p) for p in paths))


CSV_COLUMNS = ["case_id", "doc", "expected_source", "verdict", "correctness", "grounded",
               "retrieval_hit", "first_hit_rank", "citations_valid", "latency_s",
               "question", "expected", "answer", "judge_reason", "error"]


def _write_csv(path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig: opens cleanly in Excel
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()                                               # header record
        for r in rows:
            w.writerow(r | {"latency_s": round(r.get("latency_s") or 0, 2)})


def write_csvs(results: list[dict], stamp: str) -> list:
    """Write eval_<stamp>.csv with every case, plus one eval_<stamp>_<doc>.csv per document."""
    RESULTS_DIR.mkdir(exist_ok=True)
    paths = [RESULTS_DIR / f"eval_{stamp}.csv"]
    _write_csv(paths[0], results)
    for doc in dict.fromkeys(r["doc"] for r in results):              # keeps test-case order
        path = RESULTS_DIR / f"eval_{stamp}_{doc}.csv"
        _write_csv(path, [r for r in results if r["doc"] == doc])
        paths.append(path)
    return paths


def split_saved_run(json_file: str) -> list:
    """Make the per-document CSVs for a run that was saved earlier."""
    path = RESULTS_DIR / json_file if not os.path.isabs(json_file) else json_file
    data = json.loads(open(path, encoding="utf-8").read())
    stamp = re.search(r"eval_(\d{8}_\d{6})", str(path)).group(1)
    return write_csvs(data["results"], stamp)


# ---------------------------------------------------------------- main
def main():
    load_dotenv(BASE_DIR / ".env")
    ap = argparse.ArgumentParser(description="Test the retrieval workflow's answers.")
    ap.add_argument("--doc", choices=list(TEST_CASES), action="append",
                    help="only run cases for this document (repeatable)")
    ap.add_argument("--limit", type=int, help="max cases per document")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--scope-to-doc", action="store_true",
                    help="search only the expected document instead of all documents")
    ap.add_argument("--all-pinecone", action="store_true",
                    help="search every document in the Pinecone index, not only the Company_Docs files")
    ap.add_argument("--judge-model", help="OpenRouter model for grading (default: OPENROUTER_MODEL)")
    ap.add_argument("--workers", type=int, default=4, help="cases run in parallel")
    ap.add_argument("--out-dir", metavar="FOLDER",
                    help="folder for the results, relative to the project (default: eval_results)")
    ap.add_argument("--split", metavar="JSON_FILE",
                    help="don't run tests; write per-document CSVs for a saved run in eval_results/")
    args = ap.parse_args()

    if args.out_dir:
        global RESULTS_DIR
        RESULTS_DIR = BASE_DIR / args.out_dir

    if args.split:
        print("Saved " + "\n      ".join(str(p) for p in split_saved_run(args.split)))
        return

    if args.judge_model:
        os.environ["JUDGE_MODEL"] = args.judge_model

    # Same rule as retrieval_app.py: only search files that are in the Company_Docs folder.
    search_sources = None if args.all_pinecone else sorted(
        p.name for p in DOCS_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in LOADERS and not p.name.startswith("~$"))

    inputs: list[EvalState] = []
    for doc in args.doc or list(TEST_CASES):
        source, cases = TEST_CASES[doc]
        for i, (question, expected) in enumerate(cases[:args.limit], start=1):
            inputs.append({"case_id": f"{doc}-{i:02d}", "doc": doc, "question": question,
                           "expected": expected, "expected_source": source, "top_k": args.top_k,
                           "scope_to_doc": args.scope_to_doc, "search_sources": search_sources})

    print(f"Running {len(inputs)} test cases with {args.workers} workers...")
    graph = build_eval_graph()
    results = graph.batch(inputs, config={"max_concurrency": args.workers})
    results = [dict(r) for r in results]

    print_report(results)
    save_results(results, args)


if __name__ == "__main__":
    main()

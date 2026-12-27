"""The orchestrator: runs the four agents and passes results from one to the next.

START -> discovery -> choose_companies -> news (one per company) and matrix
      -> strategy and score, in parallel -> END

discovery         Agent 1. Skipped if its results are passed in from an earlier run.
choose_companies  Takes Agent 1's list and keeps the selected company and the ones
                  ranked above it (or just below it, if it is at the top).
news, matrix      Agents 2 and 3, in parallel. Skipped if they weren't asked for.
strategy          Agent 4. Gets the results of Agents 1, 2 and 3.
score             Agent 3's last step. Nothing else needs the scores, so nothing waits.
"""

import operator
from threading import Event
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import stopping
from .discovery_agent import discovery_agent
from .matrix_agent import matrix_agent, score_matrix
from .news_agent import news_agent
from .strategy_agent import strategy_agent

Task = Literal["discovery", "news", "matrix", "strategy"]
MAX_COMPANIES = 10  # Agents 2 and 3 each make a model call for every company.
MAX_PARALLEL = MAX_COMPANIES + 1  # All the companies' news, and the matrix, at once.
COMPANIES_BELOW = 3  # Compared with the selected company if none rank above it.


class OrchestratorState(TypedDict, total=False):
    tasks: list[Task]
    industry: str
    region: str
    count: int
    selected: str
    # Results
    companies: list[str]
    ranking: dict
    chosen: list[str]
    news: Annotated[dict[str, dict], operator.or_]
    matrix: dict
    details: dict
    charts: list[dict]
    scores: list[dict]
    strategy: dict
    news_impact: dict[str, list[dict | None]]
    errors: Annotated[list[str], operator.add]


def choose_first(state: OrchestratorState) -> str:
    if "discovery" in state["tasks"] or not state.get("companies"):
        return "discovery"
    return "choose_companies"


def run_discovery(state: OrchestratorState) -> dict:
    result = discovery_agent.invoke(
        {key: state[key] for key in ("industry", "region", "count")}
    )
    return {
        "companies": result["companies"],
        "ranking": result["ranking"],
        "errors": result.get("errors", []),
    }


def get_companies_above(selected: str, companies: list[str], ranking: dict) -> list[str]:
    """The ranked companies above the selected one. Agent 1's list is in rank order."""
    if selected not in companies:
        return []
    return [
        name for name in companies[: companies.index(selected)] if name in ranking["ranks"]
    ]


def choose_companies(state: OrchestratorState) -> dict:
    companies = state.get("companies", [])
    selected = state.get("selected")
    if not selected:
        return {"chosen": companies[:MAX_COMPANIES]}
    above = get_companies_above(selected, companies, state["ranking"])
    if above:
        return {"chosen": [*above[: MAX_COMPANIES - 1], selected]}
    others = [name for name in companies if name != selected]
    return {"chosen": [selected, *others[:COMPANIES_BELOW]]}


def assign_agents(state: OrchestratorState) -> list[Send] | str:
    industry = state["industry"]
    sends = []
    if "news" in state["tasks"]:
        for company in state["chosen"]:
            sends.append(Send("news", {"company": company, "industry": industry}))
    if "matrix" in state["tasks"] and state["chosen"]:
        sends.append(
            Send(
                "matrix",
                {
                    "companies": state["chosen"],
                    "industry": industry,
                    "region": state["region"],
                    "ranking": state["ranking"],
                },
            )
        )
    return sends or END


def run_news(request: dict) -> dict:
    company = request["company"]
    try:
        result = news_agent.invoke(request)
    except Exception as error:
        # One failed company should not lose the other results.
        return {"errors": [f"News about {company} failed: {error!r}"]}
    return {"news": {company: result["news"]}}


def run_matrix(request: dict) -> dict:
    result = matrix_agent.invoke(request, {"max_concurrency": MAX_PARALLEL})
    return {
        "matrix": result["matrix"],
        "details": result["details"],
        "charts": result["charts"],
        "errors": result.get("errors", []),
    }


def choose_next(state: OrchestratorState) -> list[str] | str:
    if not state.get("selected"):
        return END
    # Without any findings there is nothing to base advice on.
    has_findings = state.get("matrix") or state.get("news")
    steps = []
    if "strategy" in state["tasks"] and has_findings:
        steps.append("strategy")
    if state.get("matrix"):
        steps.append("score")
    return steps or END


def run_scoring(state: OrchestratorState) -> dict:
    return score_matrix(state["matrix"], state["details"], state["selected"])


def run_strategy(state: OrchestratorState) -> dict:
    result = strategy_agent.invoke(
        {
            "selected": state["selected"],
            "companies": state["chosen"],
            "industry": state["industry"],
            "region": state["region"],
            "ranking": state["ranking"],
            "matrix": state.get("matrix", {}),
            "news": state.get("news", {}),
        }
    )
    return {
        "strategy": result.get("strategy", {}),
        "news_impact": result.get("news_impact", {}),
        "errors": result.get("errors", []),
    }


def build_graph():
    graph = StateGraph(OrchestratorState)
    graph.add_node("discovery", run_discovery)
    graph.add_node("choose_companies", choose_companies)
    graph.add_node("news", run_news)
    graph.add_node("matrix", run_matrix)
    graph.add_node("strategy", run_strategy)
    graph.add_node("score", run_scoring)

    graph.add_conditional_edges(START, choose_first, ["discovery", "choose_companies"])
    graph.add_edge("discovery", "choose_companies")
    graph.add_conditional_edges("choose_companies", assign_agents, ["news", "matrix", END])
    # News and matrix run in the same step, so the next step waits for both.
    graph.add_conditional_edges("news", choose_next, ["strategy", "score", END])
    graph.add_conditional_edges("matrix", choose_next, ["strategy", "score", END])
    graph.add_edge("strategy", END)
    graph.add_edge("score", END)
    return graph.compile(name="Orchestrator")


orchestrator = build_graph()


def run(tasks: list[Task], stop: Event | None = None, **inputs) -> dict:
    """Run the requested agents and return the final state, including any errors.

    Setting the stop event from another thread ends the run early.
    """
    token = stopping.stop_event.set(stop)
    try:
        result = orchestrator.invoke(
            {"tasks": tasks, **inputs}, {"max_concurrency": MAX_PARALLEL}
        )
    finally:
        stopping.stop_event.reset(token)
    empty = {
        "errors": [],
        "news": {},
        "matrix": {},
        "details": {},
        "charts": [],
        "scores": [],
        "strategy": {},
        "news_impact": {},
    }
    return {**empty, **result}

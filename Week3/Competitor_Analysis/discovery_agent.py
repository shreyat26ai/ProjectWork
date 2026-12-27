"""Agent 1, Discovery: finds an industry's top companies.

rank_companies -> (fill_gaps, if places are left) -> END
"""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from . import exa_tools


class DiscoveryState(TypedDict, total=False):
    industry: str
    region: str
    count: int
    companies: list[str]
    ranking: dict
    errors: Annotated[list[str], operator.add]


def rank_companies(state: DiscoveryState) -> dict:
    try:
        ranking = exa_tools.rank_industry(
            state["industry"], state["region"], state["count"]
        )
    except Exception as error:
        # Unranked companies are still useful, so carry on without ranks.
        return {
            "ranking": {"ranks": {}, "basis": "", "unit": ""},
            "companies": [],
            "errors": [f"Ranking failed: {error!r}"],
        }
    return {"ranking": ranking, "companies": list(ranking["ranks"])[: state["count"]]}


def needs_more(state: DiscoveryState) -> str:
    return "fill_gaps" if len(state["companies"]) < state["count"] else END


def fill_gaps(state: DiscoveryState) -> dict:
    """Fill the remaining places with companies that have no known rank."""
    companies, count = state["companies"], state["count"]
    wanted = min(count + len(companies), exa_tools.MAX_SEARCH_RESULTS)
    try:
        found = exa_tools.find_companies(state["industry"], state["region"], wanted)
    except Exception as error:
        return {"errors": [f"Company search failed: {error!r}"]}
    extras = [
        name
        for name in found
        if not any(exa_tools.is_variant(name, known) for known in companies)
    ]
    return {"companies": (companies + extras)[:count]}


def build_graph():
    graph = StateGraph(DiscoveryState)
    graph.add_node("rank_companies", rank_companies)
    graph.add_node("fill_gaps", fill_gaps)

    graph.add_edge(START, "rank_companies")
    graph.add_conditional_edges("rank_companies", needs_more, ["fill_gaps", END])
    graph.add_edge("fill_gaps", END)
    return graph.compile(name="Discovery_Agent")


discovery_agent = build_graph()

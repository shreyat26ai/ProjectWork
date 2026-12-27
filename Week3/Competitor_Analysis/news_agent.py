"""Agent 2, Market News: recent market news about one company.

search_news -> (write_brief, if anything was found) -> END
"""

from datetime import date
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from . import exa_tools, llm

NEWS_DAYS = 90


class NewsItem(BaseModel):
    headline: str = Field(description="A short, factual headline.")
    summary: str = Field(description="One or two sentences on what happened.")
    market_impact: str = Field(
        description="One sentence on why it matters for the company or its market."
    )
    source_number: int = Field(description="The extract this comes from.")


class NewsBrief(BaseModel):
    overview: str = Field(description="Two sentences summing up the recent news.")
    items: list[NewsItem] = Field(
        description="Up to six separate stories, most important first. Skip extracts "
        "that are not about this company, and do not repeat a story."
    )


class NewsState(TypedDict, total=False):
    company: str
    industry: str
    sources: list[dict]
    news: dict


def search_news(state: NewsState) -> dict:
    sources = exa_tools.search_news(state["company"], state["industry"], NEWS_DAYS)
    return {"sources": sources, "news": {"overview": "", "items": []}}


def has_sources(state: NewsState) -> str:
    return "write_brief" if state["sources"] else END


def write_brief(state: NewsState) -> dict:
    sources = state["sources"]
    request = (
        f"Today is {date.today().isoformat()}.\nCompany: {state['company']}\n"
        f"Industry: {state['industry']}"
    )
    brief = llm.ask(
        "You are a market news analyst writing for a business reader. Report recent "
        "market news about one company: results, deals, products, strategy, leadership, "
        "regulation and share price. Leave out rumours and allegations about people's "
        "private lives.",
        request,
        sources,
        NewsBrief,
        llm.READING,
    )
    items = []
    for item in brief.items:
        if 1 <= item.source_number <= len(sources):
            # Take the date and link from the page itself, not from the model.
            source = sources[item.source_number - 1]
            items.append(
                {
                    "headline": item.headline,
                    "summary": item.summary,
                    "market_impact": item.market_impact,
                    "published": source["published"],
                    "url": source["url"],
                }
            )
    return {"news": {"overview": brief.overview if items else "", "items": items}}


def build_graph():
    graph = StateGraph(NewsState)
    graph.add_node("search_news", search_news)
    graph.add_node("write_brief", write_brief)

    graph.add_edge(START, "search_news")
    graph.add_conditional_edges("search_news", has_sources, ["write_brief", END])
    graph.add_edge("write_brief", END)
    return graph.compile(name="Market_News_Agent")


news_agent = build_graph()

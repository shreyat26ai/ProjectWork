"""Agent 4, Strategy: advises the selected company, using Agent 2 and 3's results.

gather_evidence -> write_strategy and assess_news, in parallel -> END
"""

import operator
from datetime import date
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from . import llm


class Strategy(BaseModel):
    action: str = Field(description="What to do, in one short sentence.")
    reason: str = Field(
        description="One or two sentences on why, compared with named competitors."
    )


class Improvement(BaseModel):
    area: str = Field(description="Two to four words, e.g. 'Online sales'.")
    gap: str = Field(description="One sentence on where the company falls short.")
    competitor_doing_better: str = Field(
        description="The competitor to learn from and what it does, in one sentence."
    )
    next_step: str = Field(description="One concrete step to close the gap.")


class NewsImpact(BaseModel):
    source_number: int = Field(description="The extract holding the news story.")
    effect: Literal["Positive", "Negative", "No impact"] = Field(
        description="The effect on the selected company, even for a competitor's news. "
        "If it cuts both ways, choose the stronger side. 'No impact' if there is no clear "
        "way it would affect the selected company."
    )
    reason: str = Field(
        description="One sentence, under 30 words, on why, for the selected company."
    )


class NewsReview(BaseModel):
    impacts: list[NewsImpact] = Field(description="One entry for every story to assess.")


class Direction(BaseModel):
    position: str = Field(
        description="Two or three sentences on where the company stands against its "
        "competitors."
    )
    strategies: list[Strategy] = Field(
        description="Three or four, most important first."
    )


class Improvements(BaseModel):
    improvements: list[Improvement] = Field(
        description="Three or four, biggest gap first."
    )


NEWS_PARTS = 3  # Requests that share the news stories.


class StrategyState(TypedDict, total=False):
    selected: str
    companies: list[str]
    industry: str
    region: str
    ranking: dict
    matrix: dict[str, dict[str, str]]
    news: dict[str, dict]
    evidence: list[dict]
    strategy: dict
    news_impact: dict[str, list[dict | None]]  # For each company, one per story.
    errors: Annotated[list[str], operator.add]


def gather_evidence(state: StrategyState) -> dict:
    """Turn the other agents' results into one numbered list."""
    evidence = []
    for company in state["companies"]:
        rank = state["ranking"]["ranks"].get(company)
        lines = [f"Rank: #{rank['rank']} {rank['value']}" if rank else "Rank: unknown"]
        cells = state["matrix"].get(company, {})
        lines += [f"{label}: {text}" for label, text in cells.items()]
        evidence.append(
            {
                "kind": "profile",
                "title": f"Profile of {company}",
                "published": "",
                "text": "\n".join(lines),
            }
        )
    for company in state["companies"]:
        for item in state["news"].get(company, {}).get("items", []):
            evidence.append(
                {
                    "kind": "news",
                    "company": company,
                    "title": f"News about {company}: {item['headline']}",
                    "published": item["published"],
                    "text": item["summary"],
                }
            )
    return {"evidence": evidence}


def describe_task(state: StrategyState) -> str:
    selected = state["selected"]
    competitors = [name for name in state["companies"] if name != selected]
    return (
        f"Today is {date.today().isoformat()}.\nSelected company: {selected}\n"
        f"Competitors: {', '.join(competitors) or 'none given'}\n"
        f"Industry: {state['industry']}\nRegion: {state['region']}\n"
        f"Ranked by: {state['ranking']['basis'] or 'no ranking found'}"
    )


def write_strategy(state: StrategyState) -> dict:
    def ask(schema: type[BaseModel]) -> BaseModel:
        return llm.ask(
            "You are a strategy adviser to the selected company's leadership. Compare it "
            "with its competitors and advise it. The advice is your judgement, but base "
            "every point on the extracts and name the competitor or figure behind it. "
            "Treat 'Not found' as missing information, not as a weakness.",
            describe_task(state),
            state["evidence"],
            schema,
        )

    halves, errors = llm.try_together(ask, [Direction, Improvements], "Strategy")
    if errors:
        return {"errors": errors[:1]}
    return {"strategy": halves[0].model_dump() | halves[1].model_dump()}


def assess_news(state: StrategyState) -> dict:
    """Decide what each news story means for the selected company."""
    stories = {
        number: source["company"]
        for number, source in enumerate(state["evidence"], start=1)
        if source["kind"] == "news"
    }
    if not stories:
        return {}

    def review(numbers: list[int]) -> NewsReview:
        return llm.ask(
            "You are a market analyst. Decide how each news story, about the selected "
            "company itself or a competitor, affects the selected company. The effect is "
            "your judgement, but base it on the extracts. Don't stretch: routine news "
            "often has no impact.",
            f"{describe_task(state)}\n"
            f"Stories to assess, by extract number: {', '.join(map(str, numbers))}",
            state["evidence"],
            NewsReview,
        )

    parts = llm.split(list(stories), NEWS_PARTS)
    reviews, errors = llm.try_together(review, parts, "News impact")
    if not reviews:
        return {"errors": errors}
    found = {item.source_number: item for answer in reviews for item in answer.impacts}
    news_impact = {}
    for number, company in stories.items():
        item = found.get(number)
        news_impact.setdefault(company, []).append(
            {"effect": item.effect, "reason": item.reason} if item else None
        )
    return {"news_impact": news_impact, "errors": errors}


def build_graph():
    graph = StateGraph(StrategyState)
    graph.add_node("gather_evidence", gather_evidence)
    graph.add_node("write_strategy", write_strategy)
    graph.add_node("assess_news", assess_news)

    graph.add_edge(START, "gather_evidence")
    graph.add_edge("gather_evidence", "write_strategy")
    graph.add_edge("gather_evidence", "assess_news")
    graph.add_edge("write_strategy", END)
    graph.add_edge("assess_news", END)
    return graph.compile(name="Strategy_Agent")


strategy_agent = build_graph()

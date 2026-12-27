"""Agent 3, Matrix: compares the companies the orchestrator passes on from Agent 1.

profile_company (one per company, in parallel) -> build_matrix -> build_charts -> END

The orchestrator calls score_matrix separately, at the same time as Agent 4.
"""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from . import details, exa_tools, llm

NOT_FOUND = "Not found"
SCORING_PARTS = 5  # Requests that share the scoring, one or two components each.


class CompanyProfile(BaseModel):
    """One company's cells in the matrix. Each is one short phrase, under 20 words."""

    pricing_strategies: str = Field(description="Price level, typical prices, discounts.")
    marketing_tactics: str = Field(description="Campaigns, sponsorships, promotions.")
    distribution_channels: str = Field(description="Stores, online, partners, wholesale.")
    customer_feedback: str = Field(
        description="What customers praise and complain about, from reviews or surveys. "
        "The company's claims about itself are not customer feedback."
    )
    target_markets: str = Field(description="Customer groups and segments it serves.")
    financial_performance: str = Field(description="Latest revenue, growth and profit.")
    social_media: str = Field(description="Main platforms, following, style.")
    global_expansion_efforts: str = Field(description="Where and how it is expanding.")
    market_positioning: str = Field(description="How it presents itself against rivals.")


PARAMETERS = {
    field: field.replace("_", " ").capitalize() for field in CompanyProfile.model_fields
}


class Figure(BaseModel):
    value: float | None = Field(description="null if the extracts don't state it.")
    period: str = Field(description="Year or date it refers to. Empty if unknown.")


class KeyFigures(BaseModel):
    """Whole-company figures, exactly as stated in the extracts. Never estimate."""

    revenue_growth: Figure = Field(
        description="Latest full-year revenue growth in percent, as reported."
    )
    operating_margin: Figure = Field(
        description="Latest full-year operating margin in percent."
    )
    locations: Figure = Field(description="Number of stores, branches or outlets.")
    countries: Figure = Field(description="Number of countries it operates in.")
    instagram_followers: Figure = Field(
        description="Followers of its main Instagram account, in millions."
    )


class CompanyAnalysis(BaseModel):
    profile: CompanyProfile
    details: details.CompanyDetails
    figures: KeyFigures


# Chart title and unit for each figure.
CHARTS = {
    "revenue_growth": ("Revenue growth", "%"),
    "operating_margin": ("Operating margin", "%"),
    "locations": ("Stores, branches or outlets", ""),
    "countries": ("Countries of operation", ""),
    "instagram_followers": ("Instagram followers", "million"),
}


class Score(BaseModel):
    company: str
    score: int | None = Field(
        description="1 (weak) to 5 (excellent) against the other companies in the "
        "matrix. null only if the matrix has nothing on it."
    )
    reason: str = Field(description="Why, in under 12 words.")


class Standout(BaseModel):
    competitor: str
    gap: str = Field(
        description="What the selected company lacks next to this competitor, in under "
        "15 words. It must complete the sentence 'The selected company lacks ...', e.g. "
        "'a global campaign on the scale of Breaking4'. State the gap; don't repeat the "
        "competitor's matrix cell."
    )


class ComponentReview(BaseModel):
    component: str = Field(description="The component's name, exactly as given.")
    scores: list[Score] = Field(description="One entry for every company.")
    standouts: list[Standout] = Field(
        description="One entry for every competitor scoring higher than the selected "
        "company. Empty if none do."
    )


class MatrixReview(BaseModel):
    components: list[ComponentReview] = Field(description="One entry per component.")


class MatrixState(TypedDict, total=False):
    companies: list[str]
    industry: str
    region: str
    ranking: dict
    profiles: Annotated[list[tuple[str, dict]], operator.add]
    errors: Annotated[list[str], operator.add]
    matrix: dict[str, dict[str, str]]
    details: dict[str, dict[str, dict[str, str]]]  # Component, company, item: note.
    charts: list[dict]


class ProfileTask(TypedDict):
    company: str
    industry: str
    region: str


def assign_companies(state: MatrixState) -> list[Send]:
    return [
        Send(
            "profile_company",
            ProfileTask(
                company=company, industry=state["industry"], region=state["region"]
            ),
        )
        for company in state["companies"]
    ]


def profile_company(task: ProfileTask) -> dict:
    company = task["company"]
    try:
        sources = exa_tools.research_company(**task)
        if not sources:
            return {"profiles": [(company, {})]}
        analysis = llm.ask(
            "You are a market analyst filling in one company's column of a competitor "
            f"matrix. In the profile, write exactly '{NOT_FOUND}' for a field the extracts "
            "don't cover. In the details, leave out every item they don't cover. Ignore "
            "extracts about other companies.",
            f"Company: {company}\nIndustry: {task['industry']}\nRegion: {task['region']}",
            sources,
            CompanyAnalysis,
            llm.READING,
        )
    except Exception as error:
        # One failed company should not lose the rest of the matrix.
        return {"errors": [f"Profile of {company} failed: {error!r}"]}
    return {"profiles": [(company, analysis.model_dump())]}


def get_cell(profile: dict, field: str) -> str:
    text = profile.get("profile", {}).get(field, "").strip()
    return NOT_FOUND if details.is_missing(text) else text


def build_matrix(state: MatrixState) -> dict:
    profiles = dict(state.get("profiles", []))
    in_order = {name: profiles[name] for name in state["companies"] if name in profiles}
    return {
        "details": {
            label: details.compare(in_order, field) for field, label in PARAMETERS.items()
        },
        "matrix": {
            company: {
                label: get_cell(profile, field)
                for field, label in PARAMETERS.items()
            }
            for company, profile in in_order.items()
        },
    }


def build_charts(state: MatrixState) -> dict:
    """One chart per measure, for every measure known for at least two companies."""
    companies, ranking = state["companies"], state["ranking"]
    # Agent 1's figures all share one measure and unit, so they compare directly.
    size = [
        {"company": name, "value": rank["amount"], "period": ""}
        for name in companies
        if (rank := ranking["ranks"].get(name)) and rank.get("amount") is not None
    ]
    charts = [
        {"title": ranking["basis"], "unit": ranking.get("unit", ""), "rows": size}
    ]
    profiles = dict(state.get("profiles", []))
    for field, (title, unit) in CHARTS.items():
        rows = []
        for name in companies:
            figure = profiles.get(name, {}).get("figures", {}).get(field, {})
            if figure.get("value") is not None:
                rows.append({"company": name, **figure})
        charts.append({"title": title, "unit": unit, "rows": rows})
    return {"charts": [chart for chart in charts if len(chart["rows"]) >= 2]}


def describe(items: dict[str, str]) -> str:
    listed = "; ".join(f"{item}: {note}" if note else item for item, note in items.items())
    return f"(Details: {listed})" if listed else ""


def score_matrix(matrix: dict, found: dict, selected: str) -> dict:
    """Score every component, and find what the selected company lacks."""
    if selected not in matrix or len(matrix) < 2:
        return {"scores": []}
    sources = [
        {
            "title": company,
            "published": "",
            "text": "\n".join(
                f"{label}: {text} {describe(found[label][company])}"
                for label, text in cells.items()
            ),
        }
        for company, cells in matrix.items()
    ]

    def review(labels: list[str]) -> MatrixReview:
        return llm.ask(
            "You are a market analyst comparing companies in a competitor matrix. Judge "
            "each component on its own, by the same standard for every company. The "
            f"scores are your judgement, but base them on the matrix. '{NOT_FOUND}' "
            "means unknown: give it no score, and never call it a weakness. Give every "
            "other cell a score. A detail that isn't listed is unknown too.",
            f"Selected company: {selected}\nComponents: {'; '.join(labels)}",
            sources,
            MatrixReview,
        )

    parts = llm.split(list(PARAMETERS.values()), SCORING_PARTS)
    # The matrix is still useful without scores, or with only some of them.
    answers, errors = llm.try_together(review, parts, "Scoring")
    reviews = {item.component: item for answer in answers for item in answer.components}
    scores = [
        check_review(reviews[label], label, matrix, selected)
        for label in PARAMETERS.values()
        if label in reviews
    ]
    return {"scores": [item for item in scores if item["rows"]], "errors": errors}


def check_review(
    review: ComponentReview, label: str, matrix: dict, selected: str
) -> dict:
    """Keep only scores and standouts that fit the matrix and each other."""
    given = {item.company: item for item in review.scores}
    rows = [
        {
            "company": company,
            "value": min(max(given[company].score, 1), 5),
            "reason": given[company].reason,
        }
        for company, cells in matrix.items()
        if company in given
        and given[company].score is not None
        and cells[label] != NOT_FOUND
    ]
    values = {row["company"]: row["value"] for row in rows}
    reasons = {row["company"]: row["reason"] for row in rows}
    gaps = {item.competitor: item.gap for item in review.standouts}
    # Every competitor that scores higher gets a note, and no one else does.
    standouts = {
        company: gaps.get(company) or f"a match for this: {reasons[company]}"
        for company, value in values.items()
        if selected in values and value > values[selected]
    }
    return {"title": label, "rows": rows, "standouts": standouts}


def build_graph():
    graph = StateGraph(MatrixState)
    graph.add_node("profile_company", profile_company)
    graph.add_node("build_matrix", build_matrix)
    graph.add_node("build_charts", build_charts)

    graph.add_conditional_edges(START, assign_companies, ["profile_company"])
    graph.add_edge("profile_company", "build_matrix")
    graph.add_edge("build_matrix", "build_charts")
    graph.add_edge("build_charts", END)
    return graph.compile(name="Matrix_Agent")


matrix_agent = build_graph()

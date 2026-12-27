"""Web lookups the agents make through Exa."""

import os
import re
import threading
from datetime import date, timedelta
from urllib.parse import urlparse

from exa_py import Exa, ExaTimeoutError
from requests.exceptions import ChunkedEncodingError, ConnectionError
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from . import stopping
from .regions import GLOBAL

MAX_SEARCH_RESULTS = 100  # Exa's limit for one search.
MAX_SOURCE_CHARS = 1500
# Searches take over half a second, so this stays within Exa's 10 requests a second.
search_slots = threading.Semaphore(6)

# Other measures (e.g. a directory's own score) don't make a meaningful rank.
RANK_MEASURES = ["revenue", "market share", "total assets", "number of locations"]

RANKING_SCHEMA = {
    "type": "object",
    "required": ["measure", "basis", "unit", "companies"],
    "properties": {
        "measure": {
            "type": "string",
            "enum": [*RANK_MEASURES, "other"],
            "description": "The single measure used to rank every company.",
        },
        "basis": {
            "type": "string",
            "description": "The measure, region and year, e.g. 'global revenue, 2025'.",
        },
        "unit": {
            "type": "string",
            "description": "One unit shared by every amount, e.g. 'USD billion'.",
        },
        "companies": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "rank", "value", "amount"],
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The company's common name.",
                    },
                    "rank": {
                        "type": ["integer", "null"],
                        "description": "Rank among all companies in the industry and "
                        "region, 1 = largest. null if the sources do not support one.",
                    },
                    "value": {
                        "type": "string",
                        "description": "The figure behind the rank, e.g. "
                        "'$24.8 billion'. Empty if unknown.",
                    },
                    "amount": {
                        "type": ["number", "null"],
                        "description": "The same figure as a number in the shared "
                        "unit, e.g. 24.8. null if unknown.",
                    },
                },
            },
        },
    },
}


def get_client() -> Exa:
    return Exa(api_key=os.environ["EXA_API_KEY"])


def get_place(region: str) -> str:
    return "worldwide" if region == GLOBAL else f"in {region}"


def get_domain(url: str) -> str:
    return (urlparse(url).hostname or "").removeprefix("www.")


def is_variant(name: str, other: str) -> bool:
    """True if one name extends the other, e.g. "BYD" and "BYD North America"."""
    names = (n.strip().lower().replace("&", "and") for n in (name, other))
    short, long = sorted(names, key=len)
    return bool(re.match(rf"{re.escape(short)}(?!\w)", long))


def is_temporary(error: BaseException) -> bool:
    """True for dropped connections, Exa's rate limit and its server errors."""
    if isinstance(error, ExaTimeoutError):
        return False  # The request already waited for minutes.
    if isinstance(error, (ConnectionError, ChunkedEncodingError)):
        return True
    return bool(re.search(r"status code (429|5\d\d)", str(error)))


retry_temporary = retry(
    retry=retry_if_exception(is_temporary),
    stop=stop_after_attempt(4),
    wait=wait_random_exponential(multiplier=1, max=8),
    reraise=True,
)

@retry_temporary
def rank_industry(industry: str, region: str, count: int) -> dict:
    """Get the industry's top companies, all ranked by one shared measure."""
    response = get_client().answer(
        f"List the top {count} {industry} companies {get_place(region)} in rank order, "
        "starting from number 1, by one measure, preferably revenue, otherwise "
        f"{', '.join(RANK_MEASURES[1:])}. Use the same measure for all of them, use the "
        "most recent data, do not skip any rank you have a source for, and do not guess.",
        output_schema=RANKING_SCHEMA,
    )
    answer = response.answer

    ranks = {}
    if answer["measure"] in RANK_MEASURES:
        ranked = [c for c in answer["companies"] if (c.get("rank") or 0) > 0]
        for item in sorted(ranked, key=lambda c: c["rank"]):
            name = item["name"].strip()
            if name.lower() in RANK_MEASURES:
                continue  # Exa sometimes lists the measure itself as a company.
            if name and not any(is_variant(name, other) for other in ranks):
                value = item.get("value") or ""
                # Drop placeholders such as "--" or "N/A".
                has_figure = any(char.isdigit() for char in value)
                ranks[name] = {
                    "rank": item["rank"],
                    "value": value if has_figure else "",
                    "amount": item.get("amount") if has_figure else None,
                }
    return {"ranks": ranks, "basis": answer["basis"], "unit": answer.get("unit") or ""}


@retry_temporary
def find_companies(industry: str, region: str, count: int) -> list[str]:
    """Find companies in the industry, without ranking them."""
    query = f"leading companies in the {industry} industry"
    if region != GLOBAL:
        query += f", operating in {region}"
    response = get_client().search(
        query,
        category="company",
        # Ask for extras, because duplicates are dropped.
        num_results=min(count + 5, MAX_SEARCH_RESULTS),
        contents=False,
    )

    companies = []
    for result in response.results:
        title = result.title or get_domain(result.url)
        match = next(
            (i for i, name in enumerate(companies) if is_variant(title, name)), None
        )
        if match is None:
            companies.append(title)
        else:
            companies[match] = min(companies[match], title, key=len)
    return companies[:count]


@retry_temporary
def search_extracts(query: str, **options) -> list[dict]:
    """Search the web and return a short extract from each page."""
    with search_slots:
        stopping.check()
        response = get_client().search(query, contents={"highlights": True}, **options)
    return [
        {
            "title": result.title or result.url,
            "url": result.url,
            "published": (result.published_date or "")[:10],
            "text": " ... ".join(result.highlights)[:MAX_SOURCE_CHARS],
        }
        for result in response.results
        if result.highlights
    ]


def search_news(company: str, industry: str, days: int) -> list[dict]:
    """Find news about a company from the last few days."""
    return search_extracts(
        f"{company} ({industry}) company news: results, deals, products, strategy, share price",
        category="news",
        num_results=10,
        start_published_date=(date.today() - timedelta(days=days)).isoformat(),
    )


def research_company(company: str, industry: str, region: str) -> list[dict]:
    """Collect extracts covering the parameters in the competitor matrix."""
    subject = f"{company} ({industry}, {get_place(region)})"
    business = search_extracts(
        f"{subject}: latest revenue and profit, target market, market positioning, "
        "global expansion",
        num_results=4,
    )
    customers = search_extracts(
        f"{subject}: pricing, marketing campaigns, distribution channels, "
        "customer reviews",
        num_results=5,
    )
    figures = search_extracts(
        f"{subject} key figures: annual revenue growth, operating margin, number of "
        "stores or branches, number of countries, Instagram followers",
        num_results=4,
    )
    social = search_extracts(
        f"{company} official social media accounts and follower counts: Instagram, "
        "Facebook, TikTok, YouTube, X (Twitter), LinkedIn",
        num_results=4,
    )
    found = business + customers + figures + social
    return list({source["url"]: source for source in found}.values())

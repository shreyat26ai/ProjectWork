"""The breakdown behind each matrix component, e.g. the platforms behind social media.

Every company is checked against the same items, so they can be compared side by side.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field, create_model

# For each component: what to note about an item, and the items to look for.
CHECKLIST = {
    "pricing_strategies": (
        "typical price or offer",
        [
            "Low prices",
            "Mid-range prices",
            "Premium prices",
            "Discounts and sales",
            "Member or loyalty offers",
            "Subscriptions or fees",
        ],
    ),
    "marketing_tactics": (
        "name of the campaign, partner or programme",
        [
            "Advertising campaigns",
            "Sponsorships",
            "Celebrities and influencers",
            "Events",
            "Loyalty programme",
            "Social and digital marketing",
        ],
    ),
    "distribution_channels": (
        "number of outlets or share of sales",
        [
            "Own stores or branches",
            "Website",
            "Mobile app",
            "Franchises",
            "Wholesale or retail partners",
            "Online marketplaces",
        ],
    ),
    "customer_feedback": (
        "'Praised' or 'Criticized' or 'Mixed' by customers, not by the company, then "
        "what about",
        ["Quality", "Value for money", "Customer service", "Delivery", "Ease of use"],
    ),
    "target_markets": (
        "which group exactly",
        [
            "Mass market",
            "Premium buyers",
            "Young people",
            "Families",
            "Professionals and enthusiasts",
            "Businesses",
        ],
    ),
    "financial_performance": (
        "the latest figure with its currency and period",
        ["Revenue", "Revenue growth", "Net profit", "Operating margin"],
    ),
    "social_media": (
        "followers on that platform, e.g. '23M followers'",
        ["Instagram", "Facebook", "TikTok", "YouTube", "X (Twitter)", "LinkedIn"],
    ),
    "global_expansion_efforts": (
        "what it is doing there",
        [
            "North America",
            "Latin America",
            "Europe",
            "Middle East and Africa",
            "India",
            "China",
            "Rest of Asia-Pacific",
        ],
    ),
    "market_positioning": (
        "how it claims or shows this",
        [
            "Low-price leader",
            "Premium brand",
            "Innovation",
            "Quality",
            "Sustainability",
            "Market leader",
        ],
    ),
}


def build_field(name: str, hint: str, items: list[str]) -> tuple:
    entry = create_model(
        f"{name}_entry",
        item=(Literal[tuple(items)], ...),
        note=(
            str,
            Field(
                description=f"Under 8 words: {hint}. If the extracts don't give that, "
                "what they do show about the item. If they show nothing, leave the item "
                "out of the list."
            ),
        ),
    )
    description = "Only the items the extracts show for this company, each once."
    return list[entry], Field(description=description)


CompanyDetails: type[BaseModel] = create_model(
    "CompanyDetails",
    **{name: build_field(name, *entry) for name, entry in CHECKLIST.items()},
)


# What the model writes when it has nothing to say about an item.
MISSING = re.compile(
    r"(not (found|stated|mentioned|specified|given)|unknown|n/a|"
    r"no (details?|information|data|mention|evidence|figures?))\b"
    r"|.*\bextracts?\b.*\b(no|not|don't|doesn't|do not|does not)\b",
    re.IGNORECASE,
)


def is_missing(text: str) -> bool:
    return not text or bool(MISSING.match(text))


def compare(profiles: dict[str, dict], field: str) -> dict[str, dict[str, str]]:
    """The items found for each company, with a note for each item."""
    return {
        company: {
            entry["item"]: entry["note"].strip()
            for entry in profile.get("details", {}).get(field, [])
            if not is_missing(entry["note"].strip())
        }
        for company, profile in profiles.items()
    }

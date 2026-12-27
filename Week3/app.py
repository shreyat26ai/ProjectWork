import os
import re
import sys
import time
from collections import Counter
from html import escape
from itertools import zip_longest
from pathlib import Path
from threading import Event, Thread

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.web import cli as streamlit_cli

import Competitor_Analysis
from Competitor_Analysis import cache
from Competitor_Analysis.industries import INDUSTRIES
from Competitor_Analysis.regions import REGIONS

load_dotenv(Path(__file__).with_name(".env"))

MAX_COMPANIES = 100


def ask_orchestrator(tasks: list[str], **inputs) -> dict:
    """Run agents through the orchestrator. Problems are listed in the result's errors."""
    try:
        result = Competitor_Analysis.run(tasks, **inputs)
    except Exception as error:
        result = {
            "errors": [repr(error)],
            "news": {},
            "matrix": {},
            "details": {},
            "charts": [],
            "scores": [],
            "strategy": {},
            "news_impact": {},
        }
    for error in result["errors"]:
        print(error[:300])
    return result


def find_companies(**inputs) -> dict:
    """Search for companies, or reuse the same search's result. Analyses aren't saved."""
    tasks = ["discovery"]
    saved = cache.load(tasks, inputs)
    if saved:
        return saved
    with st.spinner("Finding and ranking companies..."):
        result = ask_orchestrator(tasks, **inputs)
    # Failed or empty results aren't saved, so asking again retries them.
    if result.get("companies") and not result["errors"]:
        cache.save(tasks, inputs, result)
    return result


def start_analysis(selected: str, search: dict) -> None:
    """Analyze in the background, so the page can still react to the Stop button."""
    job = {"selected": selected, "stop": Event(), "result": None}

    def work() -> None:
        # Agent 1's results go in; the orchestrator passes them on.
        result = ask_orchestrator(
            ["news", "matrix", "strategy"],
            stop=job["stop"],
            companies=search["companies"],
            ranking=search["ranking"],
            selected=selected,
            industry=search["industry"],
            region=search["region"],
        )
        job["result"] = {"chosen": [], **result, "selected": selected}

    Thread(target=work, daemon=True).start()
    st.session_state["job"] = job


def stop_analysis() -> None:
    """Stop the analysis if one is running. Earlier results stay on the page."""
    job = st.session_state.pop("job", None)
    if job:
        job["stop"].set()
        st.session_state["stopped"] = True


def wait_for_analysis(job: dict) -> None:
    pulse = st.empty()
    while job["result"] is None:
        # Streamlit handles clicks, such as Stop, whenever the page is updated.
        pulse.empty()
        time.sleep(0.2)
    st.session_state["analysis"] = job["result"]
    st.session_state.pop("job", None)
    st.rerun()


def has_keys(*names: str) -> bool:
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        st.error(
            f"{' and '.join(missing)} missing. Add to the .env file and restart the app."
        )
    return not missing


def get_details(analysis: dict) -> dict:
    """The details behind each component, or {} if none were found at all."""
    details = analysis.get("details", {})
    found = any(items for companies in details.values() for items in companies.values())
    return details if found else {}


def get_chart_key(label: str) -> str:
    return "chart_" + label.lower().replace(" ", "_")


# Streamlit can't link to another tab, so this opens the tab a linked chart is in.
CHART_LINKS = """<script>
if (!window.chartLinksReady) {
  window.chartLinksReady = true;
  document.addEventListener("click", (event) => {
    const link = event.target.closest?.('a[href*="#chart_"]');
    const chart = link && document.querySelector(".st-key-" + link.hash.slice(1));
    if (!chart) return;
    event.preventDefault();
    const find = (id) => [...document.querySelectorAll(`[data-testid="${id}"]`)];
    const position = find("stTabPanel").findIndex((panel) => panel.contains(chart));
    find("stTab")[position]?.click();
    chart.style.scrollMarginTop = "80px";  // Keeps it clear of Streamlit's top bar.
    setTimeout(() => chart.scrollIntoView({ behavior: "smooth" }), 150);
  }, true);
}
</script>"""


def show_matrix(analysis: dict, selected: str) -> None:
    matrix, scores = analysis["matrix"], analysis["scores"]
    charts = get_details(analysis) or [item["title"] for item in scores]
    if charts:
        st.caption("Click a component's name to open its chart.")
    standouts = {item["title"]: item["standouts"] for item in scores}
    if any(standouts.values()):
        st.caption(
            "★ and orange mark where a competitor is ahead and what "
            f"{escape_markdown(selected)} lacks, in the AI model's judgement."
        )
    columns = {}
    # The selected company first, so competitors read against it.
    for company in sorted(matrix, key=lambda name: name != selected):
        cells = {}
        for label, text in matrix[company].items():
            cells[label] = escape_markdown(text)
            gap = standouts.get(label, {}).get(company)
            if gap:
                note = escape_markdown(f"★ {selected} lacks {gap}")
                cells[label] += f" :orange-background[{note}]"
        columns[escape_markdown(company)] = cells
    table = pd.DataFrame(columns)
    links = [
        f"[{label}](#{get_chart_key(label)})" if label in charts else label
        for label in table.index
    ]
    table.insert(0, "Chart Link" if charts else "Component", links)
    st.table(table, hide_index=True)
    st.html(CHART_LINKS, unsafe_allow_javascript=True)


# For each effect news can have: its icon, text color and label background.
EFFECTS = {
    "Positive": ("▲", "green", "#11873f"),
    "Negative": ("▼", "red", "#dc2626"),
    "No impact": ("●", "gray", "#4b5563"),
}


def count_effects(impacts: list[dict | None]) -> str:
    counts = Counter(impact["effect"] for impact in impacts if impact)
    return ", ".join(
        f":{color}[**{icon} {counts[effect]} {effect.lower()}**]"
        for effect, (icon, color, _) in EFFECTS.items()
        if counts[effect]
    )


def show_impact(impact: dict | None, selected: str) -> None:
    if not impact:
        st.caption(f"The impact on {escape_markdown(selected)} wasn't assessed.")
        return
    icon, _, background = EFFECTS[impact["effect"]]
    # Streamlit's own labels are pale, so this one is drawn with HTML.
    st.html(
        f'<span style="background:{background}; color:white; font-weight:700; '
        'padding:5px 12px; border-radius:6px; display:inline-block">'
        f"Impact on {escape(selected)}: {icon} {impact['effect']}</span>"
    )
    st.markdown(escape_markdown(impact["reason"]))


def show_news(news: dict, impacts: list[dict | None], selected: str) -> None:
    """One company's stories. Impacts has an entry per story, or none if it failed."""
    if not news["items"]:
        st.info("No recent news was found.")
        return
    st.markdown(escape_markdown(news["overview"]))
    for item, impact in zip_longest(news["items"], impacts):
        with st.container(border=True):
            st.markdown(f"**[{escape_markdown(item['headline'])}](<{item['url']}>)**")
            if item["published"]:
                st.caption(item["published"])
            st.markdown(escape_markdown(item["summary"]))
            st.markdown(f"Market impact: {escape_markdown(item['market_impact'])}")
            if impacts:
                show_impact(impact, selected)


def format_figure(value: float, unit: str) -> str:
    decimals = 2 if 0 < abs(value) < 1 else 1
    text = f"{value:,.{decimals}f}".removesuffix(".0")
    return f"{text}%" if unit == "%" else text


def show_chart(chart: dict, selected: str, is_score: bool = False) -> None:
    """Horizontal bars for one measure: the selected company, those ahead, the rest."""
    dark = st.context.theme.type == "dark"
    blue, orange, grey, ink = (
        ("#338ced", "#e76624", "#6b6b6b", "#efefef")
        if dark
        else ("#257de0", "#f47230", "#b8b8b8", "#191919")
    )
    unit = "" if is_score else chart["unit"]
    detail, detail_title = ("reason", "Reason") if is_score else ("period", "Period")
    data = pd.DataFrame(chart["rows"]).sort_values("value", ascending=False)
    own = dict(zip(data["company"], data["value"])).get(selected)
    data["color"] = [
        blue if name == selected else orange if own is not None and value > own else grey
        for name, value in zip(data["company"], data["value"])
    ]
    data["label"] = [format_figure(value, unit) for value in data["value"]]
    data["detail"] = data[detail].replace("", "Not stated")
    low = min(data["value"].min(), 0)
    high = 5 if is_score else max(data["value"].max(), 0)
    room = (high - low or 1) * 0.18  # Space for the value beside the longest bar.
    base = alt.Chart(data).encode(
        x=alt.X(
            "value:Q",
            axis=None,
            scale=alt.Scale(domain=[low - room if low < 0 else 0, high + room]),
        ),
        y=alt.Y(
            "company:N",
            sort=list(data["company"]),
            title=None,
            axis=alt.Axis(domain=False, ticks=False, labelLimit=140, labelColor=ink),
        ),
        tooltip=[
            alt.Tooltip("company:N", title="Company"),
            alt.Tooltip("label:N", title="Score out of 5" if is_score else "Value"),
            alt.Tooltip("detail:N", title=detail_title),
        ],
    )
    bars = base.mark_bar(size=20, cornerRadiusEnd=4).encode(
        color=alt.Color("color:N", scale=None)
    )
    labels = [
        base.transform_filter(test)
        .mark_text(align=align, dx=dx, color=ink)
        .encode(text="label:N")
        for test, align, dx in (
            ("datum.value >= 0", "left", 5),
            ("datum.value < 0", "right", -5),
        )
    ]
    title = chart["title"][:1].upper() + chart["title"][1:]
    st.markdown(f"**{escape_markdown(title)}**")
    if unit and unit != "%":
        st.caption(escape_markdown(unit))
    st.altair_chart(alt.layer(bars, *labels).properties(height=34 * len(data) + 10))


def show_no_data(chart: dict, companies: list[str]) -> None:
    found = {row["company"] for row in chart["rows"]}
    missing = [name for name in companies if name not in found]
    if missing:
        st.caption(f"Not enough data: {escape_markdown(', '.join(missing))}")


def show_chart_grid(charts: list[dict], companies: list[str], selected: str) -> None:
    for start in range(0, len(charts), 3):
        for column, chart in zip(st.columns(3), charts[start : start + 3]):
            with column.container(border=True):
                show_chart(chart, selected)
                show_no_data(chart, companies)


def show_details(found: dict[str, dict[str, str]], selected: str) -> None:
    """A row per company and a column per item, e.g. each social media platform."""
    counts = Counter(item for items in found.values() for item in items)
    if not counts:
        st.caption("No further details were found.")
        return
    rows = {}
    for company in sorted(found, key=lambda name: name != selected):
        name = escape_markdown(company)
        rows[f"**{name}**" if company == selected else name] = {
            # The items most companies have come first.
            item: escape_markdown(f"✓ {found[company][item]}")
            if item in found[company]
            else "–"
            for item, _ in counts.most_common()
        }
    st.table(pd.DataFrame.from_dict(rows, orient="index"))


def show_component(
    label: str, score: dict | None, found: dict, companies: list[str], selected: str
) -> None:
    """One matrix component: its scores and gaps beside the details behind them."""
    with st.container(border=True, key=get_chart_key(label)):
        chart_column, details_column = st.columns([1, 2], gap="medium")
        with chart_column:
            if score:
                show_chart(score, selected, is_score=True)
                show_no_data(score, companies)
            else:
                st.markdown(f"**{escape_markdown(label)}**")
                st.caption("No score.")
        with details_column:
            show_details(found, selected)
        for name, gap in score["standouts"].items() if score else ():
            note = escape_markdown(f"{selected} lacks {gap}")
            st.markdown(f":orange-background[★ **{escape_markdown(name)}:** {note}]")


def show_charts(analysis: dict, selected: str) -> None:
    scores, charts, companies = (
        analysis["scores"],
        analysis["charts"],
        analysis["chosen"],
    )
    details = get_details(analysis)
    if not scores and not charts and not details:
        st.info("There weren't enough comparable figures to draw charts.")
        return
    name = escape_markdown(selected)
    st.caption(
        f"Blue: {name}. Orange: competitors ahead of {name}. Grey: the others. "
        "Hover over a bar for details."
    )

    st.subheader("Matrix components")
    if scores:
        st.caption(
            "Scored 1 (weak) to 5 (excellent). These are the AI model's judgement of the "
            f"matrix, not published figures. ★ marks what {name} lacks."
        )
    else:
        st.warning("The components couldn't be scored. Analyze again to retry.")
    if details:
        st.caption(
            "✓ means the web pages found mention it. – means they don't, so the company "
            "may still have it."
        )
    score_by_label = {score["title"]: score for score in scores}
    for label in details or score_by_label:
        show_component(
            label, score_by_label.get(label), details.get(label, {}), companies, selected
        )

    if charts:
        st.subheader("Key figures")
        st.caption("Published figures. Years can differ between companies.")
        show_chart_grid(charts, companies, selected)

    with st.expander("Show the figures as a table"):
        rows = [
            {
                "Measure": chart["title"],
                "Unit": chart.get("unit", "Score out of 5"),
                "Company": row["company"],
                "Value": row["value"],
                "Period or reason": row.get("period", row.get("reason")),
            }
            for chart in scores + charts
            for row in chart["rows"]
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def show_strategy(report: dict, selected: str) -> None:
    name = escape_markdown(selected)
    st.caption("This is the AI model's advice, based on the news and matrix results.")
    st.markdown(escape_markdown(report["position"]))

    st.subheader(f"Strategies for {name}")
    for number, item in enumerate(report["strategies"], start=1):
        st.markdown(f"**{number}\\. {escape_markdown(item['action'])}**")
        st.markdown(escape_markdown(item["reason"]))

    st.subheader("Areas of improvement")
    for item in report["improvements"]:
        with st.container(border=True):
            st.markdown(f"**{escape_markdown(item['area'])}**")
            st.markdown(escape_markdown(item["gap"]))
            better = escape_markdown(item["competitor_doing_better"])
            st.markdown(f"Doing better: {better}")
            st.markdown(f"Next step: {escape_markdown(item['next_step'])}")


def escape_markdown(text: str) -> str:
    return re.sub(r"([\\`*_\[\]<>$~:#|])", r"\\\1", text)


def clear_all() -> None:
    stop_analysis()
    for key in ("company_list", "analysis", "stopped"):
        st.session_state.pop(key, None)
    # New widget keys make every input start again from its default.
    st.session_state["form_version"] = st.session_state.get("form_version", 0) + 1


# Started as a plain script (e.g. VS Code's Run button): relaunch through Streamlit.
if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    sys.argv = ["streamlit", "run", __file__, "--server.showEmailPrompt=false"]
    sys.exit(streamlit_cli.main())

st.set_page_config(page_title="Competitor Analysis", page_icon="🔍", layout="wide")
st.image(Path(__file__).with_name("banner.svg"), width="stretch")
st.title("Competitor Analysis")

form_version = st.session_state.get("form_version", 0)
with st.form("company_form"):
    industry = st.selectbox(
        "Type of industry",
        INDUSTRIES,
        index=None,
        placeholder="Choose an industry or type your own",
        accept_new_options=True,
        key=f"industry_{form_version}",
    )
    region = st.selectbox("Region", REGIONS, key=f"region_{form_version}")
    count = st.number_input(
        "Number of companies",
        min_value=1,
        max_value=MAX_COMPANIES,
        value=5,
        step=1,
        key=f"count_{form_version}",
    )
    with st.container(horizontal=True):
        submitted = st.form_submit_button("Find companies", type="primary")
        st.form_submit_button("Clear all", on_click=clear_all)

if submitted:
    # Results live in session state so they stay visible while a company is picked.
    stop_analysis()
    for key in ("company_list", "analysis", "stopped"):
        st.session_state.pop(key, None)
    industry = (industry or "").strip()
    if not industry:
        st.warning("Choose an industry.")
        st.stop()
    if not has_keys("EXA_API_KEY"):
        st.stop()

    count = int(count)
    found = find_companies(industry=industry, region=region, count=count)
    if not found.get("companies"):
        if found["errors"]:
            st.error("The search failed. Check the terminal for details, then try again.")
        else:
            st.info("No companies found. Try a broader industry or region.")
        st.stop()

    st.session_state["company_list"] = {
        "industry": industry,
        "region": region,
        "count": count,
        "companies": found["companies"],
        "ranking": found["ranking"],
    }

search = st.session_state.get("company_list")
job = st.session_state.get("job")  # The analysis that is running, if any.

# A fixed container keeps the open tab from resetting when the list changes.
list_area = st.container()
matrix_tab, charts_tab, news_tab, strategy_tab = st.tabs(
    ["Competitor matrix", "Matrix Charts", "Market news", "Next Steps and Strategy"]
)

selected = analysis = None
if search:
    with list_area:
        companies = search["companies"]
        ranking = search["ranking"]
        ranks = ranking["ranks"]

        st.subheader("Leading companies")
        if len(companies) < search["count"]:
            st.caption(
                f"Only {len(companies)} of the {search['count']} requested were found."
            )
        if ranks:
            st.caption(f"Ranked by: {escape_markdown(ranking['basis'])}")
        else:
            st.caption("No ranking was found, so these are in no particular order.")

        labels = {}
        # Ranked companies come first, in rank order.
        for name in companies:
            label = escape_markdown(name)
            if name in ranks:
                label = f"\\#{ranks[name]['rank']} {label}"
            elif ranks:
                label += " – no rank found"
            labels[name] = label

        selected = st.radio(
            "Pick a company for analysis",
            list(labels),
            index=None,
            format_func=labels.get,
            disabled=job is not None,
        )
        if selected:
            above = Competitor_Analysis.get_companies_above(selected, companies, ranking)
            shown_name = escape_markdown(selected)
            st.subheader(f"Let's analyze {shown_name} against its top competitors")
            if above:
                for name in above:
                    st.markdown(f"\\#{ranks[name]['rank']} {escape_markdown(name)}")
            elif selected in ranks:
                st.markdown(f"No company in this list ranks above {shown_name}.")
            else:
                st.markdown("No ranked competitors were found.")

            st.subheader("Company rank")
            if selected in ranks:
                scope = f"{search['industry']}, {search['region']}"
                st.metric(
                    escape_markdown(f"{selected} ({scope})"), f"#{ranks[selected]['rank']}"
                )
                st.caption(f"Based on: {escape_markdown(ranking['basis'])}")
                if ranks[selected]["value"]:
                    st.markdown(f"Figure: {escape_markdown(ranks[selected]['value'])}")
            else:
                st.info("No rank found for this company in this industry and region.")

            limit = Competitor_Analysis.MAX_COMPANIES
            if len(above) >= limit:
                st.caption(
                    f"The analysis covers the top {limit - 1} companies and {shown_name}."
                )
            with st.container(horizontal=True):
                analyze = st.button(
                    "Analyze these companies", type="primary", disabled=job is not None
                )
                if job:
                    st.button("Stop analysis", icon=":material/stop:", on_click=stop_analysis)
            progress_area = st.container()
            if analyze and has_keys("EXA_API_KEY", "OPENROUTER_API_KEY"):
                start_analysis(selected, search)
                st.rerun()
            if st.session_state.pop("stopped", False):
                st.info("Analysis stopped. Click Analyze these companies to start again.")
            # Only show results that belong to the company that is selected now.
            analysis = st.session_state.get("analysis")
            if analysis and analysis["selected"] != selected:
                analysis = None
            if analysis and any("Insufficient credits" in e for e in analysis["errors"]):
                st.error(
                    "Your OpenRouter account is out of credits, so some results are "
                    "missing. Add credits at https://openrouter.ai/settings/credits, then "
                    "analyze again."
                )

HOW_TO_START = (
    "The results will appear here when the analysis is done."
    if job
    else "Find companies, select one, then click Analyze these companies."
)


def show_missing(results: dict) -> None:
    missing = [name for name in analysis.get("chosen", []) if name not in results]
    if missing or not results:
        names = escape_markdown(", ".join(missing)) or "these companies"
        st.warning(f"No results for {names}. Click Analyze these companies to retry.")


if analysis and analysis["chosen"]:
    compared = [name for name in analysis["chosen"] if name != selected]
    if compared:
        with list_area:
            st.caption(f"Compared with: {escape_markdown(', '.join(compared))}")

with news_tab:
    if analysis:
        show_missing(analysis["news"])
        news_impact = analysis.get("news_impact", {})
        if news_impact:
            st.caption(
                f"The impact on {escape_markdown(selected)} is the AI model's judgement."
            )
        elif any(news["items"] for news in analysis["news"].values()):
            st.warning("The impact of the news couldn't be assessed. Analyze again to retry.")
        # In rank order, with the selected company last and already open.
        for name in sorted(analysis["news"], key=companies.index):
            impacts = news_impact.get(name, [])
            title = escape_markdown(name)
            if summary := count_effects(impacts):
                target = "" if name == selected else f" on {escape_markdown(selected)}"
                title += f" – impact{target}: {summary}"
            with st.expander(title, expanded=name == selected):
                show_news(analysis["news"][name], impacts, selected)
    else:
        st.info(HOW_TO_START)

with matrix_tab:
    if analysis:
        show_missing(analysis["matrix"])
        if analysis["matrix"]:
            show_matrix(analysis, selected)
    else:
        st.info(HOW_TO_START)

with charts_tab:
    if analysis:
        show_charts(analysis, selected)
    else:
        st.info(HOW_TO_START)

with strategy_tab:
    if analysis and analysis["strategy"]:
        show_strategy(analysis["strategy"], selected)
    elif analysis:
        st.warning("The strategy failed. Click Analyze these companies to retry.")
    else:
        st.info(HOW_TO_START)

# Last, so the whole page is drawn before it waits.
if job:
    with progress_area, st.spinner(
        "Collecting news, comparing the companies and planning strategy. This usually "
        "takes 20 to 30 seconds...",
        show_time=True,
    ):
        wait_for_analysis(job)

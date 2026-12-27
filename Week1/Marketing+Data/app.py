"""Marketing campaign performance dashboard.

Run with:  streamlit run app.py
Reads marketing_data.csv and marketing_data_dictionary.csv from this folder.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

HERE = Path(__file__).parent
DATA_FILE = HERE / "marketing_data.csv"
DICT_FILE = HERE / "marketing_data_dictionary.csv"

# Campaigns in the order they ran; "Response" is the last (6th) campaign.
CAMPAIGNS = {
    "Campaign 1": "AcceptedCmp1",
    "Campaign 2": "AcceptedCmp2",
    "Campaign 3": "AcceptedCmp3",
    "Campaign 4": "AcceptedCmp4",
    "Campaign 5": "AcceptedCmp5",
    "Last campaign": "Response",
}
PRODUCTS = {
    "Wine": "MntWines",
    "Meat": "MntMeatProducts",
    "Gold": "MntGoldProds",
    "Fish": "MntFishProducts",
    "Sweets": "MntSweetProducts",
    "Fruits": "MntFruits",
}
CHANNELS = {
    "Store": "NumStorePurchases",
    "Web": "NumWebPurchases",
    "Catalog": "NumCatalogPurchases",
    "Deals (discount)": "NumDealsPurchases",
}
# Basket used for the food-preferences tab: all six spend categories.
# The data has no vegetables column, so fruit stands in for "veggie".
FOOD = dict(PRODUCTS)
# A customer "leans" toward a category when its share of their spend is in the top 25% of all customers.
SEGMENTS = {
    "Wine lovers": "Wine",
    "Meat lovers": "Meat",
    "Gold buyers": "Gold",
    "Fish lovers": "Fish",
    "Sweet tooth": "Sweets",
    "Veggie leaners (fruit)": "Fruits",
}
SEGMENT_COLORS = {"Wine lovers": "#8e5572", "Meat lovers": "#c44e52", "Gold buyers": "#d4a017",
                  "Fish lovers": "#4c72b0", "Sweet tooth": "#dd8452", "Veggie leaners (fruit)": "#55a868"}
RESPONDED = "#2a9d8f"
DID_NOT = "#b0b7c3"
TEEN = "#e76f51"
REFERENCE_YEAR = 2014  # last enrollment date in the data is 2014-06-29

st.set_page_config(page_title="Marketing campaign performance", layout="wide")


@st.cache_data
def load_data(config_key: tuple = ()) -> pd.DataFrame:
    """Load and prepare the data.

    `config_key` is unused in the body; it is the cache key for the category/segment definitions,
    so editing FOOD or SEGMENTS rebuilds the cached data instead of serving stale columns.
    """
    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()  # header has " Income " with spaces

    df["Income"] = pd.to_numeric(
        df["Income"].astype(str).str.replace(r"[$,\s]", "", regex=True),
        errors="coerce",
    )
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], errors="coerce")

    df["Age"] = REFERENCE_YEAR - df["Year_Birth"]
    df["Children"] = df["Kidhome"] + df["Teenhome"]
    df["Total_Spend"] = df[list(PRODUCTS.values())].sum(axis=1)
    df["Campaigns_Accepted"] = df[list(CAMPAIGNS.values())].sum(axis=1)

    # Rare/joke marital values ("YOLO", "Absurd", "Alone") are folded into Single.
    df["Marital"] = df["Marital_Status"].replace({"YOLO": "Single", "Absurd": "Single", "Alone": "Single"})
    df["Education"] = df["Education"].replace({"2n Cycle": "Master"})

    df["Age_Band"] = pd.cut(
        df["Age"], bins=[0, 30, 40, 50, 60, 70, 200],
        labels=["Under 30", "30–39", "40–49", "50–59", "60–69", "70+"], right=False,
    )
    df["Income_Band"] = pd.cut(
        df["Income"], bins=[0, 25_000, 50_000, 75_000, 100_000, 10**9],
        labels=["< $25K", "$25–50K", "$50–75K", "$75–100K", "$100K+"], right=False,
    )
    df["Responded"] = df["Response"].map({1: "Accepted last campaign", 0: "Did not accept"})

    df["Food_Spend"] = df[list(FOOD.values())].sum(axis=1)
    for name, col in FOOD.items():
        df[f"Share_{name}"] = (df[col] / df["Food_Spend"]).where(df["Food_Spend"] > 0)
    # Thresholds come from the full customer base so segments don't shift when filters change.
    for seg, food in SEGMENTS.items():
        df[seg] = df[f"Share_{food}"] >= df[f"Share_{food}"].quantile(0.75)
    enrolled = df["Dt_Customer"]
    df["Enroll_Half"] = (enrolled.dt.year.astype("Int64").astype(str) + " H"
                         + (1 + (enrolled.dt.month > 6)).astype("Int64").astype(str)).where(enrolled.notna())
    return df


@st.cache_data
def load_dictionary() -> pd.DataFrame:
    d = pd.read_csv(DICT_FILE)
    d["Field"] = d["Field"].str.strip()
    return d


def pct(x: float) -> str:
    return f"{x:.1%}"


def rate_by(df: pd.DataFrame, col: str, min_n: int = 20) -> pd.DataFrame:
    """Last-campaign acceptance rate per group, dropping groups too small to read."""
    g = df.groupby(col, observed=True)["Response"].agg(rate="mean", customers="size").reset_index()
    return g[g["customers"] >= min_n]


def desc_order(values: pd.Series) -> list:
    """Category labels sorted by value, largest first (px puts the first category at the top / left)."""
    return values.sort_values(ascending=False, kind="stable").index.tolist()


def rate_bar(df: pd.DataFrame, col: str, title: str, overall: float):
    g = rate_by(df, col).sort_values("rate", ascending=False, kind="stable")
    g[col] = g[col].astype(str)  # treat numeric groups (e.g. children) as categories
    fig = px.bar(
        g, x="rate", y=col, orientation="h", text=g["rate"].map(pct),
        custom_data=["customers"], title=title, category_orders={col: g[col].tolist()},
    )
    fig.update_traces(
        marker_color=RESPONDED, textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>Acceptance: %{x:.1%}<br>Customers: %{customdata[0]:,}<extra></extra>",
    )
    fig.add_vline(x=overall, line_dash="dot", line_color="#666",
                  annotation_text=f"All: {pct(overall)}", annotation_position="top")
    fig.update_layout(xaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None,
                      margin=dict(l=10, r=40, t=60, b=10), height=320)
    return fig


def render_diet_tab(df: pd.DataFrame, min_n: int = 20) -> None:
    """Customers leaning toward each of the six spend categories, by country and over cohorts."""
    st.markdown(
        "Which countries lean toward which category? Each customer's *basket* is their spend on all six "
        "categories: wine, meat, gold, fish, sweets and fruits. A customer counts as, say, a **wine lover** or "
        "**veggie leaner** when that category's share of their basket is in the top 25% of all customers, so "
        "about 25% of customers fall in each group overall (one customer can be in more than one)."
    )
    st.caption("The data has no vegetables column, so fruit spend stands in for “veggie”. "
               f"Countries with fewer than {min_n} customers (e.g. Mexico) are hidden.")

    sizes = df["Country"].value_counts()
    big = sizes[sizes >= min_n].index
    d = df[df["Country"].isin(big)]
    if d.empty:
        st.info("No country has enough customers for the current filters.")
        return
    segs = desc_order(d[list(SEGMENTS)].mean())

    # --- Share of each country in each group ---
    by_country = d.groupby("Country")[segs].mean()
    leaders = {s: (by_country[s].idxmax(), by_country[s].max()) for s in segs}
    st.markdown(" · ".join(f"Most **{s.split(' (')[0].lower()}**: {c} ({pct(v)})" for s, (c, v) in leaders.items()))

    long = by_country.reset_index().melt(id_vars="Country", var_name="Group", value_name="Share")
    long["Customers"] = long["Country"].map(sizes)
    order = desc_order(by_country[segs[0]])  # countries by the largest group's share
    fig = px.bar(long, x="Country", y="Share", color="Group", barmode="group",
                 text=long["Share"].map(lambda v: f"{v:.0%}"), custom_data=["Group", "Customers"],
                 title="Share of each country's customers in each group",
                 color_discrete_map=SEGMENT_COLORS, category_orders={"Country": order, "Group": segs})
    fig.update_traces(textposition="outside", cliponaxis=False, textangle=-90, textfont_size=10,
                      hovertemplate="%{x} · %{customdata[0]}<br>%{y:.1%} of %{customdata[1]:,} customers<extra></extra>")
    fig.add_hline(y=0.25, line_dash="dot", line_color="#666",
                  annotation_text="Overall: 25%", annotation_position="top right")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title=None, xaxis_title=None, legend_title=None,
                      legend=dict(orientation="h", y=-0.15), height=460, margin=dict(t=60))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        # Pooled share of spend per country: sum of category / sum of basket.
        sums = d.groupby("Country")[list(FOOD.values())].sum().rename(columns={v: k for k, v in FOOD.items()})
        mix = sums.div(sums.sum(axis=1), axis=0)
        mix = mix.loc[order, desc_order(sums.sum())]
        fig = px.imshow(mix, text_auto=".0%", aspect="auto", color_continuous_scale="Teal",
                        title="Spending mix by country (share of spend)")
        fig.update_traces(hovertemplate="%{y} · %{x}: %{z:.1%}<extra></extra>")
        fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None,
                          height=520, margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")
    with c2:
        labels = {v: ("Fruits (veggie)" if k == "Fruits" else k) for k, v in FOOD.items()}
        wide = d.groupby("Country")[list(FOOD.values())].mean().rename(columns=labels)
        spend_order = desc_order(wide.sum(axis=1))  # countries by total spend across the six
        food_order = desc_order(d[list(FOOD.values())].mean().rename(labels))
        avg = wide.reset_index().melt(id_vars="Country", var_name="Category", value_name="Avg spend")
        cat_colors = {labels[FOOD[SEGMENTS[s]]]: c for s, c in SEGMENT_COLORS.items()}
        fig = px.bar(avg, x="Avg spend", y="Country", color="Category", barmode="group", orientation="h",
                     title="Average 2-year spend per customer", color_discrete_map=cat_colors,
                     category_orders={"Country": spend_order, "Category": food_order})
        fig.update_traces(hovertemplate="%{y} · %{fullData.name}: $%{x:,.0f}<extra></extra>")
        fig.update_layout(xaxis_tickprefix="$", xaxis_title=None, yaxis_title=None, legend_title=None,
                          legend=dict(orientation="h", y=-0.12), height=520, margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")

    # --- Trend ---
    st.subheader("Trend")
    st.caption("Spend is a single 2-year total, so there is no month-by-month history. The trend compares "
               "customer cohorts instead: when they enrolled, or their age. Points with fewer than 15 customers "
               "are hidden, and small countries are noisy.")
    t1, t2 = st.columns(2)
    seg = t1.selectbox("Group", segs)
    dim_label = t2.radio("Trend across", ["Enrollment period", "Age band"], horizontal=True)
    dim = "Enroll_Half" if dim_label == "Enrollment period" else "Age_Band"

    td = d.dropna(subset=[dim])
    per_country = td.groupby(["Country", dim], observed=True)[seg].agg(share="mean", customers="size").reset_index()
    overall = td.groupby(dim, observed=True)[seg].agg(share="mean", customers="size").reset_index()
    overall["Country"] = "All countries"
    trend = pd.concat([per_country, overall], ignore_index=True)
    trend = trend[trend["customers"] >= 15]
    trend[dim] = trend[dim].astype(str)
    x_order = (sorted(td[dim].unique()) if dim == "Enroll_Half"
               else [str(c) for c in td[dim].cat.categories if c in set(td[dim])])

    fig = px.line(trend, x=dim, y="share", color="Country", markers=True, custom_data=["customers"],
                  title=f"{seg}: share of customers by {dim_label.lower()}",
                  category_orders={dim: x_order, "Country": ["All countries"] + order})
    fig.update_traces(hovertemplate="%{fullData.name} · %{x}<br>%{y:.1%} of %{customdata[0]:,} customers<extra></extra>")
    fig.update_traces(selector=dict(name="All countries"), line=dict(color="#222", width=4, dash="dash"))
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title=None, xaxis_title=None, legend_title=None,
                      height=440, margin=dict(t=60))
    st.plotly_chart(fig, width="stretch")


FOOD_COLORS = {"Wine": "#8e5572", "Meat": "#c44e52", "Gold": "#d4a017", "Fish": "#4c72b0",
               "Sweets": "#dd8452", "Fruits": "#55a868"}


def render_income_tab(df: pd.DataFrame, min_country: int = 20, min_cell: int = 15) -> None:
    """How spend on every product category changes with household income, overall and per country."""
    st.markdown(
        "How does what customers buy change as **household income** rises, and is the pattern the same in every "
        "country? This tab covers all six categories: wine, meat, gold, fish, sweets and fruits "
        "(MntWines … MntGoldProds)."
    )
    st.caption(f"Customers with no recorded income are left out. Countries with fewer than {min_country} customers "
               f"are hidden, and any country/income group with fewer than {min_cell} customers is not plotted.")

    sizes = df["Country"].value_counts()
    d = df[df["Country"].isin(sizes[sizes >= min_country].index)].dropna(subset=["Income", "Income_Band"])
    if d.empty:
        st.info("No country has enough customers with recorded income for the current filters.")
        return
    cats = PRODUCTS  # all six spend columns
    foods = desc_order(d[list(cats.values())].mean().rename({v: k for k, v in cats.items()}))
    bands = [b for b in d["Income_Band"].cat.categories if b in set(d["Income_Band"])]

    # --- Income by country ---
    inc = (d.groupby("Country")
           .agg(median_income=("Income", "median"), customers=("ID", "size"))
           .sort_values("median_income", ascending=False))
    order = inc.index.tolist()
    top, bottom = inc.index[0], inc.index[-1]
    slope = d.groupby("Income_Band", observed=True)["Total_Spend"].agg(["mean", "size"])
    slope = slope[slope["size"] >= 30]  # skip thin bands (e.g. $100K+) in the headline
    headline = (f"Median income ranges from **${inc['median_income'].iloc[-1]:,.0f}** ({bottom}) to "
                f"**${inc['median_income'].iloc[0]:,.0f}** ({top}).")
    if len(slope) >= 2 and slope["mean"].iloc[0] > 0:
        headline += (f" Across these countries, customers earning {slope.index[-1]} spend "
                     f"**{slope['mean'].iloc[-1] / slope['mean'].iloc[0]:.0f}×** as much in total as those "
                     f"earning {slope.index[0]}.")
    st.markdown(headline)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(inc.reset_index(), x="median_income", y="Country", orientation="h",
                     text=inc["median_income"].map(lambda v: f"${v / 1000:.0f}K"), custom_data=["customers"],
                     title="Median household income by country", category_orders={"Country": order})
        fig.update_traces(marker_color=RESPONDED, textposition="outside", cliponaxis=False,
                          hovertemplate="%{y}: $%{x:,.0f}<br>Customers: %{customdata[0]:,}<extra></extra>")
        fig.update_layout(xaxis_tickprefix="$", xaxis_title=None, yaxis_title=None, height=360,
                          margin=dict(l=10, r=50, t=60, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        mix = (d.assign(Band=d["Income_Band"].astype(str)).groupby(["Country", "Band"])["Income"].size()
               .unstack(fill_value=0).reindex(columns=[str(b) for b in bands], fill_value=0))
        mix = mix.div(mix.sum(axis=1), axis=0).loc[order]
        fig = px.imshow(mix, text_auto=".0%", aspect="auto", color_continuous_scale="Teal",
                        title="Customers in each income band, by country")
        fig.update_traces(hovertemplate="%{y} · %{x}: %{z:.1%} of customers<extra></extra>")
        fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None, height=360,
                          margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")

    # --- Spend by income ---
    st.subheader("What customers buy, by income band")
    o1, o2 = st.columns(2)
    metric = o1.radio("Measure", ["Average spend per customer", "Share of spend"], horizontal=True,
                      help="Share of spend shows the mix: what part of total spend (all six categories) "
                           "goes to each one.")
    country = o2.selectbox("Country", ["All countries"] + order)
    is_share = metric == "Share of spend"

    def food_by(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        g = frame.groupby(keys, observed=True)
        sums = g[list(cats.values())].sum().rename(columns={v: k for k, v in cats.items()})
        vals = sums.div(sums.sum(axis=1), axis=0) if is_share else sums.div(g.size(), axis=0)
        vals["customers"] = g.size()
        return vals[vals["customers"] >= min_cell].reset_index()

    y_fmt = dict(yaxis_tickformat=".0%") if is_share else dict(yaxis_tickprefix="$")
    hover_val = "%{y:.1%}" if is_share else "$%{y:,.0f}"

    sel = d if country == "All countries" else d[d["Country"] == country]
    one = food_by(sel, ["Income_Band"]).melt(id_vars=["Income_Band", "customers"], var_name="Category",
                                             value_name="v")
    one["Income_Band"] = one["Income_Band"].astype(str)
    fig = px.line(one, x="Income_Band", y="v", color="Category", markers=True, custom_data=["customers"],
                  title=f"{country}: {metric.lower()} by income band",
                  color_discrete_map=FOOD_COLORS,
                  category_orders={"Income_Band": [str(b) for b in bands], "Category": foods})
    fig.update_traces(hovertemplate=f"%{{fullData.name}} · %{{x}}: {hover_val}<br>Customers: %{{customdata[0]:,}}<extra></extra>")
    fig.update_layout(yaxis_title=None, xaxis_title=None, legend_title=None, height=400, margin=dict(t=60), **y_fmt)
    st.plotly_chart(fig, width="stretch")

    # --- Compare countries for one category ---
    food = st.selectbox("Compare countries for", foods)
    per = food_by(d, ["Country", "Income_Band"])
    per["Income_Band"] = per["Income_Band"].astype(str)
    fig = px.line(per, x="Income_Band", y=food, color="Country", markers=True, custom_data=["customers"],
                  title=f"{food}: {metric.lower()} by income band, per country",
                  category_orders={"Income_Band": [str(b) for b in bands], "Country": order})
    fig.update_traces(hovertemplate=f"%{{fullData.name}} · %{{x}}: {hover_val}<br>Customers: %{{customdata[0]:,}}<extra></extra>")
    fig.update_layout(yaxis_title=None, xaxis_title=None, legend_title=None, height=420, margin=dict(t=60), **y_fmt)
    st.plotly_chart(fig, width="stretch")

    # --- Every category: country × income band ---
    st.markdown(f"**All six categories: {metric.lower()}, country × income band**")
    st.caption("Blank cells have too few customers. Each grid has its own color scale, so compare "
               "colors within a grid and read the numbers across grids.")
    for i, f in enumerate(foods):
        if i % 2 == 0:
            cols = st.columns(2)  # new row every two grids, so rows line up
        heat = per.pivot(index="Country", columns="Income_Band", values=f)
        heat = heat.reindex(index=[c for c in order if c in heat.index],
                            columns=[str(b) for b in bands if str(b) in heat.columns])
        fig = px.imshow(heat, text_auto=".0%" if is_share else "$,.0f", aspect="auto",
                        color_continuous_scale="Teal", title=f)
        fig.update_traces(hovertemplate=f"{f} · %{{y}} · %{{x}}: "
                                        f"{'%{z:.1%}' if is_share else '$%{z:,.0f}'}<extra></extra>")
        fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None, height=340,
                          margin=dict(t=50))
        cols[i % 2].plotly_chart(fig, width="stretch")


def render_customers_tab(df: pd.DataFrame) -> None:
    """Customer counts per campaign, how many campaigns each customer took, and the customer list."""
    include_last = st.checkbox("Include the last (6th) campaign", value=True,
                               help="Campaigns 1–5 are AcceptedCmp1–5; the last campaign is the Response column.")
    camps = {k: v for k, v in CAMPAIGNS.items() if include_last or v != "Response"}
    n_camps = len(camps)
    accepted = df[list(camps.values())].sum(axis=1)
    total = len(df)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers", f"{total:,}")
    k2.metric("Accepted at least one", f"{(accepted > 0).sum():,}", help=pct((accepted > 0).mean()))
    k3.metric("Accepted 2 or more", f"{(accepted >= 2).sum():,}", help=pct((accepted >= 2).mean()))
    k4.metric(f"Accepted all {n_camps}", f"{(accepted == n_camps).sum():,}", help=pct((accepted == n_camps).mean()))

    counts = pd.DataFrame({
        "Campaign": list(camps) + ["Any campaign", f"All {n_camps} campaigns"],
        "Customers": [int(df[c].sum()) for c in camps.values()]
                     + [int((accepted > 0).sum()), int((accepted == n_camps).sum())],
    })
    counts["Share"] = counts["Customers"] / total if total else 0
    counts = counts.sort_values("Customers", ascending=False, kind="stable")
    colors = ["#264653" if c in ("Any campaign", f"All {n_camps} campaigns")
              else RESPONDED if c == "Last campaign" else DID_NOT for c in counts["Campaign"]]
    fig = px.bar(counts, x="Campaign", y="Customers", text="Customers", custom_data=["Share"],
                 title="Customers who accepted each campaign",
                 category_orders={"Campaign": counts["Campaign"].tolist()})
    fig.update_traces(marker_color=colors, textposition="outside", cliponaxis=False,
                      hovertemplate="%{x}<br>%{y:,} customers (%{customdata[0]:.1%})<extra></extra>")
    fig.update_layout(yaxis_title=None, xaxis_title=None, height=400, margin=dict(t=60, b=10))
    st.plotly_chart(fig, width="stretch")
    if (accepted == n_camps).sum() == 0:
        st.caption(f"No customer accepted all {n_camps} campaigns; the most anyone accepted is {int(accepted.max())}.")

    c1, c2 = st.columns(2)
    with c1:
        dist = (accepted.value_counts().reindex(range(n_camps + 1), fill_value=0)
                .sort_values(ascending=False, kind="stable").reset_index())
        dist.columns = ["Campaigns accepted", "Customers"]
        dist["Campaigns accepted"] = dist["Campaigns accepted"].astype(str)
        fig = px.bar(dist, x="Campaigns accepted", y="Customers", text="Customers",
                     title=f"How many of the {n_camps} campaigns each customer accepted",
                     category_orders={"Campaigns accepted": dist["Campaigns accepted"].tolist()})
        fig.update_traces(marker_color=RESPONDED, textposition="outside", cliponaxis=False,
                          hovertemplate="%{x} campaigns: %{y:,} customers<extra></extra>")
        fig.update_layout(yaxis_title=None, height=380, margin=dict(t=60, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        m = df[list(camps.values())].astype(int)
        overlap = m.T.dot(m)
        overlap.index = overlap.columns = list(camps)
        by_size = desc_order(pd.Series(np.diag(overlap), index=overlap.index))
        overlap = overlap.loc[by_size, by_size]
        fig = px.imshow(overlap, text_auto=",d", aspect="auto", color_continuous_scale="Teal",
                        title="Customers who accepted both campaigns (diagonal = that campaign alone)")
        fig.update_traces(hovertemplate="%{y} & %{x}: %{z:,} customers<extra></extra>")
        fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None, height=380,
                          margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Customers by degree and age")
    st.caption(f"Bars split customers by whether they accepted any of the {n_camps} campaigns. "
               "Age is as of 2014; “2n Cycle” is counted as Master.")
    acc_label = pd.Series("Accepted a campaign", index=df.index).where(accepted > 0, "Accepted none")
    split_colors = {"Accepted a campaign": RESPONDED, "Accepted none": DID_NOT}
    degree_order = desc_order(df["Education"].dropna().value_counts())
    age_order = desc_order(df["Age_Band"].dropna().astype(str).value_counts())

    def split_bar(col: str, order: list[str], title: str):
        g = (df.assign(Group=acc_label, Key=df[col].astype(str)).dropna(subset=[col])
             .groupby(["Key", "Group"]).size().rename("Customers").reset_index())
        g["Share"] = g["Customers"] / g.groupby("Key")["Customers"].transform("sum")
        fig = px.bar(g, x="Key", y="Customers", color="Group", text="Customers", custom_data=["Share"],
                     title=title, color_discrete_map=split_colors,
                     category_orders={"Key": order, "Group": list(split_colors)})
        fig.update_traces(textposition="inside",
                          hovertemplate="%{x} · %{fullData.name}<br>%{y:,} customers (%{customdata[0]:.1%})<extra></extra>")
        fig.update_layout(yaxis_title=None, xaxis_title=None, legend_title=None,
                          legend=dict(orientation="h", y=-0.15), height=400, margin=dict(t=60))
        return fig

    d1, d2 = st.columns(2)
    d1.plotly_chart(split_bar("Education", degree_order, "Customers by degree"), width="stretch")
    d2.plotly_chart(split_bar("Age_Band", age_order, "Customers by age"), width="stretch")

    grid = (df.dropna(subset=["Age_Band"]).assign(Age=lambda x: x["Age_Band"].astype(str))
            .pivot_table(index="Education", columns="Age", values="ID", aggfunc="size", fill_value=0)
            .reindex(index=degree_order, columns=age_order, fill_value=0))
    fig = px.imshow(grid, text_auto=",d", aspect="auto", color_continuous_scale="Teal",
                    title="Customers by degree and age")
    fig.update_traces(hovertemplate="%{y} · %{x}: %{z:,} customers<extra></extra>")
    fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None, height=320,
                      margin=dict(t=60))
    st.plotly_chart(fig, width="stretch")


HOUSEHOLDS = ["No children", "Young kids only", "Teens only", "Kids & teens"]
HOUSEHOLD_COLORS = {"No children": DID_NOT, "Young kids only": "#e9c46a",
                    "Teens only": TEEN, "Kids & teens": "#8e5572"}


def household(df: pd.DataFrame) -> pd.Series:
    kids, teens = df["Kidhome"] > 0, df["Teenhome"] > 0
    return pd.Series(np.select([kids & teens, kids, teens], ["Kids & teens", "Young kids only", "Teens only"],
                               default="No children"), index=df.index)


def render_kids_tab(df: pd.DataFrame, min_n: int = 20) -> None:
    """Households with young kids and/or teenagers: who they are, what they buy, how they respond."""
    d = df.assign(Household=household(df))
    sizes = d["Household"].value_counts().reindex(HOUSEHOLDS, fill_value=0)
    total = len(d)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("With young kids", f"{(d['Kidhome'] > 0).sum():,}", help=pct((d["Kidhome"] > 0).mean()))
    k2.metric("With teenagers", f"{(d['Teenhome'] > 0).sum():,}", help=pct((d["Teenhome"] > 0).mean()))
    k3.metric("With both", f"{sizes['Kids & teens']:,}", help=pct(sizes["Kids & teens"] / total))
    k4.metric("No children", f"{sizes['No children']:,}", help=pct(sizes["No children"] / total))

    # Charts list categories largest first: households by customer count, products/channels by overall average.
    groups = [h for h in sizes.sort_values(ascending=False, kind="stable").index if sizes[h] >= min_n]
    if len(groups) < 2:
        st.info("Not enough customers in each household type for the current filters.")
        return
    gd = d[d["Household"].isin(groups)]
    product_order = (gd[list(PRODUCTS.values())].mean().rename({v: k for k, v in PRODUCTS.items()})
                     .sort_values(ascending=False).index.tolist())
    channel_order = (gd[list(CHANNELS.values())].mean().rename({v: k for k, v in CHANNELS.items()})
                     .sort_values(ascending=False).index.tolist())
    avg = gd.groupby("Household")[list(PRODUCTS.values()) + ["Total_Spend", "Income", "Age"]].mean().reindex(groups)
    if "No children" in groups:
        base = avg.loc["No children", "Total_Spend"]
        st.markdown(" · ".join(
            f"**{h}** spend **${avg.loc[h, 'Total_Spend']:,.0f}** ({avg.loc[h, 'Total_Spend'] / base - 1:+.0%})"
            for h in groups if h != "No children") + f" vs **${base:,.0f}** for customers with no children.")
    st.caption(f"“Young kids” is the Kidhome column; “teens” is Teenhome. Spend is the 2-year total. "
               f"Household types with fewer than {min_n} customers are hidden.")

    # --- Who they are ---
    c1, c2 = st.columns(2)
    with c1:
        cnt = sizes.reindex(groups).rename("Customers").reset_index()
        cnt.columns = ["Household", "Customers"]
        cnt["Share"] = cnt["Customers"] / total
        fig = px.bar(cnt, x="Household", y="Customers", text="Customers", custom_data=["Share"],
                     title="Customers by household type", color="Household",
                     color_discrete_map=HOUSEHOLD_COLORS, category_orders={"Household": groups})
        fig.update_traces(textposition="outside", cliponaxis=False,
                          hovertemplate="%{x}: %{y:,} customers (%{customdata[0]:.1%})<extra></extra>")
        fig.update_layout(showlegend=False, yaxis_title=None, xaxis_title=None, height=380, margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")
    with c2:
        grid = (d.pivot_table(index="Kidhome", columns="Teenhome", values="ID", aggfunc="size", fill_value=0)
                .sort_index().sort_index(axis=1))
        grid.index = [f"{i} young kid{'s' if i != 1 else ''}" for i in grid.index]
        grid.columns = [f"{c} teen{'s' if c != 1 else ''}" for c in grid.columns]
        fig = px.imshow(grid, text_auto=",d", aspect="auto", color_continuous_scale="Teal",
                        title="Customers by number of young kids and teens")
        fig.update_traces(hovertemplate="%{y}, %{x}: %{z:,} customers<extra></extra>")
        fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None, height=380,
                          margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")

    # --- What they buy ---
    st.subheader("What they buy")
    c1, c2 = st.columns(2)
    with c1:
        sp = (avg[list(PRODUCTS.values())].rename(columns={v: k for k, v in PRODUCTS.items()})
              .reset_index().melt(id_vars="Household", var_name="Product", value_name="Avg spend"))
        fig = px.bar(sp, x="Avg spend", y="Product", color="Household", barmode="group", orientation="h",
                     title="Average 2-year spend per customer by product",
                     color_discrete_map=HOUSEHOLD_COLORS,
                     category_orders={"Product": product_order, "Household": groups})
        fig.update_traces(hovertemplate="%{fullData.name} · %{y}: $%{x:,.0f}<extra></extra>")
        fig.update_layout(xaxis_tickprefix="$", xaxis_title=None, yaxis_title=None, legend_title=None,
                          legend=dict(orientation="h", y=-0.15), height=460, margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")
    with c2:
        sh = avg[list(PRODUCTS.values())]
        sh = (sh.div(sh.sum(axis=1), axis=0).rename(columns={v: k for k, v in PRODUCTS.items()})
              .reset_index().melt(id_vars="Household", var_name="Product", value_name="Share"))
        fig = px.bar(sh, x="Share", y="Household", color="Product", orientation="h",
                     text=sh["Share"].map(lambda s: f"{s:.0%}" if s >= 0.04 else ""),
                     title="Share of each household type's spend by product",
                     category_orders={"Product": product_order, "Household": groups})
        fig.update_traces(textposition="inside", hovertemplate="%{y} · %{fullData.name}: %{x:.1%}<extra></extra>")
        fig.update_layout(xaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None, legend_title=None,
                          legend=dict(orientation="h", y=-0.15), height=460, margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")

    # --- How they shop and respond ---
    st.subheader("How they shop and respond to campaigns")
    c1, c2 = st.columns(2)
    with c1:
        ch = (gd.groupby("Household")[list(CHANNELS.values())].mean().reindex(groups)
              .rename(columns={v: k for k, v in CHANNELS.items()})
              .reset_index().melt(id_vars="Household", var_name="Channel", value_name="Avg purchases"))
        fig = px.bar(ch, x="Avg purchases", y="Channel", color="Household", barmode="group", orientation="h",
                     title="Average purchases per customer by channel",
                     color_discrete_map=HOUSEHOLD_COLORS,
                     category_orders={"Channel": channel_order, "Household": groups})
        fig.update_traces(hovertemplate="%{fullData.name} · %{y}: %{x:.1f} purchases<extra></extra>")
        fig.update_layout(xaxis_title=None, yaxis_title=None, legend_title=None,
                          legend=dict(orientation="h", y=-0.15), height=420, margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")
    with c2:
        rates = pd.DataFrame({
            "Accepted any campaign": gd.groupby("Household")["Campaigns_Accepted"].apply(lambda s: (s > 0).mean()),
            "Accepted last campaign": gd.groupby("Household")["Response"].mean(),
        }).sort_values("Accepted any campaign", ascending=False)
        rate_order = rates.index.tolist()
        rates = rates.reset_index().melt(id_vars="Household", var_name="Measure", value_name="Rate")
        fig = px.bar(rates, x="Household", y="Rate", color="Measure", barmode="group",
                     text=rates["Rate"].map(pct), title="Campaign acceptance by household type",
                     color_discrete_map={"Accepted any campaign": "#264653", "Accepted last campaign": RESPONDED},
                     category_orders={"Household": rate_order})
        fig.update_traces(textposition="outside", cliponaxis=False,
                          hovertemplate="%{x} · %{fullData.name}: %{y:.1%}<extra></extra>")
        fig.update_layout(yaxis_tickformat=".0%", yaxis_title=None, xaxis_title=None, legend_title=None,
                          legend=dict(orientation="h", y=-0.15), height=420, margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")

    st.caption("Average income and age: " + " · ".join(
        f"{h}: ${avg.loc[h, 'Income'] / 1000:.0f}K, {avg.loc[h, 'Age']:.0f} yrs" for h in groups)
        + ". Differences show association, not cause.")


df_all = load_data((tuple(FOOD.items()), tuple(SEGMENTS.items())))

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")
countries = sorted(df_all["Country"].dropna().unique())
sel_countries = st.sidebar.multiselect("Country", countries, default=countries)
educations = sorted(df_all["Education"].dropna().unique())
sel_edu = st.sidebar.multiselect("Education", educations, default=educations)
maritals = sorted(df_all["Marital"].dropna().unique())
sel_mar = st.sidebar.multiselect("Marital status", maritals, default=maritals)
exclude_outliers = st.sidebar.checkbox(
    "Exclude outliers", value=True,
    help="Drops customers with income above $200K (one reports $666,666) or born before 1920.",
)

df = df_all[
    df_all["Country"].isin(sel_countries)
    & df_all["Education"].isin(sel_edu)
    & df_all["Marital"].isin(sel_mar)
]
if exclude_outliers:
    df = df[~((df["Income"] > 200_000) | (df["Year_Birth"] < 1920))]

st.sidebar.caption(f"{len(df):,} of {len(df_all):,} customers shown")

if df.empty:
    st.title("Marketing campaign performance")
    st.warning("No customers match these filters.")
    st.stop()

st.title("Marketing campaign performance")
tab_campaign, tab_customers, tab_kids, tab_diet, tab_income = st.tabs(
    ["Campaign performance", "Customers", "Kids", "Food preferences by country", "Income & food by country"])

with tab_campaign:
    # ---------------- Header & KPIs ----------------
    last_rate = df["Response"].mean()
    best_prior = max(((name, df[col].mean()) for name, col in CAMPAIGNS.items() if col != "Response"),
                     key=lambda t: t[1])
    any_rate = (df["Campaigns_Accepted"] > 0).mean()
    resp_spend = df.loc[df["Response"] == 1, "Total_Spend"].mean()
    non_spend = df.loc[df["Response"] == 0, "Total_Spend"].mean()

    lift =last_rate / best_prior[1] - 1 if best_prior[1] else 0
    st.markdown(
        f"The last campaign was accepted by **{pct(last_rate)}** of customers, "
        f"{'up' if lift >= 0 else 'down'} **{abs(lift):.0%}** on the best earlier campaign "
        f"({best_prior[0]}, {pct(best_prior[1])}). Customers who accepted spent "
        f"**{resp_spend / non_spend:.1f}×** as much over two years as those who didn't."
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Customers", f"{len(df):,}")
    k2.metric("Last campaign acceptance", pct(last_rate),
              delta=f"{(last_rate - best_prior[1]) * 100:+.1f} pts vs {best_prior[0]}")
    k3.metric("Accepted at least one campaign", pct(any_rate))
    k4.metric("Total 2-yr spend", f"${df['Total_Spend'].sum() / 1e6:.2f}M")
    k5.metric("Avg spend, acceptors vs not", f"${resp_spend:,.0f}", delta=f"${resp_spend - non_spend:,.0f} more")

    st.divider()

    # ---------------- Campaign comparison ----------------
    c1, c2 = st.columns([3, 2])
    with c1:
        camp = pd.DataFrame({
            "Campaign": list(CAMPAIGNS),
            "Rate": [df[c].mean() for c in CAMPAIGNS.values()],
            "Accepted": [int(df[c].sum()) for c in CAMPAIGNS.values()],
        }).sort_values("Rate", ascending=False, kind="stable")
        fig = px.bar(camp, x="Campaign", y="Rate", text=camp["Rate"].map(pct),
                     custom_data=["Accepted"], title="Acceptance rate by campaign",
                     category_orders={"Campaign": camp["Campaign"].tolist()})
        fig.update_traces(
            marker_color=[RESPONDED if c == "Last campaign" else DID_NOT for c in camp["Campaign"]],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{x}<br>Acceptance: %{y:.1%}<br>Accepted: %{customdata[0]:,}<extra></extra>",
        )
        fig.update_layout(yaxis_tickformat=".0%", yaxis_title=None, xaxis_title=None, height=360,
                          margin=dict(t=60, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        counts = df["Campaigns_Accepted"].value_counts().sort_index()
        counts = counts.sort_values(ascending=False, kind="stable").reset_index()
        counts.columns = ["Campaigns accepted", "Customers"]
        counts["Campaigns accepted"] = counts["Campaigns accepted"].astype(str)
        fig = px.bar(counts, x="Campaigns accepted", y="Customers", text="Customers",
                     title="How many of the 6 campaigns each customer accepted",
                     category_orders={"Campaigns accepted": counts["Campaigns accepted"].tolist()})
        fig.update_traces(marker_color=RESPONDED, textposition="outside", cliponaxis=False)
        fig.update_layout(yaxis_title=None, height=360, margin=dict(t=60, b=10))
        st.plotly_chart(fig, width="stretch")

    # ---------------- Who responded ----------------
    st.subheader("Who accepted the last campaign")
    st.caption("Share of each group that accepted. Dotted line is the overall rate; groups under 20 customers are hidden.")
    r1, r2, r3 = st.columns(3)
    r1.plotly_chart(rate_bar(df, "Country", "By country", last_rate), width="stretch")
    r2.plotly_chart(rate_bar(df, "Income_Band", "By household income", last_rate), width="stretch")
    r3.plotly_chart(rate_bar(df, "Age_Band", "By age (as of 2014)", last_rate), width="stretch")
    r4, r5, r6 = st.columns(3)
    r4.plotly_chart(rate_bar(df, "Education", "By education", last_rate), width="stretch")
    r5.plotly_chart(rate_bar(df, "Marital", "By marital status", last_rate), width="stretch")
    r6.plotly_chart(rate_bar(df, "Children", "By children at home", last_rate), width="stretch")

    # ---------------- Spend & channels ----------------
    st.subheader("What acceptors buy, and where")
    product_order = desc_order(df[list(PRODUCTS.values())].mean().rename({v: k for k, v in PRODUCTS.items()}))
    channel_order = desc_order(df[list(CHANNELS.values())].mean().rename({v: k for k, v in CHANNELS.items()}))
    s1, s2 = st.columns(2)
    with s1:
        spend = (df.groupby("Responded")[list(PRODUCTS.values())].mean()
                 .rename(columns={v: k for k, v in PRODUCTS.items()})
                 .reset_index().melt(id_vars="Responded", var_name="Product", value_name="Avg spend"))
        fig = px.bar(spend, x="Avg spend", y="Product", color="Responded", barmode="group",
                     orientation="h", title="Average 2-year spend per customer by product",
                     color_discrete_map={"Accepted last campaign": RESPONDED, "Did not accept": DID_NOT},
                     category_orders={"Product": product_order})
        fig.update_traces(hovertemplate="%{y}: $%{x:,.0f}<extra></extra>")
        fig.update_layout(xaxis_tickprefix="$", xaxis_title=None, yaxis_title=None, legend_title=None,
                          legend=dict(orientation="h", y=-0.15), height=400, margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")
    with s2:
        chan = (df.groupby("Responded")[list(CHANNELS.values())].mean()
                .rename(columns={v: k for k, v in CHANNELS.items()})
                .reset_index().melt(id_vars="Responded", var_name="Channel", value_name="Avg purchases"))
        fig = px.bar(chan, x="Avg purchases", y="Channel", color="Responded", barmode="group",
                     orientation="h", title="Average purchases per customer by channel",
                     color_discrete_map={"Accepted last campaign": RESPONDED, "Did not accept": DID_NOT},
                     category_orders={"Channel": channel_order})
        fig.update_traces(hovertemplate="%{y}: %{x:.1f} purchases<extra></extra>")
        fig.update_layout(xaxis_title=None, yaxis_title=None, legend_title=None,
                          legend=dict(orientation="h", y=-0.15), height=400, margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")

    t1, t2 = st.columns(2)
    with t1:
        total_by_product = (df[list(PRODUCTS.values())].sum().rename(index={v: k for k, v in PRODUCTS.items()})
                            .sort_values(ascending=False))
        fig = px.pie(values=total_by_product.values, names=total_by_product.index, hole=0.55,
                     title="Share of total spend by product")
        fig.update_traces(textinfo="label+percent", sort=True, direction="clockwise",
                          hovertemplate="%{label}: $%{value:,.0f}<extra></extra>")
        fig.update_layout(showlegend=False, height=380, margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")
    with t2:
        cohort = (df.dropna(subset=["Dt_Customer"])
                  .assign(Enrolled=lambda x: x["Dt_Customer"].dt.to_period("Q").dt.start_time)
                  .groupby("Enrolled")["Response"].agg(rate="mean", customers="size").reset_index())
        fig = px.line(cohort, x="Enrolled", y="rate", markers=True, custom_data=["customers"],
                      title="Last-campaign acceptance by enrollment quarter")
        fig.update_traces(line_color=RESPONDED,
                          hovertemplate="%{x|%b %Y}<br>Acceptance: %{y:.1%}<br>Customers: %{customdata[0]:,}<extra></extra>")
        fig.update_layout(yaxis_tickformat=".0%", yaxis_title=None, xaxis_title=None, height=380,
                          margin=dict(t=60))
        st.plotly_chart(fig, width="stretch")

with tab_customers:
    render_customers_tab(df)
with tab_kids:
    render_kids_tab(df)
with tab_diet:
    render_diet_tab(df)
with tab_income:
    render_income_tab(df)

# ---------------- Notes ----------------
with st.expander("Data notes and field definitions"):
    st.markdown(
        f"""
- **Source:** `marketing_data.csv`, {len(df_all):,} customers. "Last campaign" is the `Response` column; campaigns 1–5 are `AcceptedCmp1`–`AcceptedCmp5`.
- **Spend** is the total across the six product columns over the last 2 years. In the channel chart, *Deals* counts purchases made with a discount and overlaps the other channels.
- **Age** is computed as 2014 minus birth year, since the latest enrollment date is June 2014.
- {int(df_all['Income'].isna().sum())} customers have no income recorded; they are left out of the income chart only.
- Marital values "YOLO", "Absurd" and "Alone" (7 customers) are counted as Single; education "2n Cycle" is counted as Master.
- {int(df_all['Complain'].sum())} customers ({df_all['Complain'].mean():.1%}) complained in the last 2 years.
"""
    )
    st.dataframe(load_dictionary(), hide_index=True, width="stretch")

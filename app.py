"""
CCS3133 Information Visualisation – Interactive Dashboard
"Global CO2 Emissions Explorer" – Python Streamlit + Plotly

Run:   pip install -r requirements.txt
       streamlit run app.py
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "processed")

st.set_page_config(page_title="Global CO₂ Emissions Explorer", page_icon="🌍", layout="wide")

# ----------------------------------------------------------------- design tokens (validated palette)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CONTINENTS = ["Asia", "Europe", "North America", "Africa", "South America", "Oceania"]
CCOL = dict(zip(CONTINENTS, SERIES))  # colour follows the entity, never its rank
FUELS = {"coal_co2": "Coal", "oil_co2": "Oil", "gas_co2": "Gas", "cement_co2": "Cement",
         "flaring_co2": "Flaring", "other_industry_co2": "Other industry"}
FCOL = dict(zip(FUELS.values(), SERIES))
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
METRICS = {
    "co2": ("Total CO₂ (million tonnes)", "Mt"),
    "co2_per_capita": ("CO₂ per person (tonnes)", "t"),
    "co2_per_gdp": ("CO₂ per $ of GDP (kg)", "kg/$"),
    "share_global_co2": ("Share of world CO₂ (%)", "%"),
    "energy_per_capita": ("Energy use per person (kWh)", "kWh"),
    "cumulative_co2": ("Cumulative CO₂ since 1750 (Mt)", "Mt"),
}

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem;}
  div[data-testid="stMetric"] {background: rgba(37,125,224,0.06); border-radius: 10px; padding: 10px 14px;}
  .note {color: #666; font-size: 0.85rem;}
</style>""", unsafe_allow_html=True)


def style(fig, height=420, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white",
                      font=dict(family="Inter, Segoe UI, sans-serif", size=13),
                      title=dict(x=0, xanchor="left", font=dict(size=16)),
                      legend=dict(orientation="h", y=-0.18, x=0) if legend else None,
                      showlegend=legend, hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#ececec")
    # log axes: label only powers of ten (1, 10, 100 …) to avoid clutter
    fig.for_each_xaxis(lambda a: a.update(dtick=1, tickformat=",~g") if a.type == "log" else None)
    fig.for_each_yaxis(lambda a: a.update(dtick=1, tickformat=",~g") if a.type == "log" else None)
    return fig


@st.cache_data
def load():
    df = pd.read_csv(os.path.join(DATA, "co2_clean.csv"))
    world = pd.read_csv(os.path.join(DATA, "co2_world.csv"))
    with open(os.path.join(DATA, "quality_report.json")) as f:
        qr = json.load(f)
    dd = pd.read_csv(os.path.join(DATA, "data_dictionary.csv"))
    return df, world, qr, dd


df, world, qr, dd = load()
YMIN, YMAX = int(df.year.min()), int(df.year.max())

# ================================================================= SIDEBAR: navigation + filters
st.sidebar.title("🌍 CO₂ Explorer")
page = st.sidebar.radio("Navigate", ["Overview", "Trends over time", "Country comparison",
                                     "Wealth, energy & emissions", "Data quality & data"],
                        help="Choose a page. The filters below apply to every page.")
st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
year_range = st.sidebar.slider("Year range", YMIN, YMAX, (YMIN, YMAX))
snap_year = st.sidebar.select_slider("Snapshot year (maps, rankings)", options=list(range(YMIN, YMAX + 1)),
                                     value=year_range[1])
conts = st.sidebar.multiselect("Continent", CONTINENTS, default=CONTINENTS)
metric = st.sidebar.selectbox("Metric", list(METRICS), format_func=lambda k: METRICS[k][0])
default_c = [c for c in ["China", "United States", "India", "Malaysia", "Germany"] if c in df.country.values]
st.sidebar.markdown("---")
st.sidebar.caption("Data: Our World in Data – CO₂ and Greenhouse Gas Emissions (Global Carbon Project, "
                   "Energy Institute, Maddison Project). Cleaned for 1990–2024, 220 countries.")

if not conts:
    st.warning("Select at least one continent in the sidebar to see the charts.")
    st.stop()

f = df[df.continent.isin(conts) & df.year.between(*year_range)]
snap = df[df.continent.isin(conts) & (df.year == snap_year)]
mlabel, munit = METRICS[metric]

# ================================================================= PAGE 1: OVERVIEW
if page == "Overview":
    st.title("Global CO₂ Emissions Explorer")
    st.markdown("Who emits the most carbon dioxide, how is that changing, and how does it relate to wealth "
                "and energy use? Use the **sidebar** to filter by year and continent.")

    w = world.set_index("year")
    y0, y1 = year_range
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"World CO₂, {y1}", f"{w.loc[y1, 'co2'] / 1000:.1f} Gt",
              f"{(w.loc[y1, 'co2'] / w.loc[y0, 'co2'] - 1) * 100:+.1f}% since {y0}", delta_color="inverse")
    k2.metric(f"CO₂ per person, {y1}", f"{w.loc[y1, 'co2_per_capita']:.2f} t",
              f"{w.loc[y1, 'co2_per_capita'] - w.loc[y0, 'co2_per_capita']:+.2f} t since {y0}",
              delta_color="inverse")
    sel_total = snap.co2.sum()
    k3.metric(f"Selected continents, {snap_year}", f"{sel_total / 1000:.1f} Gt",
              f"{sel_total / w.loc[snap_year, 'co2'] * 100:.0f}% of world", delta_color="off", delta_arrow="off",
              help="Sum of the selected countries. Below 100% because international aviation and shipping are not assigned to countries.")
    top1 = snap.nlargest(1, "co2")
    k4.metric(f"Largest emitter, {snap_year}", top1.country.iloc[0] if len(top1) else "–",
              f"{top1.share_global_co2.iloc[0]:.1f}% of world" if len(top1) else None, delta_color="off", delta_arrow="off")

    c1, c2 = st.columns([3, 2])
    with c1:
        m = snap.dropna(subset=[metric])
        fig = px.choropleth(m, locations="iso_code", color=metric, hover_name="country",
                            hover_data={"iso_code": False, metric: ":,.2f", "continent": True},
                            color_continuous_scale=BLUES,
                            range_color=(0, m[metric].quantile(0.95)) if len(m) else None,
                            labels={metric: munit})
        fig.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth",
                        bgcolor="rgba(0,0,0,0)")
        fig.update_layout(title=f"{mlabel} by country, {snap_year}")
        st.plotly_chart(style(fig, 430, legend=False), width="stretch")
        st.markdown('<p class="note">Colour capped at the 95th percentile so extreme values do not wash out '
                    'the map. Hover a country for its exact value.</p>', unsafe_allow_html=True)
    with c2:
        fuel = world[world.year == snap_year][list(FUELS)].T.reset_index()
        fuel.columns = ["source", "value"]
        fuel["source"] = fuel.source.map(FUELS)
        fig = px.pie(fuel, names="source", values="value", hole=0.55, color="source", color_discrete_map=FCOL)
        fig.update_traces(textinfo="percent", sort=False, textposition="inside", insidetextorientation="horizontal", marker=dict(line=dict(color="white", width=2)),
                          hovertemplate="%{label}: %{value:,.0f} Mt (%{percent})<extra></extra>")
        fig.update_layout(title=f"World CO₂ by source, {snap_year}")
        st.plotly_chart(style(fig, 430), width="stretch")

    st.subheader("Key findings")
    st.markdown(f"""
- World CO₂ rose from **{w.loc[1990, 'co2'] / 1000:.1f} Gt in 1990 to {w.loc[YMAX, 'co2'] / 1000:.1f} Gt in {YMAX}**
  (+{(w.loc[YMAX, 'co2'] / w.loc[1990, 'co2'] - 1) * 100:.0f}%). The only clear falls were the 2009 financial crisis and 2020 (COVID-19).
- **Coal** is still the largest single source; gas emissions more than doubled since 1990.
- Emissions shifted to **Asia** (about 62% of the 2024 country total), while Europe's fell by about 40%.
- CO₂ per person rises almost one-for-one with GDP per person (log–log slope ≈ 1.05, r ≈ 0.91).
- 41 countries cut CO₂ while growing their economy (1990–2022) – evidence that **decoupling** is possible.
""")

# ================================================================= PAGE 2: TRENDS
elif page == "Trends over time":
    st.title("Trends over time")
    c1, c2 = st.columns(2)
    with c1:
        ct = f.groupby(["year", "continent"]).co2.sum().reset_index()
        ct["co2"] = ct.co2 / 1000
        fig = px.line(ct, x="year", y="co2", color="continent", color_discrete_map=CCOL,
                      category_orders={"continent": CONTINENTS},
                      labels={"co2": "CO₂ (Gt)", "year": "Year", "continent": "Continent"})
        fig.update_traces(line_width=2.5, hovertemplate="%{y:.2f} Gt")
        fig.update_layout(title="CO₂ emissions by continent", hovermode="x unified")
        st.plotly_chart(style(fig), width="stretch")
    with c2:
        wf = world[world.year.between(*year_range)][["year"] + list(FUELS)].melt("year", var_name="source",
                                                                                 value_name="mt")
        wf["source"] = wf.source.map(FUELS)
        wf["gt"] = wf.mt / 1000
        fig = px.area(wf, x="year", y="gt", color="source", color_discrete_map=FCOL,
                      category_orders={"source": list(FUELS.values())},
                      labels={"gt": "CO₂ (Gt)", "year": "Year", "source": "Source"})
        fig.update_traces(line_width=0.5, hovertemplate="%{y:.2f} Gt")
        fig.update_layout(title="World CO₂ by source (stacked)", hovermode="x unified")
        st.plotly_chart(style(fig), width="stretch")

    st.subheader("Compare countries")
    picks = st.multiselect("Countries to compare", sorted(df.country.unique()), default=default_c,
                           max_selections=8, help="Up to 8 countries so the colours stay distinguishable.")
    if picks:
        cc = df[df.country.isin(picks) & df.year.between(*year_range)]
        cmap = dict(zip(picks, SERIES))
        fig = px.line(cc, x="year", y=metric, color="country", color_discrete_map=cmap,
                      labels={metric: mlabel, "year": "Year", "country": "Country"})
        fig.update_traces(line_width=2.5)
        fig.update_layout(title=f"{mlabel}: selected countries", hovermode="x unified")
        st.plotly_chart(style(fig, 440), width="stretch")
        st.caption("Change the metric in the sidebar (e.g. per person vs total) – the ranking of countries "
                   "changes a lot depending on the metric.")

# ================================================================= PAGE 3: COUNTRY COMPARISON
elif page == "Country comparison":
    st.title("Country comparison")
    n = st.slider("Number of countries to show", 5, 25, 10)
    c1, c2 = st.columns([3, 2])
    with c1:
        top = snap.dropna(subset=[metric]).nlargest(n, metric).sort_values(metric)
        fig = px.bar(top, x=metric, y="country", orientation="h", color="continent", color_discrete_map=CCOL,
                     category_orders={"continent": CONTINENTS},
                     labels={metric: mlabel, "country": "", "continent": "Continent"},
                     hover_data={metric: ":,.2f", "population": ":,.0f"})
        fig.update_traces(marker_line_width=0)
        fig.update_layout(title=f"Top {n} countries – {mlabel}, {snap_year}",
                          yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(style(fig, 30 * n + 160), width="stretch")
    with c2:
        b = snap.dropna(subset=["co2_per_capita"])
        b = b[b.co2_per_capita > 0]
        fig = px.box(b, x="continent", y="co2_per_capita", color="continent", color_discrete_map=CCOL,
                     category_orders={"continent": CONTINENTS}, points="outliers", hover_name="country",
                     log_y=True, labels={"co2_per_capita": "CO₂ per person (t, log)", "continent": ""})
        fig.update_layout(title=f"Spread of CO₂ per person, {snap_year}")
        st.plotly_chart(style(fig, 30 * n + 160, legend=False), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        h = snap.dropna(subset=["co2_per_capita"])
        fig = px.histogram(h, x="co2_per_capita", nbins=40, color_discrete_sequence=[SERIES[0]],
                           labels={"co2_per_capita": "CO₂ per person (tonnes)"})
        fig.update_traces(marker_line_color="white", marker_line_width=1)
        fig.add_vline(x=h.co2_per_capita.median(), line_dash="dash", line_color="#191919",
                      annotation_text=f"median {h.co2_per_capita.median():.1f} t", annotation_position="top right")
        fig.update_layout(title=f"Distribution of CO₂ per person, {snap_year}", yaxis_title="Countries")
        st.plotly_chart(style(fig, 380, legend=False), width="stretch")
    with c4:
        lv = snap.emission_level.value_counts().reindex(
            ["Very low (<1 t)", "Low (1–5 t)", "Medium (5–10 t)", "High (10–20 t)", "Very high (>20 t)"]).fillna(0)
        fig = px.bar(x=lv.index, y=lv.values, color_discrete_sequence=[SERIES[0]],
                     labels={"x": "CO₂ per person band", "y": "Countries"}, text=lv.values.astype(int))
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(title=f"Countries per emission band, {snap_year}", yaxis_range=[0, lv.max() * 1.15])
        st.plotly_chart(style(fig, 380, legend=False), width="stretch")

# ================================================================= PAGE 4: WEALTH / ENERGY
elif page == "Wealth, energy & emissions":
    st.title("Wealth, energy & emissions")
    gy = min(snap_year, 2022)
    if snap_year > 2022:
        st.info("GDP data ends in 2022 in the source, so this page uses 2022 when a later year is selected.")
    s = df[df.continent.isin(conts) & (df.year == gy)].dropna(subset=["gdp_per_capita", "co2_per_capita"])
    s = s[s.co2_per_capita > 0]
    fig = px.scatter(s, x="gdp_per_capita", y="co2_per_capita", size="population", color="continent",
                     symbol="continent", color_discrete_map=CCOL, category_orders={"continent": CONTINENTS},
                     hover_name="country", log_x=True, log_y=True, size_max=55, trendline="ols",
                     trendline_options=dict(log_x=True, log_y=True), trendline_scope="overall",
                     trendline_color_override="#191919",
                     labels={"gdp_per_capita": "GDP per person (int.-$, log)",
                             "co2_per_capita": "CO₂ per person (t, log)", "continent": "Continent"})
    fig.update_traces(marker=dict(line=dict(width=1, color="white"), opacity=0.8), selector=dict(mode="markers"))
    fig.update_layout(title=f"GDP per person vs CO₂ per person, {gy} (bubble size = population)")
    st.plotly_chart(style(fig, 520), width="stretch")
    r = np.corrcoef(np.log10(s.gdp_per_capita), np.log10(s.co2_per_capita))[0, 1] if len(s) > 2 else np.nan
    st.markdown(f"**Pearson r (log–log) = {r:.2f}** across {len(s)} countries. Countries *below* the line "
                "emit less than expected for their income (e.g. Switzerland, Sweden); countries *above* it "
                "are typically fossil-fuel producers.")

    c1, c2 = st.columns(2)
    with c1:
        e = snap.dropna(subset=["energy_per_capita", "co2_per_capita"])
        e = e[(e.energy_per_capita > 0) & (e.co2_per_capita > 0)]
        fig = px.scatter(e, x="energy_per_capita", y="co2_per_capita", color="continent", symbol="continent",
                         color_discrete_map=CCOL, category_orders={"continent": CONTINENTS}, hover_name="country",
                         log_x=True, log_y=True,
                         labels={"energy_per_capita": "Energy per person (kWh, log)",
                                 "co2_per_capita": "CO₂ per person (t, log)", "continent": "Continent"})
        fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
        fig.update_layout(title=f"Energy use vs CO₂ per person, {snap_year}")
        st.plotly_chart(style(fig, 430), width="stretch")
    with c2:
        cv = {"gdp_per_capita": "GDP/person", "co2_per_capita": "CO₂/person", "energy_per_capita": "Energy/person",
              "co2_per_gdp": "CO₂/GDP", "population": "Population", "co2": "Total CO₂", "methane": "Methane"}
        cm = df[df.continent.isin(conts) & (df.year == gy)][list(cv)].rename(columns=cv).corr("spearman")
        fig = px.imshow(cm, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale=["#ec4647", "#efefef", "#257de0"])
        fig.update_layout(title=f"Spearman correlation, {gy}")
        st.plotly_chart(style(fig, 430, legend=False), width="stretch")

# ================================================================= PAGE 5: DATA QUALITY & DATA
else:
    st.title("Data quality & data")
    a, b, c, d = st.columns(4)
    a.metric("Raw records", f"{qr['raw_shape']['records']:,}", f"{qr['raw_shape']['variables']} variables",
             delta_color="off", delta_arrow="off")
    b.metric("Clean records", f"{qr['clean_shape']['records']:,}", f"{qr['clean_shape']['variables']} variables",
             delta_color="off", delta_arrow="off")
    c.metric("Countries", qr["clean_shape"]["countries"], f"{qr['window']['years'][0]}–{qr['window']['years'][1]}",
             delta_color="off", delta_arrow="off")
    d.metric("Aggregate rows removed", f"{qr['invalid_observations']['aggregate_rows_removed']:,}",
             "regions / income groups", delta_color="off", delta_arrow="off")

    st.subheader("Pre-processing steps")
    st.table(pd.DataFrame([
        ["Missing values", "Rows without CO₂ dropped; ≤3-year gaps in population/GDP/energy interpolated; "
                           "other gaps left missing (never set to 0)."],
        ["Duplicate records", f"{qr['duplicates']['exact_duplicate_rows']} exact duplicates, "
                              f"{qr['duplicates']['duplicate_country_year_keys']} duplicate country-year keys."],
        ["Incorrect values", "Checked negatives, shares outside 0–100 %, per-capita vs total/population, "
                             "fuel parts vs total. Only rounding differences found (micro-states)."],
        ["Inconsistent formats", "Trimmed names, upper-case ISO codes, integer years; Kosovo given code XKX."],
        ["Outliers", f"IQR rule on CO₂ per person (upper fence {qr['outliers']['upper_fence']:.1f} t): "
                     f"{qr['outliers']['outlier_rows']} rows in {qr['outliers']['outlier_countries']} countries – "
                     "genuine (oil/gas states), kept and flagged; log scales used."],
        ["Invalid observations", "Regional/income aggregates removed (would double count); Kuwait 1991 "
                                 "(oil-well fires) and Antarctica removed."],
    ], columns=["Check", "What we found / did"]))

    st.subheader("Data dictionary")
    st.dataframe(dd, width="stretch", hide_index=True)

    st.subheader("Filtered data (table view of every chart)")
    cols = ["country", "continent", "year", "population", "gdp_per_capita", "co2", "co2_per_capita",
            "share_global_co2", "coal_co2", "oil_co2", "gas_co2", "energy_per_capita"]
    st.dataframe(f[cols].sort_values(["year", "co2"], ascending=[False, False]), width="stretch",
                 hide_index=True, height=360)
    st.download_button("⬇️ Download filtered data (CSV)", f[cols].to_csv(index=False).encode(),
                       "co2_filtered.csv", "text/csv")

"""
CCS3133 Information Visualisation – Project
Step 2: Exploratory Data Analysis (EDA) and static visualisations for the report.

Run from the project root:  python src/eda.py      (after src/preprocess.py)
Outputs: figures/*.png  and  reports/eda_*.csv / reports/eda_findings.json
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
REP = os.path.join(ROOT, "reports")
os.makedirs(FIG, exist_ok=True)
os.makedirs(REP, exist_ok=True)

df = pd.read_csv(os.path.join(ROOT, "data", "processed", "co2_clean.csv"))
world = pd.read_csv(os.path.join(ROOT, "data", "processed", "co2_world.csv"))
RAW = os.path.join(ROOT, "data", "raw", "owid-co2-data.csv")
if not os.path.exists(RAW):
    raise SystemExit("Run python src/preprocess.py first: it downloads the raw dataset.")
raw = pd.read_csv(RAW)
LAST = int(df.year.max())          # 2024
GDP_LAST = int(df.dropna(subset=["gdp"]).year.max())  # 2022

# ---- Palette (validated categorical order, fixed – colour follows the entity) ----
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CONTINENTS = ["Asia", "Europe", "North America", "Africa", "South America", "Oceania"]
CCOL = dict(zip(CONTINENTS, SERIES))
FUELS = ["coal_co2", "oil_co2", "gas_co2", "cement_co2", "flaring_co2", "other_industry_co2"]
FUEL_NAMES = {"coal_co2": "Coal", "oil_co2": "Oil", "gas_co2": "Gas", "cement_co2": "Cement",
              "flaring_co2": "Flaring", "other_industry_co2": "Other industry"}
FCOL = dict(zip(FUELS, SERIES))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_SEQ = "#257de0"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


findings = {}

# =============================================================== Data quality figure
miss_raw = raw.isna().mean().mul(100)
kept = ["population", "gdp", "co2", "co2_per_capita", "coal_co2", "oil_co2", "gas_co2", "cement_co2",
        "flaring_co2", "primary_energy_consumption", "methane", "total_ghg", "consumption_co2"]
mclean = df[kept].isna().mean().mul(100)
m = pd.DataFrame({"Raw dataset (1750–2025, all entities)": miss_raw[kept],
                  f"Clean dataset (1990–{LAST}, countries)": mclean}).sort_values(
    "Raw dataset (1750–2025, all entities)")
fig, ax = plt.subplots(figsize=(8, 5.2))
y = np.arange(len(m))
ax.barh(y + 0.2, m.iloc[:, 0], height=0.38, color="#b6d5f8", label=m.columns[0])
ax.barh(y - 0.2, m.iloc[:, 1], height=0.38, color=BLUE_SEQ, label=m.columns[1])
ax.set_yticks(y, m.index)
ax.xaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_xlabel("Missing values (% of rows)")
ax.set_title("Figure 1. Missing values before and after pre-processing", loc="left")
ax.legend(loc="lower right")
ax.grid(axis="y", visible=False)
save(fig, "fig01_missing_values.png")
findings["missing_pct_raw"] = miss_raw[kept].round(1).to_dict()
findings["missing_pct_clean"] = mclean.round(1).to_dict()

# =============================================================== Descriptive statistics
num = ["population", "gdp_per_capita", "co2", "co2_per_capita", "co2_per_gdp", "energy_per_capita",
       "share_global_co2", "methane", "co2_growth_prct"]
latest = df[df.year == LAST]
desc = df[num].describe().T
desc["median"] = df[num].median()
desc["skewness"] = df[num].skew()
desc["kurtosis"] = df[num].kurt()
desc["missing_%"] = df[num].isna().mean() * 100
desc = desc[["count", "mean", "std", "min", "25%", "median", "75%", "max", "skewness", "kurtosis", "missing_%"]]
desc.round(3).to_csv(os.path.join(REP, "eda_descriptive_statistics.csv"))
findings["descriptive"] = desc.round(2).to_dict(orient="index")

# Frequency analysis
freq_cont = latest.continent.value_counts()
freq_level = df[df.year.isin([1990, LAST])].groupby(["year", "emission_level"], observed=False).size().unstack(0)
order = ["Very low (<1 t)", "Low (1–5 t)", "Medium (5–10 t)", "High (10–20 t)", "Very high (>20 t)"]
freq_level = freq_level.reindex(order)
freq_cont.to_csv(os.path.join(REP, "eda_frequency_continent.csv"))
freq_level.to_csv(os.path.join(REP, "eda_frequency_emission_level.csv"))
findings["freq_continent_latest"] = freq_cont.to_dict()
findings["freq_emission_level"] = {str(k): v for k, v in freq_level.to_dict().items()}

# =============================================================== Fig 2: Histogram (distribution)
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
v = latest.co2_per_capita.dropna()
axs[0].hist(v, bins=30, color=BLUE_SEQ, edgecolor="white", linewidth=1)
axs[0].set_title("Raw scale", loc="left", fontsize=11)
axs[0].set_xlabel("CO₂ per person (tonnes)")
axs[0].set_ylabel("Number of countries")
axs[0].axvline(v.median(), color=TEXT, lw=1, ls="--")
axs[0].text(v.median(), axs[0].get_ylim()[1] * 0.92, f"  median {v.median():.1f} t", color=TEXT, fontsize=9)
axs[1].hist(np.log10(v[v > 0]), bins=30, color=BLUE_SEQ, edgecolor="white", linewidth=1)
axs[1].set_title("Log₁₀ scale", loc="left", fontsize=11)
axs[1].set_xlabel("log₁₀ CO₂ per person")
fig.suptitle(f"Figure 2. Distribution of CO₂ emissions per person, {LAST} (n = {len(v)} countries)",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "fig02_histogram_per_capita.png")
sh_raw = stats.shapiro(v)
sh_log = stats.shapiro(np.log10(v[v > 0]))
findings["distribution_latest"] = {
    "n": int(len(v)), "mean": round(v.mean(), 2), "median": round(v.median(), 2),
    "skew_raw": round(float(v.skew()), 2), "skew_log": round(float(np.log10(v[v > 0]).skew()), 2),
    "shapiro_p_raw": float(sh_raw.pvalue), "shapiro_p_log": float(sh_log.pvalue)}

# =============================================================== Fig 3: Box plot by continent
fig, ax = plt.subplots(figsize=(9, 4.6))
data = [latest.loc[latest.continent == c, "co2_per_capita"].dropna() for c in CONTINENTS]
bp = ax.boxplot(data, orientation="vertical", patch_artist=True, widths=0.55, showfliers=True,
                medianprops=dict(color=TEXT, lw=1.5),
                flierprops=dict(marker="o", markersize=4, markerfacecolor="white", markeredgecolor=TEXT2))
for patch, c in zip(bp["boxes"], CONTINENTS):
    patch.set_facecolor(CCOL[c]); patch.set_alpha(0.85); patch.set_edgecolor("white")
ax.set_xticks(range(1, len(CONTINENTS) + 1), [f"{c}\n(n={len(d)})" for c, d in zip(CONTINENTS, data)])
ax.set_yscale("log")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:g}"))
ax.set_ylabel("CO₂ per person (tonnes, log scale)")
ax.set_title(f"Figure 3. CO₂ per person by continent, {LAST} – box plot with outliers", loc="left")
ax.grid(axis="x", visible=False)
save(fig, "fig03_boxplot_continent.png")
kw = stats.kruskal(*[d for d in data if len(d) > 0])
findings["boxplot_continent"] = {
    c: {"median": round(float(d.median()), 2), "IQR": round(float(d.quantile(.75) - d.quantile(.25)), 2)}
    for c, d in zip(CONTINENTS, data)}
findings["kruskal_wallis_continent"] = {"H": round(float(kw.statistic), 2), "p": float(kw.pvalue)}

# =============================================================== Fig 4: Scatter GDP vs CO2 per capita
s = df[df.year == GDP_LAST].dropna(subset=["gdp_per_capita", "co2_per_capita"])
s = s[s.co2_per_capita > 0]
fig, ax = plt.subplots(figsize=(9, 5.6))
markers = dict(zip(CONTINENTS, ["o", "s", "^", "D", "v", "P"]))
for c in CONTINENTS:
    d = s[s.continent == c]
    ax.scatter(d.gdp_per_capita, d.co2_per_capita, s=np.clip(d.population / 4e6, 12, 400),
               color=CCOL[c], marker=markers[c], alpha=0.75, edgecolor="white", linewidth=0.8, label=c)
ax.set_xscale("log"); ax.set_yscale("log")
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:g}"))
lx, ly = np.log10(s.gdp_per_capita), np.log10(s.co2_per_capita)
slope, intercept, r, p, se = stats.linregress(lx, ly)
xs = np.linspace(lx.min(), lx.max(), 50)
ax.plot(10 ** xs, 10 ** (intercept + slope * xs), color=TEXT, lw=1.5, ls="--")
ax.text(0.98, 0.04, f"Dashed line: log–log fit, slope = {slope:.2f}, r = {r:.2f}", transform=ax.transAxes,
        ha="right", fontsize=9, color=TEXT)
for name in ["United States", "China", "India", "Qatar", "Malaysia", "Switzerland"]:
    row = s[s.country == name]
    if len(row):
        ax.annotate(name, (row.gdp_per_capita.iloc[0], row.co2_per_capita.iloc[0]), fontsize=8.5,
                    color=TEXT, xytext=(5, 4), textcoords="offset points")
ax.set_xlabel("GDP per person (international $, log scale)")
ax.set_ylabel("CO₂ per person (tonnes, log scale)")
ax.set_title(f"Figure 4. Richer countries emit more per person ({GDP_LAST}; bubble = population)", loc="left")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker=markers[c], ls="", color=CCOL[c], markersize=8, label=c) for c in CONTINENTS],
          title="Continent", loc="upper left")
save(fig, "fig04_scatter_gdp_co2.png")
findings["scatter_gdp_co2"] = {"year": GDP_LAST, "n": int(len(s)), "slope_loglog": round(slope, 3),
                               "r_loglog": round(r, 3), "p": float(p),
                               "spearman_rho": round(float(stats.spearmanr(s.gdp_per_capita,
                                                                           s.co2_per_capita)[0]), 3)}

# =============================================================== Fig 5: Correlation heatmap
corr_vars = {"gdp_per_capita": "GDP per person", "co2_per_capita": "CO₂ per person",
             "energy_per_capita": "Energy per person", "co2_per_gdp": "CO₂ per GDP",
             "population": "Population", "co2": "Total CO₂", "methane": "Methane",
             "co2_growth_prct": "CO₂ growth %"}
cd = df[df.year == GDP_LAST][list(corr_vars)].rename(columns=corr_vars)
corr = cd.corr(method="spearman")
corr_p = cd.corr(method="pearson")
corr.round(3).to_csv(os.path.join(REP, "eda_correlation_spearman.csv"))
corr_p.round(3).to_csv(os.path.join(REP, "eda_correlation_pearson.csv"))
from matplotlib.colors import LinearSegmentedColormap
div = LinearSegmentedColormap.from_list("bwr_soft", ["#ec4647", "#efefef", "#257de0"])
fig, ax = plt.subplots(figsize=(7.6, 6.2))
im = ax.imshow(corr, cmap=div, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right")
ax.set_yticks(range(len(corr)), corr.index)
ax.grid(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        val = corr.iloc[i, j]
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.5,
                color="white" if abs(val) > 0.7 else TEXT)
cb = fig.colorbar(im, ax=ax, fraction=0.04)
cb.set_label("Spearman ρ")
ax.set_title(f"Figure 5. Spearman correlation matrix ({GDP_LAST}, countries)", loc="left")
save(fig, "fig05_correlation_heatmap.png")
findings["correlation_spearman"] = corr.round(2).to_dict()

# =============================================================== Fig 6: Line chart – world CO2 by fuel
w = world.set_index("year")
fig, ax = plt.subplots(figsize=(9, 4.8))
for f in ["coal_co2", "oil_co2", "gas_co2", "cement_co2", "flaring_co2"]:
    ax.plot(w.index, w[f] / 1000, color=FCOL[f], lw=2)
    ax.text(w.index.max() + 0.5, w[f].iloc[-1] / 1000, FUEL_NAMES[f], va="center", fontsize=9, color=TEXT)
ax.set_xlim(1990, LAST + 4)
ax.set_xticks(range(1990, LAST + 1, 5))
ax.set_ylabel("Billion tonnes CO₂ (Gt)")
ax.set_title(f"Figure 6. World CO₂ emissions by source, 1990–{LAST}", loc="left")
ax.axvspan(2008, 2009, color="#efefef"); ax.text(2008.1, 15.5, "GFC", fontsize=8, color=TEXT2)
ax.axvspan(2020, 2020.9, color="#efefef"); ax.text(2019.4, 15.5, "COVID", fontsize=8, color=TEXT2)
save(fig, "fig06_line_world_by_fuel.png")
findings["world"] = {
    "co2_1990_gt": round(w.loc[1990, "co2"] / 1000, 2), f"co2_{LAST}_gt": round(w.loc[LAST, "co2"] / 1000, 2),
    "pct_change": round((w.loc[LAST, "co2"] / w.loc[1990, "co2"] - 1) * 100, 1),
    "covid_2020_change_pct": round(float(w.loc[2020, "co2_growth_prct"]), 1),
    "coal_change_pct": round((w.loc[LAST, "coal_co2"] / w.loc[1990, "coal_co2"] - 1) * 100, 1),
    "gas_change_pct": round((w.loc[LAST, "gas_co2"] / w.loc[1990, "gas_co2"] - 1) * 100, 1),
    "oil_change_pct": round((w.loc[LAST, "oil_co2"] / w.loc[1990, "oil_co2"] - 1) * 100, 1),
    "pop_1990_bn": round(w.loc[1990, "population"] / 1e9, 2), f"pop_{LAST}_bn": round(w.loc[LAST, "population"] / 1e9, 2),
    "pc_1990": round(w.loc[1990, "co2_per_capita"], 2), f"pc_{LAST}": round(w.loc[LAST, "co2_per_capita"], 2),
}

# =============================================================== Fig 7: Bar chart – top 10 emitters
top = latest.nlargest(10, "co2").sort_values("co2")
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.barh(top.country, top.co2, color=BLUE_SEQ, height=0.65)
for yv, (val, sh) in enumerate(zip(top.co2, top.share_global_co2)):
    ax.text(val, yv, f"  {val:,.0f} Mt ({sh:.1f}%)", va="center", fontsize=9, color=TEXT)
ax.set_xlabel("CO₂ emissions (million tonnes)")
ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
ax.set_xlim(0, top.co2.max() * 1.25)
ax.set_title(f"Figure 7. Top 10 CO₂-emitting countries, {LAST} (share of world in brackets)", loc="left")
ax.grid(axis="y", visible=False)
save(fig, "fig07_bar_top10.png")
findings["top10"] = top.sort_values("co2", ascending=False)[["country", "co2", "share_global_co2",
                                                             "co2_per_capita"]].round(2).to_dict(orient="records")
findings["top10_share_total"] = round(float(top.share_global_co2.sum()), 1)

# =============================================================== Fig 8: Donut – fuel mix (world, latest)
fm = w.loc[LAST, FUELS].astype(float)
fig, ax = plt.subplots(figsize=(6.4, 5))
wedges, _ = ax.pie(fm, colors=[FCOL[f] for f in FUELS], startangle=90, counterclock=False,
                   wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2))
ax.text(0, 0, f"{fm.sum()/1000:.1f} Gt\nCO₂", ha="center", va="center", fontsize=13, fontweight="bold")
ax.legend(wedges, [f"{FUEL_NAMES[f]} – {v / fm.sum() * 100:.1f}%" for f, v in fm.items()],
          loc="center left", bbox_to_anchor=(1, 0.5))
ax.set_title(f"Figure 8. World CO₂ by source, {LAST}", loc="left")
save(fig, "fig08_donut_fuel_mix.png")
findings["fuel_share_latest_pct"] = (fm / fm.sum() * 100).round(1).rename(FUEL_NAMES).to_dict()

# =============================================================== Fig 9: Frequency – emission levels
fig, ax = plt.subplots(figsize=(9, 4.4))
x = np.arange(len(order))
ax.bar(x - 0.2, freq_level[1990], width=0.38, color="#b6d5f8", label="1990")
ax.bar(x + 0.2, freq_level[LAST], width=0.38, color=BLUE_SEQ, label=str(LAST))
for xi, (a, b) in enumerate(zip(freq_level[1990], freq_level[LAST])):
    ax.text(xi - 0.2, a, f"{a}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
    ax.text(xi + 0.2, b, f"{b}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
ax.set_xticks(x, order)
ax.set_ylabel("Number of countries")
ax.set_title("Figure 9. Frequency of countries by CO₂-per-person band, 1990 vs " + str(LAST), loc="left")
ax.legend()
ax.grid(axis="x", visible=False)
save(fig, "fig09_frequency_levels.png")

# =============================================================== Fig 10: Line – continents over time
ct = df.groupby(["year", "continent"]).co2.sum().unstack()[CONTINENTS] / 1000
fig, ax = plt.subplots(figsize=(9, 4.8))
label_y = {"Africa": 2.4, "South America": 1.2, "Oceania": 0.0}
for c in CONTINENTS:
    ax.plot(ct.index, ct[c], color=CCOL[c], lw=2)
    ax.text(LAST + 0.5, label_y.get(c, ct[c].iloc[-1]), c, va="center", fontsize=9, color=TEXT)
ax.set_xlim(1990, LAST + 7)
ax.set_xticks(range(1990, LAST + 1, 5))
ax.set_ylabel("Billion tonnes CO₂ (Gt)")
ax.set_title(f"Figure 10. CO₂ emissions by continent, 1990–{LAST}", loc="left")
save(fig, "fig10_line_continents.png")
findings["continent_change"] = {c: {"1990": round(ct.loc[1990, c], 2), str(LAST): round(ct.loc[LAST, c], 2),
                                    "pct": round((ct.loc[LAST, c] / ct.loc[1990, c] - 1) * 100, 1)}
                                for c in CONTINENTS}
asia_share = ct.loc[LAST, "Asia"] / ct.loc[LAST].sum() * 100
findings["asia_share_latest_pct"] = round(asia_share, 1)

# Decoupling: countries whose CO2 fell while GDP rose (1990 -> GDP_LAST)
a = df[df.year == 1990].set_index("country")[["co2", "gdp"]]
b = df[df.year == GDP_LAST].set_index("country")[["co2", "gdp"]]
j = a.join(b, lsuffix="_0", rsuffix="_1").dropna()
dec = j[(j.co2_1 < j.co2_0) & (j.gdp_1 > j.gdp_0)]
findings["decoupled_countries"] = {"n": int(len(dec)), "of": int(len(j)),
                                   "examples": sorted(dec.index.tolist())[:40]}

# Malaysia (local context)
my = df[df.country == "Malaysia"].set_index("year")
findings["malaysia"] = {"co2_1990": round(my.loc[1990, "co2"], 1), f"co2_{LAST}": round(my.loc[LAST, "co2"], 1),
                        "pc_1990": round(my.loc[1990, "co2_per_capita"], 2),
                        f"pc_{LAST}": round(my.loc[LAST, "co2_per_capita"], 2),
                        "rank_latest": int(latest.co2.rank(ascending=False)[latest.country == "Malaysia"].iloc[0])}

with open(os.path.join(REP, "eda_findings.json"), "w") as fh:
    json.dump(findings, fh, indent=2, default=float)
print(json.dumps({k: findings[k] for k in ["distribution_latest", "kruskal_wallis_continent", "scatter_gdp_co2",
                                           "world", "top10_share_total", "fuel_share_latest_pct",
                                           "continent_change", "asia_share_latest_pct", "malaysia",
                                           "freq_emission_level", "freq_continent_latest", "boxplot_continent"]},
                 indent=1, default=float))
print("decoupled", findings["decoupled_countries"]["n"], findings["decoupled_countries"]["of"])

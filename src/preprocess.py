"""
CCS3133 Information Visualisation – Project
Step 1: Data profiling and pre-processing of the Our World in Data (OWID) CO2 dataset.

Run from the project root:  python src/preprocess.py
Outputs:
  data/processed/co2_clean.csv          – clean country-level panel used by EDA + dashboard
  data/processed/co2_world.csv          – World aggregate series (for global trend charts)
  data/processed/data_dictionary.csv    – variable descriptions, data types, measurement levels
  data/processed/quality_report.json    – every data-quality check and what was done about it
"""
import json
import os

import numpy as np
import pandas as pd
import pycountry_convert as pc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "owid-co2-data.csv")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)

START_YEAR, END_YEAR = 1990, 2024  # analysis window (see quality report for why)

# Variables kept for analysis (subset of the 79 raw variables)
KEEP = [
    "country", "iso_code", "year", "population", "gdp",
    "co2", "co2_per_capita", "co2_per_gdp", "co2_growth_prct",
    "coal_co2", "oil_co2", "gas_co2", "cement_co2", "flaring_co2", "other_industry_co2",
    "share_global_co2", "cumulative_co2",
    "primary_energy_consumption", "energy_per_capita",
    "methane", "nitrous_oxide", "total_ghg",
    "consumption_co2", "temperature_change_from_co2",
]

report = {}

# The raw file (~15 MB) is not stored in the repository; download it on first run.
RAW_URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
if not os.path.exists(RAW):
    import urllib.request
    os.makedirs(os.path.dirname(RAW), exist_ok=True)
    print("Downloading raw OWID dataset ...")
    urllib.request.urlretrieve(RAW_URL, RAW)

# ---------------------------------------------------------------- 1. Load + profile
raw = pd.read_csv(RAW)
report["raw_shape"] = {"records": int(raw.shape[0]), "variables": int(raw.shape[1])}
report["raw_year_range"] = [int(raw.year.min()), int(raw.year.max())]
report["raw_entities"] = int(raw.country.nunique())
miss = raw.isna().mean().sort_values(ascending=False) * 100
report["raw_missing_pct_overall"] = round(float(raw.isna().values.mean() * 100), 2)
report["raw_missing_pct_top10"] = miss.head(10).round(2).to_dict()

df = raw.copy()

# ---------------------------------------------------------------- 2. Inconsistent formats
df["country"] = df["country"].astype(str).str.strip()
df["iso_code"] = df["iso_code"].astype("string").str.strip().str.upper()
df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
bad_iso = df["iso_code"].notna() & ~df["iso_code"].str.fullmatch(r"[A-Z]{3}", na=False)
report["inconsistent_formats"] = {
    "country_names_with_extra_whitespace": int((raw.country != raw.country.str.strip()).sum()),
    "iso_codes_not_3_upper_letters": int(bad_iso.sum()),
    "year_not_integer": int(df["year"].isna().sum()),
    "action": "Trimmed whitespace, upper-cased ISO codes, cast year to integer.",
}

# ---------------------------------------------------------------- 3. Invalid observations (aggregates)
# Rows without an ISO code are regions, income groups or special categories – not countries.
# Kosovo is a real country that OWID leaves without an ISO code; we assign the user-assigned code XKX.
df.loc[df.country == "Kosovo", "iso_code"] = "XKX"
agg_mask = df["iso_code"].isna()
aggregates = sorted(df.loc[agg_mask, "country"].unique().tolist())
world = df[df.country == "World"].copy()
df = df[~agg_mask].copy()
report["invalid_observations"] = {
    "aggregate_rows_removed": int(agg_mask.sum()),
    "aggregate_entities": aggregates,
    "kosovo_fix": "Assigned ISO code XKX so Kosovo is kept as a country.",
    "note": "Aggregates would double count emissions if mixed with countries; World kept separately.",
}

# ---------------------------------------------------------------- 4. Duplicates
report["duplicates"] = {
    "exact_duplicate_rows": int(df.duplicated().sum()),
    "duplicate_country_year_keys": int(df.duplicated(["country", "year"]).sum()),
}
df = df.drop_duplicates().drop_duplicates(["country", "year"], keep="first")

# ---------------------------------------------------------------- 5. Keep analysis window + variables
before = len(df)
df = df[(df.year >= START_YEAR) & (df.year <= END_YEAR)][KEEP].copy()
world = world[(world.year >= START_YEAR) & (world.year <= END_YEAR)][KEEP].copy()
report["window"] = {
    "years": [START_YEAR, END_YEAR],
    "rows_before": int(before), "rows_after": int(len(df)),
    "reason": "Before 1990 many countries (e.g. ex-USSR states) did not exist and energy data is sparse; "
              "2025 values are preliminary projections and lack energy data.",
}

# ---------------------------------------------------------------- 6. Incorrect values (domain rules)
nonneg = ["population", "gdp", "co2", "co2_per_capita", "coal_co2", "oil_co2", "gas_co2",
          "cement_co2", "flaring_co2", "primary_energy_consumption", "energy_per_capita",
          "methane", "nitrous_oxide"]
neg_counts = {c: int((df[c] < 0).sum()) for c in nonneg}
for c in nonneg:
    df.loc[df[c] < 0, c] = np.nan
share_bad = int(((df.share_global_co2 < 0) | (df.share_global_co2 > 100)).sum())
# Consistency check: co2_per_capita should equal co2*1e6/population (tonnes per person)
recomputed = df.co2 * 1e6 / df.population
rel_err = ((recomputed - df.co2_per_capita).abs() / df.co2_per_capita.replace(0, np.nan))
inconsistent_pc = int((rel_err > 0.05).sum())
# Fuel components should not exceed total CO2 by more than rounding
fuel_sum = df[["coal_co2", "oil_co2", "gas_co2", "cement_co2", "flaring_co2", "other_industry_co2"]].sum(axis=1, min_count=1)
fuel_gt_total = int((fuel_sum > df.co2 * 1.02 + 0.01).sum())
report["incorrect_values"] = {
    "negative_values_in_nonnegative_columns": neg_counts,
    "share_global_co2_outside_0_100": share_bad,
    "co2_per_capita_inconsistent_with_co2_over_population_gt5pct": inconsistent_pc,
    "fuel_components_exceed_total_co2": fuel_gt_total,
    "per_capita_mismatch_explained": "All mismatches are micro-states (Niue, Tuvalu) whose CO2 (~0.004 Mt) "
                                     "is rounded to 3 decimals in the source; source per-capita kept.",
    "action": "Negative values in non-negative columns set to missing; consistency checks recorded.",
}

# Kuwait 1991: 493 Mt / 365 t per person (12x the 1990 level) is caused by the Gulf War oil-well fires,
# which OWID also reports as a separate entity ('Kuwaiti Oil Fires'). It is not normal national emissions,
# so the row is treated as an invalid observation and removed.
kw = (df.country == "Kuwait") & (df.year == 1991)
report["invalid_observations"]["kuwait_1991_removed"] = {
    "co2_mt": float(df.loc[kw, "co2"].iloc[0]), "co2_per_capita": float(df.loc[kw, "co2_per_capita"].iloc[0]),
    "reason": "1991 Kuwaiti oil-well fires (war event), not representative national emissions."}
df = df[~kw].copy()

# Antarctica has an ISO code but no permanent population (research stations only) -> not a country
# for per-person analysis; removed as an invalid observation.
ata = df.iso_code == "ATA"
report["invalid_observations"]["antarctica_rows_removed"] = int(ata.sum())
df = df[~ata].copy()

# ---------------------------------------------------------------- 7. Missing values
miss_window = (df.isna().mean() * 100).round(2).sort_values(ascending=False)
report["missing_pct_after_window"] = miss_window.to_dict()
# (a) rows that have no CO2 at all cannot be analysed -> drop
no_co2 = df.co2.isna()
report["rows_without_co2_dropped"] = int(no_co2.sum())
df = df[~no_co2].copy()
# (b) small interior gaps in slow-moving series: linear interpolation within each country (max 3 years)
interp_cols = ["population", "gdp", "primary_energy_consumption", "energy_per_capita"]
filled = {}
df = df.sort_values(["country", "year"])
for c in interp_cols:
    n0 = df[c].isna().sum()
    df[c] = df.groupby("country")[c].transform(lambda s: s.interpolate(limit=3, limit_area="inside"))
    filled[c] = int(n0 - df[c].isna().sum())
report["interpolated_values"] = filled
# (c) fuel components: a missing fuel for a country that reports total CO2 means "not reported"; we
#     leave them missing (not 0) to avoid inventing data, and charts use min_count sums.
# (d) GDP is only available to 2022 (Maddison Project) – left missing for 2023-2024 by design.
report["missing_strategy"] = {
    "co2": "Rows with no CO2 dropped (target variable).",
    "population/gdp/energy": "Linear interpolation inside each country for gaps <= 3 years; edges not extrapolated.",
    "gdp_2023_2024": "Not available in source; left missing and GDP-based charts use 1990-2022.",
    "fuel_breakdown/ghg": "Left missing (not reported by source); never replaced with zero.",
}

# ---------------------------------------------------------------- 8. Feature engineering
df["gdp_per_capita"] = df.gdp / df.population
world["gdp_per_capita"] = world.gdp / world.population


def continent_of(iso3):
    special = {"XKX": "Europe", "TLS": "Asia", "ESH": "Africa", "SXM": "North America",
               "ATA": "Antarctica", "VAT": "Europe", "PCN": "Oceania", "ANT": "North America"}
    if iso3 in special:
        return special[iso3]
    try:
        a2 = pc.country_alpha3_to_country_alpha2(iso3)
        code = pc.country_alpha2_to_continent_code(a2)
        return {"AF": "Africa", "AS": "Asia", "EU": "Europe", "NA": "North America",
                "SA": "South America", "OC": "Oceania", "AN": "Antarctica"}[code]
    except Exception:
        return "Other"


df["continent"] = df.iso_code.map(continent_of)
report["continent_unmapped"] = sorted(df.loc[df.continent == "Other", "country"].unique().tolist())
df["decade"] = (df.year // 10 * 10).astype(int).astype(str) + "s"
bins = [-np.inf, 1, 5, 10, 20, np.inf]
labels = ["Very low (<1 t)", "Low (1–5 t)", "Medium (5–10 t)", "High (10–20 t)", "Very high (>20 t)"]
df["emission_level"] = pd.cut(df.co2_per_capita, bins=bins, labels=labels, right=False)

# ---------------------------------------------------------------- 9. Outliers
q1, q3 = df.co2_per_capita.quantile([0.25, 0.75])
iqr = q3 - q1
upper = q3 + 1.5 * iqr
out = df[df.co2_per_capita > upper]
df["is_outlier_pc"] = df.co2_per_capita > upper
top_out = (out.groupby("country").co2_per_capita.max().sort_values(ascending=False).head(10).round(1))
# extreme single-year jumps (possible data errors)
jumps = df[(df.co2_growth_prct.abs() > 100) & (df.co2 > 1)][["country", "year", "co2", "co2_growth_prct"]]
report["outliers"] = {
    "method": "IQR rule on co2_per_capita (Q3 + 1.5*IQR)",
    "Q1": round(float(q1), 3), "Q3": round(float(q3), 3), "upper_fence": round(float(upper), 3),
    "outlier_rows": int(len(out)), "outlier_countries": int(out.country.nunique()),
    "top_outlier_countries_max_t_per_person": top_out.to_dict(),
    "large_year_on_year_jumps_gt100pct": jumps.round(1).to_dict(orient="records"),
    "action": "Outliers are genuine (oil/gas producers, small islands) -> retained and flagged "
              "(is_outlier_pc); log scales used in charts so they do not hide the rest of the data.",
}

df = df.reset_index(drop=True)
df.to_csv(os.path.join(OUT, "co2_clean.csv"), index=False)
world.to_csv(os.path.join(OUT, "co2_world.csv"), index=False)
report["clean_shape"] = {"records": int(df.shape[0]), "variables": int(df.shape[1]),
                         "countries": int(df.country.nunique())}

# ---------------------------------------------------------------- 10. Data dictionary
desc = {
    "country": ("Country name", "Nominal"), "iso_code": ("ISO 3166-1 alpha-3 code", "Nominal"),
    "year": ("Year of observation", "Interval"), "population": ("Population (people)", "Ratio"),
    "gdp": ("Gross domestic product, int.-$ 2011 prices (Maddison)", "Ratio"),
    "co2": ("Annual fossil + industry CO2 emissions (million tonnes)", "Ratio"),
    "co2_per_capita": ("CO2 per person (tonnes)", "Ratio"),
    "co2_per_gdp": ("CO2 per unit GDP (kg per int.-$)", "Ratio"),
    "co2_growth_prct": ("Annual % change in CO2", "Ratio"),
    "coal_co2": ("CO2 from coal (Mt)", "Ratio"), "oil_co2": ("CO2 from oil (Mt)", "Ratio"),
    "gas_co2": ("CO2 from gas (Mt)", "Ratio"), "cement_co2": ("CO2 from cement (Mt)", "Ratio"),
    "flaring_co2": ("CO2 from gas flaring (Mt)", "Ratio"),
    "other_industry_co2": ("CO2 from other industry (Mt)", "Ratio"),
    "share_global_co2": ("Share of world CO2 (%)", "Ratio"),
    "cumulative_co2": ("Cumulative CO2 since 1750 (Mt)", "Ratio"),
    "primary_energy_consumption": ("Primary energy use (TWh)", "Ratio"),
    "energy_per_capita": ("Primary energy per person (kWh)", "Ratio"),
    "methane": ("Methane emissions (Mt CO2-eq)", "Ratio"),
    "nitrous_oxide": ("Nitrous oxide emissions (Mt CO2-eq)", "Ratio"),
    "total_ghg": ("Total greenhouse gases incl. land use (Mt CO2-eq)", "Ratio"),
    "consumption_co2": ("Consumption-based (trade-adjusted) CO2 (Mt)", "Ratio"),
    "temperature_change_from_co2": ("Contribution to global warming from CO2 (°C)", "Interval"),
    "gdp_per_capita": ("Derived: GDP per person (int.-$)", "Ratio"),
    "continent": ("Derived: continent from ISO code", "Nominal"),
    "decade": ("Derived: decade of year", "Ordinal"),
    "emission_level": ("Derived: per-capita CO2 band", "Ordinal"),
    "is_outlier_pc": ("Derived: IQR outlier flag on co2_per_capita", "Nominal (binary)"),
}
rows = []
for c in df.columns:
    d, lvl = desc.get(c, ("", ""))
    rows.append({"variable": c, "description": d, "pandas_dtype": str(df[c].dtype),
                 "data_type": "Categorical" if lvl.startswith(("Nominal", "Ordinal")) else "Numeric",
                 "measurement_level": lvl, "missing_pct": round(float(df[c].isna().mean() * 100), 2)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "data_dictionary.csv"), index=False)

with open(os.path.join(OUT, "quality_report.json"), "w") as f:
    json.dump(report, f, indent=2, default=str)
print(json.dumps({k: report[k] for k in ["raw_shape", "clean_shape", "duplicates", "incorrect_values",
                                          "interpolated_values", "rows_without_co2_dropped",
                                          "continent_unmapped", "outliers"]}, indent=1, default=str))

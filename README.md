# Global CO₂ Emissions Explorer
**CCS3133 Information Visualisation – Project**
*Design and Development of an Interactive Data Visualization Dashboard for Data-Driven Decision Making*

| Student name | Student ID |
|---|---|
| May Myat Noe Lwin | AIU24102178 |
| Fathima Wazna Mohamed Sarafathulla | AIU24102198 |
| May Mon Ko Ko | AIU24102176 |

An interactive Python **Streamlit + Plotly** dashboard of national CO₂ emissions for 220 countries, 1990–2024. It is built on the
[Our World in Data CO₂ and Greenhouse Gas Emissions dataset](https://github.com/owid/co2-data) (CC BY 4.0).

![Dashboard overview](docs/screenshots/01_overview.png)

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501. The clean data is already included, so the two scripts below are only needed to rebuild it.

```bash
python src/preprocess.py   # raw CSV -> data/processed/ (clean data, dictionary, quality report)
python src/eda.py          # EDA statistics -> reports/, figures 1-10 -> figures/
```

## What is inside

| Path | Contents |
|---|---|
| `app.py` | The dashboard: 5 pages, 12 interactive charts, 4 global filters |
| `src/preprocess.py` | Data profiling and pre-processing (missing values, duplicates, incorrect values, formats, outliers, invalid observations) |
| `src/eda.py` | Descriptive statistics, frequency analysis, histograms, box plots, scatter, correlation, distribution tests, and figures |
| `data/raw/` | OWID codebook. The raw data file (56,269 rows × 79 variables, 15 MB) is downloaded automatically by `src/preprocess.py` from https://github.com/owid/co2-data |
| `data/processed/` | `co2_clean.csv` (7,678 rows × 29 variables), `co2_world.csv`, `data_dictionary.csv`, `quality_report.json` |
| `reports/` | EDA tables (descriptive stats, frequencies, Spearman/Pearson correlations) and `eda_findings.json` |
| `figures/` | Report figures 1–10 |
| `docs/` | Research paper (`CCS3133_Research_Paper.docx`) and dashboard screenshots |

## Dashboard pages

| Page | Charts |
|---|---|
| Overview | KPI cards, choropleth world map, fuel-mix donut, key findings |
| Trends over time | Continent lines, stacked area by fuel, country comparison lines |
| Country comparison | Top-N bar ranking, box plot by continent, histogram, emission-band bars |
| Wealth, energy & emissions | GDP vs CO₂ bubble scatter with trendline, energy vs CO₂ scatter, correlation heatmap |
| Data quality & data | Cleaning summary, data dictionary, filterable table, CSV download |

**Filters (sidebar):** year range · snapshot year · continent · metric (total, per person, per GDP, share, energy, cumulative).

## Key findings
- World CO₂ rose from 22.8 Gt (1990) to 38.6 Gt (2024), +70%. Coal is still the largest source (40.6%).
- Asia emits 62.5% of country emissions; Europe's emissions fell 40% after 1990.
- Ten countries emit 69% of the world total; China alone emits 32%.
- CO₂ per person rises almost one-for-one with GDP per person (log–log slope 1.05, r = 0.91).
- 41 of 163 countries cut CO₂ while their GDP grew (1990–2022).

## Deploy online (optional)
1. Sign in at https://share.streamlit.io with this GitHub account.
2. Click **Create app**, choose this repository, branch `main`, file `app.py`, then click **Deploy**.

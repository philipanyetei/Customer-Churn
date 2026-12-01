# Customer Churn Intelligence

An end-to-end churn analysis of the IBM Telco Customer Churn dataset. It follows a five-step analytics
workflow and produces three outputs: an interactive Streamlit dashboard, a written findings report,
and a library of charts. Each chart answers one business question.

![Q6b: segments holding the most churned revenue](reports/figures/q6_top_segments.png)

## Headline findings

| | |
|---|---|
| **Churn rate** | 26.5% (1,869 of 7,043 customers) |
| **Revenue at stake** | $139K/month (30.5% of monthly revenue, ≈ $1.67M a year) |
| **When** | 52.9% churn in the first 6 months vs 6.6% after 5 years |
| **Who** | Month-to-month · fiber · electronic-check customers: 60% churn, **49% of lost revenue** |
| **Targeting** | Contacting the top 20% by model score reaches 50% of churners (2.5× random) |

Full write-up: [reports/findings.md](reports/findings.md)

## The analytics workflow

| Step | What was done | Where |
|---|---|---|
| **1. Business problem** | Stakeholder, decision, importance, success criteria, 8 business questions | [docs/01_business_problem.md](docs/01_business_problem.md), `config.py` |
| **2. Dataset** | Source, rows/columns, time period, unit of observation, data dictionary, limitations | [docs/02_data_understanding.md](docs/02_data_understanding.md), `data.py` |
| **3. Cleaning** | Missing values, duplicates, invalid values, types, outliers, inconsistent categories, with an audit trail | `cleaning.py`, [reports/data_quality_checks.csv](reports/data_quality_checks.csv) |
| **4. Exploration** | Descriptive, group comparison, trend (tenure), distribution, correlation | `analysis.py` |
| **5. Visualisation** | One chart per question; the title is the question and the subtitle is the answer | `charts.py`, [reports/figures/](reports/figures/) |

## Business questions and charts

| # | Question | Chart |
|---|---|---|
| Q1 | How big is the churn problem? | 100% stacked bar: share of customers vs share of revenue |
| Q2 | When in the lifecycle does churn happen? | Line: churn rate by tenure month |
| Q3 | Which commercial terms carry the highest churn? | Small-multiple ranked bars with the average as a reference line |
| Q4 | Which add-ons are associated with lower churn? | Dumbbell: churn with vs without each add-on |
| Q5 | Do churners pay more per month? | Overlaid distributions with medians + price-band bars |
| Q6 | Which segments hold the most churned revenue? | Heatmap (contract × internet) + ranked revenue bars |
| Q7 | Which attributes move with churn? | Diverging correlation bars + correlation matrix |
| Q8 | Can a model focus outreach on likely churners? | Cumulative gains, scorecard, ROC, confusion matrix, odds ratios |

## Project structure

```text
.
├── app.py                        # Streamlit dashboard (tabs follow steps 1–5 + model)
├── .streamlit/config.toml        # Dashboard theme
├── data/
│   ├── raw/                      # Source CSV, never modified
│   └── processed/                # Cleaned data (generated)
├── docs/
│   ├── 01_business_problem.md    # Step 1
│   └── 02_data_understanding.md  # Step 2
├── notebooks/
│   └── churn_analysis.ipynb      # Walk-through of steps 1–5
├── reports/
│   ├── findings.md               # Generated findings + recommendations
│   ├── data_quality_checks.csv   # Step 3 audit trail
│   └── figures/                  # PNG (committed) + interactive HTML (generated)
├── scripts/
│   └── run_pipeline.py           # Clean → analyse → chart → report, in one command
├── src/churn_analysis/
│   ├── config.py                 # Paths, business framing, colour tokens
│   ├── data.py                   # Load + data dictionary
│   ├── cleaning.py               # Quality checks and cleaning
│   ├── analysis.py               # Exploratory analysis functions
│   ├── charts.py                 # Plotly theme + one chart per question
│   └── modeling.py               # Baseline, logistic regression, decision trees, gains
└── tests/
    └── test_analysis.py          # Cleaning, analysis, model, chart and dashboard tests
```

## Run it

Use Python 3.11 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python -m streamlit run app.py              # dashboard
pip install kaleido; python scripts/run_pipeline.py --png   # regenerate data, figures, findings.md
python -m unittest discover -s tests -v     # tests
```

## Method notes

- **Cleaning keeps every customer.** The 11 blank `TotalCharges` all belong to customers with
  `tenure = 0` (not billed yet), so they are set to 0 rather than dropped. `SeniorCitizen` is recoded
  from 0/1 to No/Yes so all flags are consistent. 180 rows where `TotalCharges` exceeds
  tenure × monthly charge by more than 10% are flagged for review but kept.
- **Model.** Stratified 80/20 split (`random_state=42`). Encoding and scaling sit inside scikit-learn
  pipelines, so they are fitted on training rows only. Inputs are the 19 source attributes; the ID,
  the target and the derived helper columns are excluded.
- **Charts.** All charts share one Plotly theme (Segoe UI on cream cards). Navy means retained and
  orange-red means churned. In single-measure bar charts the riskiest bar is orange-red and the others
  are gold. Rates are shown with customer counts. Signed values use a navy↔orange-red diverging scale.

## Limitations

This is a static, fictional sample with no dates. Lifecycle trends use tenure rather than calendar time,
and the model cannot be validated on a future period. All findings are associations, not causal effects.
Test recommendations with controlled experiments, and set model thresholds using real offer costs and
customer lifetime value.

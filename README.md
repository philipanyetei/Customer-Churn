# Customer Churn Intelligence

**An end-to-end retention analytics project: from a raw telecom customer file to an interactive
decision dashboard that shows who churns, when, why, and how much revenue is at stake.**

Built in Python (pandas · scikit-learn · Plotly · Streamlit) on the IBM Telco Customer Churn dataset
(7,043 customers). The project produces an interactive dashboard, a written findings report and a
churn-scoring model.

This README holds the business context: the problem, the questions, the recommended decisions, the
dataset and the data-quality audit. The dashboard shows only the data and charts.

<p align="center">
  <img src="docs/screenshots/dashboard_overview.png" alt="Customer Churn Intelligence dashboard: overview tab" width="100%">
  <br>
  <sub><b>Customer Churn Intelligence dashboard.</b> Headline KPIs, the customer and revenue mix, and the
  contract and tenure segments where churn concentrates, with sidebar filters for drilling into any cohort.</sub>
</p>

## 1. Business Problem

| | |
|---|---|
| **Stakeholder** | Head of Customer Retention (decision-maker). Finance uses the revenue figures; Marketing designs and runs the offers. |
| **Decision** | Which customer segments to prioritise for retention next quarter, and which levers the offers should use. |
| **Why it matters** | About 1 in 4 customers has churned, taking **$139K of monthly revenue** with them (≈ $1.67M a year). Keeping a customer usually costs less than winning a new one. |
| **What success means** | The segments holding most of the lost revenue are identified and quantified; each recommendation is backed by a chart and a customer count; a model ranks customers so the riskiest 20% contains far more than 20% of churners. |

## 2. Business Questions and Answers

Each question is answered by a chart on the dashboard.

| # | Business question | Answer | Dashboard chart (tab) |
|---|---|---|---|
| Q1 | How big is the churn problem in customers and revenue? | 26.5% of customers (1,869) churned, carrying **30.5% of monthly revenue** ($139K/month). | Customer and Revenue Mix by Outcome *(Overview)* |
| Q2 | When in the customer lifecycle does churn happen? | Early: **52.9%** churn in months 0–6, falling to 6.6% after five years. First-year customers are 31% of the base but 55% of churners. | Churn Rate by Customer Tenure *(Churn Drivers)*; Churn Rate by Tenure Band *(Overview)* |
| Q3 | Which contract, billing and service terms carry the highest churn? | Month-to-month contracts (**42.7%**), electronic-check payment (**45.3%**) and fiber internet (**41.9%**), against a 26.5% average. | Churn Rate by Contract, Payment, Internet and Billing *(Churn Drivers)* |
| Q4 | Which add-on services are associated with lower churn? | Online security (14.6% vs 41.8% without) and tech support (15.2% vs 41.6%). Streaming add-ons make almost no difference. | Churn Rate With vs Without Add-on Services *(Churn Drivers)* |
| Q5 | Do churners pay more per month? | Yes: median **$80** vs $64 for retained customers. Churn peaks in the $70–90 band (37.8%). | Monthly Charge Distribution by Outcome; Churn Rate by Monthly Price Band *(Churn Drivers)* |
| Q6 | Which segments hold the most churned revenue? | **Month-to-month · Fiber optic · Electronic check**: 1,307 customers, 60% churn, **49% of all lost revenue**. | Churn Rate by Contract and Internet Service *(Overview)*; Top Segments by Churned Monthly Revenue *(Churn Drivers)* |
| Q7 | Which customer attributes are most correlated with churn? | Month-to-month contract (r = +0.41), short tenure (−0.35), fiber (+0.31) and electronic check (+0.30). Long contracts and auto-pay are protective. | Attributes Most Correlated with Churn; Correlation Matrix *(Exploratory Analysis)* |
| Q8 | Can a model rank customers so outreach reaches churners first? | Yes. Logistic regression (ROC AUC 0.84) reaches **50% of churners in the top 20%** of scores, 2.5× random. A "predict nobody churns" baseline is 73% accurate but finds no churners. | Cumulative Gains and model charts *(Churn Prediction)* |

## 3. Business Decisions (Recommendations)

| # | Decision | Evidence | How to act |
|---|---|---|---|
| 1 | **Prioritise month-to-month · fiber · electronic-check customers** | 49% of lost revenue, 60% churn (Q6) | Offer a discounted 12-month contract upgrade; keep a randomised control group to measure the real effect. |
| 2 | **Invest in the first 12 months** | Churn is 52.9% in months 0–6 (Q2) | Onboarding journey: welcome call, first-bill review, setup help. |
| 3 | **Bundle online security and tech support for fiber customers** | ~27-point churn gap with vs without (Q4) | Trial free or discounted bundles for at-risk customers as an A/B test. |
| 4 | **Move electronic-check payers to automatic payment** | 45.3% churn vs 15–17% on auto-pay (Q3) | Small incentive to switch to card or bank auto-pay. |
| 5 | **Use the churn score to order outreach** | Top 20% of scores reach 50% of churners (Q8) | Score customers monthly and contact the riskiest first. Set the cut-off from offer cost vs customer value. |

> All findings are associations from a static sample dataset, not proven causes. Validate each decision
> with a controlled experiment before scaling it.

Full write-up: [reports/findings.md](reports/findings.md) · Business brief: [docs/01_business_problem.md](docs/01_business_problem.md)

## 4. Dataset

| Item | Detail |
|---|---|
| **Source** | IBM sample *Telco Customer Churn* dataset, via [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). Stored unmodified in `data/raw/`. |
| **Size** | 7,043 rows × 21 columns (1 identifier, 19 customer attributes, 1 target) |
| **Unit of observation** | One customer account |
| **Time period** | Undated snapshot. `tenure` (0–72 months) is the only time-like field, so lifecycle trends use tenure, not calendar dates. |
| **Target** | `Churn` (Yes / No): the customer left within the last month |

### Data Dictionary

| Column | Group | Description | Values |
|---|---|---|---|
| `customerID` | Identifier | Unique customer ID (not used as a model input) | e.g. `7590-VHVEG` |
| `gender` | Demographic | Customer gender | Female, Male |
| `SeniorCitizen` | Demographic | Aged 65 or older | No, Yes (source coded 0/1) |
| `Partner` | Demographic | Has a partner | Yes, No |
| `Dependents` | Demographic | Has dependents | Yes, No |
| `tenure` | Account | Months with the company | 0–72 |
| `Contract` | Account | Contract term | Month-to-month, One year, Two year |
| `PaperlessBilling` | Account | Uses paperless billing | Yes, No |
| `PaymentMethod` | Account | How the customer pays | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| `PhoneService` | Service | Has phone service | Yes, No |
| `MultipleLines` | Service | Has multiple phone lines | Yes, No, No phone service |
| `InternetService` | Service | Internet type | DSL, Fiber optic, No |
| `OnlineSecurity` | Add-on | Online security add-on | Yes, No, No internet service |
| `OnlineBackup` | Add-on | Online backup add-on | Yes, No, No internet service |
| `DeviceProtection` | Add-on | Device protection add-on | Yes, No, No internet service |
| `TechSupport` | Add-on | Premium tech support add-on | Yes, No, No internet service |
| `StreamingTV` | Add-on | Streaming TV add-on | Yes, No, No internet service |
| `StreamingMovies` | Add-on | Streaming movies add-on | Yes, No, No internet service |
| `MonthlyCharges` | Billing | Current monthly charge (USD) | 18.25–118.75 |
| `TotalCharges` | Billing | Cumulative charges to date (USD; stored as text in the source) | 0–8,684.80 |
| `Churn` | Target | Left within the last month | Yes, No |

Fields derived during cleaning (used for analysis only, **not** as model inputs): `churn_flag` (0/1),
`tenure_band`, `price_band`, `AddOnCount` (number of add-ons), `AutoPay` (automatic payment, Yes/No).

### Known Data Limitations

- Fictional IBM sample data, so it may not represent a real provider's customers.
- No dates: churn cannot be trended by calendar month, and models cannot be tested on a future period.
- Survivorship: long-tenure customers are, by definition, those who did not leave earlier.
- No cancellation reasons, usage, complaints or support-ticket history.
- No offer costs or customer lifetime value, so the savings from an intervention cannot be estimated.

## 5. Data Quality

| Rows in | Rows out | Customers dropped | Missing values fixed | Duplicates | Outliers removed |
|---:|---:|---:|---:|---:|---:|
| 7,043 | 7,043 | 0 | 11 | 0 | 0 |

Every check the cleaning step runs (`src/churn_analysis/cleaning.py`), with what it found and what was done.
The same table is saved to [reports/data_quality_checks.csv](reports/data_quality_checks.csv).

| Area | Check | Issues found | Action taken |
|---|---|---:|---|
| Types | `TotalCharges` stored as text (11 blank values with stray whitespace) | 11 | Whitespace stripped; converted to numeric |
| Missing values | Missing `TotalCharges` | 11 | Set to 0: every affected customer has tenure 0 (not billed yet) |
| Missing values | Missing values in any other column | 0 | None required |
| Duplicates | Exact duplicate rows | 0 | None found |
| Duplicates | Repeated `customerID` | 0 | None found |
| Invalid values | `tenure` outside 0–72 months | 0 | None found |
| Invalid values | `MonthlyCharges` ≤ 0 or `TotalCharges` < 0 | 0 | None found |
| Invalid values | `TotalCharges` more than 10% above tenure × `MonthlyCharges` | 180 | Flagged for review, kept (likely price changes over the customer's life) |
| Categories | Values outside the documented category sets | 0 | None found |
| Categories | `SeniorCitizen` coded 0/1 while other flags use Yes/No | 1 column | Recoded to No/Yes |
| Categories | "No internet service" / "No phone service" levels | 1,526 customers | Kept as a meaningful level; add-on analysis uses internet customers only |
| Outliers | 1.5 × IQR rule on `tenure`, `MonthlyCharges`, `TotalCharges` | 0 | None removed |

## 6. Dashboard Tour

The dashboard has four tabs. A KPI strip and a filter sidebar are shared by all of them.

| Tab | What it shows |
|---|---|
| **Overview** | Customer and revenue mix, churn by contract and tenure band, contract × internet heatmap |
| **Exploratory Analysis** | Descriptive statistics, distributions, churn rate by any attribute, correlations |
| **Churn Drivers** | Tenure trend, commercial terms, add-ons, pricing, top revenue segments |
| **Churn Prediction** | Cumulative gains, model scorecard, ROC, confusion matrix, tree depth, odds ratios |

### Headline KPIs and Filters

<p align="center">
  <img src="docs/screenshots/header_kpis.png" alt="KPI strip" width="100%">
  <br>
  <sub><b>Headline KPIs.</b> 7,043 customers, a 26.5% churn rate and $139K of monthly revenue lost (≈ $1.67M a year). Churners pay $74 a month on average against $61 for retained customers. Every figure updates with the filters.</sub>
</p>

<table>
  <tr>
    <td width="26%" valign="top">
      <img src="docs/screenshots/sidebar_filters.png" alt="Sidebar filters" width="100%">
      <br><sub><b>Cohort filters.</b> Slice by contract, internet service, payment method, senior status and tenure, then export the filtered customers as CSV.</sub>
    </td>
    <td width="74%" valign="top">
      <img src="docs/screenshots/overview_revenue_mix.png" alt="Customer and revenue mix" width="100%">
      <br><sub><b>Customer and revenue mix.</b> Churners are 26.5% of customers but 30.5% of monthly revenue: the customers leaving are the higher-paying ones.</sub>
    </td>
  </tr>
</table>

### Overview

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/overview_contract.png" alt="Churn rate by contract type" width="100%">
      <br><sub><b>Churn by contract type.</b> Month-to-month customers churn at 42.7%, against 11.3% on one-year and 2.8% on two-year contracts.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/overview_tenure_band.png" alt="Churn rate by tenure band" width="100%">
      <br><sub><b>Churn by tenure band.</b> Over half of customers in their first six months leave (52.9%). Churn falls steadily with tenure.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/screenshots/overview_heatmap.png" alt="Churn heatmap by contract and internet service" width="100%">
  <br>
  <sub><b>Contract × internet service risk map.</b> Month-to-month fiber customers churn at 54.6%, the riskiest combination. No two-year segment exceeds 7%.</sub>
</p>

### Exploratory Analysis

<p align="center">
  <img src="docs/screenshots/eda_descriptive_stats.png" alt="Descriptive statistics by outcome" width="100%">
  <br>
  <sub><b>Descriptive statistics by outcome.</b> Churned customers have a median tenure of 10 months against 38 for retained customers, and pay more per month ($79.7 vs $64.4 median).</sub>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/eda_tenure_distribution.png" alt="Tenure distribution" width="100%">
      <br><sub><b>Tenure distribution.</b> Churners cluster in the first months; retained customers peak at the 72-month maximum.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/eda_charge_distribution.png" alt="Monthly charge distribution" width="100%">
      <br><sub><b>Monthly charge distribution.</b> Retained customers dominate the low-price plans; churners concentrate between $70 and $105.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/screenshots/eda_attribute_explorer.png" alt="Churn rate by customer attribute" width="100%">
  <br>
  <sub><b>Attribute explorer.</b> Pick any attribute to compare churn rates against the 26.5% average. Here, senior citizens churn at 41.7%.</sub>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/eda_correlations.png" alt="Attributes correlated with churn" width="100%">
      <br><sub><b>Correlation with churn.</b> Month-to-month contracts (+0.41), fiber (+0.31) and electronic check (+0.30) push churn up; tenure (−0.35) and two-year contracts (−0.30) hold it down.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/eda_correlation_matrix.png" alt="Correlation matrix" width="100%">
      <br><sub><b>Numeric correlation matrix.</b> Tenure and total charges are strongly collinear (0.83), which matters when reading the model.</sub>
    </td>
  </tr>
</table>

### Churn Drivers

<p align="center">
  <img src="docs/screenshots/drivers_tenure_trend.png" alt="Churn rate by customer tenure" width="100%">
  <br>
  <sub><b>Lifecycle trend.</b> Churn starts near 60% in month one and falls below the 26.5% average after about 18 months. The first year is where retention is won or lost.</sub>
</p>

<p align="center">
  <img src="docs/screenshots/drivers_commercial_terms.png" alt="Churn by commercial terms" width="100%">
  <br>
  <sub><b>Commercial terms.</b> Month-to-month contracts, electronic-check payment, fiber internet and paperless billing each carry churn well above the average (dotted line).</sub>
</p>

<table>
  <tr>
    <td width="60%" valign="top">
      <img src="docs/screenshots/drivers_addons.png" alt="Churn with vs without add-on services" width="100%">
      <br><sub><b>Add-on services.</b> Online security and tech support subscribers churn at about 15%, against about 42% without. Streaming add-ons make almost no difference.</sub>
    </td>
    <td width="40%" valign="top">
      <img src="docs/screenshots/drivers_price_bands.png" alt="Churn by monthly price band" width="100%">
      <br><sub><b>Price bands.</b> Churn peaks in the $70–90 band (37.8%) and is lowest under $35 (10.9%).</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/screenshots/drivers_top_segments.png" alt="Top segments by churned revenue" width="100%">
  <br>
  <sub><b>Where the money is.</b> One segment (month-to-month · fiber · electronic check) holds 49% of all lost monthly revenue, which makes it the first retention target.</sub>
</p>

### Churn Prediction

<p align="center">
  <img src="docs/screenshots/model_cumulative_gains.png" alt="Cumulative gains curve" width="100%">
  <br>
  <sub><b>Cumulative gains.</b> Ranking customers by model score and contacting the riskiest 20% reaches 50% of all churners, 2.5× better than random outreach.</sub>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/model_scorecard.png" alt="Model scorecard" width="100%">
      <br><sub><b>Model scorecard.</b> The majority baseline is 73% accurate but finds no churners. Logistic regression finds 56% of them (ROC AUC 0.84).</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/model_roc.png" alt="ROC curve" width="100%">
      <br><sub><b>ROC curve.</b> Logistic regression (AUC 0.84) and a depth-5 tree (AUC 0.83) both rank churners far better than chance.</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/model_confusion_matrix.png" alt="Confusion matrix" width="100%">
      <br><sub><b>Confusion matrix.</b> At the default 0.5 threshold the model catches 209 of 374 holdout churners, with 108 false alarms.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/model_tree_depth.png" alt="Tree depth vs accuracy" width="100%">
      <br><sub><b>Overfitting check.</b> A depth-20 tree scores 99.5% on training data but 73.2% on the holdout: it memorises rather than generalises.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/screenshots/model_odds_ratios.png" alt="Logistic regression odds ratios" width="100%">
  <br>
  <sub><b>What the model weighs.</b> Two-year contracts and longer tenure cut churn odds by about 70%; fiber internet more than triples them, holding other factors constant.</sub>
</p>

## 7. Analytics Workflow

| Step | What was done | Where |
|---|---|---|
| **1. Business problem** | Stakeholder, decision, importance, success criteria, business questions | This README, [docs/01_business_problem.md](docs/01_business_problem.md) |
| **2. Dataset** | Source, rows/columns, time period, unit of observation, data dictionary, limitations | Section 4 above, `data.py` |
| **3. Cleaning** | Missing values, duplicates, invalid values, types, outliers, inconsistent categories, with an audit trail | Section 5 above, `cleaning.py` |
| **4. Exploration** | Descriptive, group comparison, trend (tenure), distribution, correlation | `analysis.py` |
| **5. Visualisation** | Charts with descriptive titles and data-driven subtitles | `charts.py`, [reports/figures/](reports/figures/) |

## 8. Project Structure

```text
.
├── app.py                        # Streamlit dashboard
├── .streamlit/config.toml        # Dashboard theme
├── data/
│   ├── raw/                      # Source CSV, never modified
│   └── processed/                # Cleaned data (generated)
├── docs/
│   ├── 01_business_problem.md    # Step 1
│   ├── 02_data_understanding.md  # Step 2
│   └── screenshots/              # Dashboard component screenshots used in this README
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

## 9. Run It

Use Python 3.11 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python -m streamlit run app.py              # dashboard
pip install kaleido; python scripts/run_pipeline.py --png   # regenerate data, figures, findings.md
python -m unittest discover -s tests -v     # tests
```

## 10. Method Notes

- **Cleaning keeps every customer.** See section 5 for every check and the action taken.
- **Model.** Stratified 80/20 split (`random_state=42`). Encoding and scaling sit inside scikit-learn
  pipelines, so they are fitted on training rows only. Inputs are the 19 source attributes; the ID,
  the target and the derived helper columns are excluded.
- **Charts.** All charts share one Plotly theme (Segoe UI on cream cards). Navy means retained and
  orange-red means churned. In single-measure bar charts the riskiest bar is orange-red and the others
  are gold. Rates are shown with customer counts. Signed values use a navy↔orange-red diverging scale.

## 11. Limitations

This is a static, fictional sample with no dates. Lifecycle trends use tenure rather than calendar time,
and the model cannot be validated on a future period. All findings are associations, not causal effects.
Test recommendations with controlled experiments, and set model thresholds using real offer costs and
customer lifetime value.

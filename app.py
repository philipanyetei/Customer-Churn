"""Customer Churn Intelligence: Streamlit dashboard.

Run with:  python -m streamlit run app.py

Tabs: Overview, Exploratory Analysis, Churn Drivers, Churn Prediction. The
business problem, questions, recommendations, dataset description and data
quality audit live in README.md. All numbers and charts come from the `churn_analysis` package.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from churn_analysis import analysis as an  # noqa: E402
from churn_analysis import charts  # noqa: E402
from churn_analysis.cleaning import clean_data  # noqa: E402
from churn_analysis.config import COLORS  # noqa: E402
from churn_analysis.data import load_raw_data  # noqa: E402
from churn_analysis.modeling import train_and_evaluate  # noqa: E402

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📉", layout="wide")

st.markdown(
    f"""
    <style>
    html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
        font-family: "Segoe UI", Tahoma, sans-serif; }}
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ color: {COLORS['ink']}; font-weight: 600; }}
    .block-container {{ max-width: 1400px; padding-top: 1.6rem; padding-bottom: 3rem; }}
    [data-testid="stSidebar"] {{ background: {COLORS['page']}; border-right: none; }}
    .eyebrow {{ color: {COLORS['plum']}; font-size: 1.9rem; font-weight: 600; }}
    .hero {{ font-size: 2rem; font-weight: 600; margin: .1rem 0 .2rem; color: {COLORS['plum']};
             border-top: 1px solid #CFCFCF; padding-top: .6rem; }}
    .lede {{ color: {COLORS['label_green']}; font-size: 1rem; margin-bottom: 1rem; }}
    .card {{ background: {COLORS['surface']}; border: none; border-radius: 8px;
             padding: 1rem 1.15rem; height: 100%; }}
    .kpi-label {{ color: {COLORS['ink']}; font-size: 1rem; font-weight: 600; }}
    .kpi-value {{ color: {COLORS['kpi_gold']}; font-size: 2rem; font-weight: 300; margin-top: .2rem; }}
    .kpi-help {{ color: {COLORS['label_green']}; font-size: .78rem; margin-top: .1rem; }}
    .card h4 {{ margin: 0 0 .45rem; font-size: 1rem; font-weight: 600; color: {COLORS['ink']}; }}
    .card p {{ margin: 0; color: {COLORS['label_green']}; font-size: .92rem; line-height: 1.45; }}
    .step {{ color: {COLORS['plum']}; font-size: 1.15rem; font-weight: 600; margin-top: .6rem; }}
    div[data-testid="stPlotlyChart"] {{ background: {COLORS['surface']}; border: none;
             border-radius: 8px; padding: 0; overflow: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]}


# ---------------------------------------------------------------------------
# Data (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and cleaning the customer data…")
def get_data() -> pd.DataFrame:
    clean, _ = clean_data(load_raw_data())
    return clean


@st.cache_resource(show_spinner="Training the churn models…")
def get_models(_clean: pd.DataFrame):
    return train_and_evaluate(_clean)


def show(fig) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, theme=None)


def green(data):
    """Table values in the template's green."""
    styler = data if hasattr(data, "set_properties") else data.style
    return styler.set_properties(**{"color": COLORS["label_green"]})


def kpi(col, label: str, value: str, helper: str) -> None:
    col.markdown(
        f"<div class='card'><div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div><div class='kpi-help'>{helper}</div></div>",
        unsafe_allow_html=True,
    )


try:
    df_all = get_data()
    results = get_models(df_all)
except (FileNotFoundError, ValueError, OSError) as exc:
    st.error(f"Could not prepare the dashboard data: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar filters (apply to descriptive tabs; the model uses all customers)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Filter customers")
    st.caption("Filters apply to all tabs except Churn Prediction, which always uses every customer.")

    def multiselect(label: str, column: str):
        options = [str(v) for v in df_all[column].cat.categories] if hasattr(df_all[column], "cat") else sorted(df_all[column].unique())
        return st.multiselect(label, options, default=options)

    f_contract = multiselect("Contract", "Contract")
    f_internet = multiselect("Internet service", "InternetService")
    f_payment = multiselect("Payment method", "PaymentMethod")
    f_senior = multiselect("Senior citizen", "SeniorCitizen")
    f_tenure = st.slider("Tenure (months)", 0, int(df_all["tenure"].max()), (0, int(df_all["tenure"].max())))
    st.divider()
    st.caption("Source: IBM sample Telco Customer Churn dataset (Kaggle). Dataset description and "
               "data-quality audit: see README.md.")

df = df_all[
    df_all["Contract"].astype(str).isin(f_contract)
    & df_all["InternetService"].astype(str).isin(f_internet)
    & df_all["PaymentMethod"].isin(f_payment)
    & df_all["SeniorCitizen"].isin(f_senior)
    & df_all["tenure"].between(*f_tenure)
]
filtered = len(df) < len(df_all)
if df.empty or df["churn_flag"].nunique() < 2:
    st.warning("These filters leave too few customers (or only one outcome) to analyse. Widen the selection.")
    st.stop()
st.sidebar.download_button(
    "Download filtered data (CSV)",
    df.drop(columns=["churn_flag"]).to_csv(index=False).encode("utf-8"),
    file_name="telco_churn_filtered.csv",
    mime="text/csv",
    width="stretch",
)

# ---------------------------------------------------------------------------
# Header + KPI strip
# ---------------------------------------------------------------------------
st.markdown("<div class='eyebrow'>Retention Analytics</div>", unsafe_allow_html=True)
st.markdown("<div class='hero'>Customer Churn Intelligence</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='lede'>Telco customer churn · 7,043 customers · IBM sample dataset</div>",
    unsafe_allow_html=True,
)
if filtered:
    st.info(f"Filtered view: {len(df):,} of {len(df_all):,} customers.")

k = an.headline_kpis(df)
c1, c2, c3, c4, c5 = st.columns(5)
kpi(c1, "Customers", f"{k['customers']:,}", "In the current view")
kpi(c2, "Churn rate", f"{k['churn_rate']:.1%}", f"{k['churned']:,} customers left")
kpi(c3, "Monthly revenue lost", f"${k['mrr_lost']:,.0f}", f"{k['mrr_lost_share']:.1%} of monthly revenue")
kpi(c4, "Annualised exposure", f"${k['annualised_lost'] / 1e6:,.2f}M", "Lost monthly revenue × 12")
kpi(c5, "Avg. monthly bill", f"${k['avg_charge_churned']:.0f} / ${k['avg_charge_retained']:.0f}", "Churned / retained")
st.write("")

tabs = st.tabs(["Overview", "Exploratory Analysis", "Churn Drivers", "Churn Prediction"])

# ---------------------------------------------------------------------------
# Overview: churn and revenue at a glance
# ---------------------------------------------------------------------------
with tabs[0]:
    show(charts.outcome_mix_chart(df))
    left, right = st.columns(2, gap="medium")
    with left:
        show(charts.rate_bar_chart(df, "Contract"))
    with right:
        bands = an.tenure_trend(df)
        first = bands.iloc[0]
        show(charts.rate_bar_chart(
            df, "tenure_band", title="Churn Rate by Tenure Band (Months)",
            subtitle=f"Customers in months {first['tenure_band']} churn at {first['churn_rate']:.1%}, "
                     f"{first['lift']:.1f}× the average",
        ))
    show(charts.segment_heatmap(df))

# ---------------------------------------------------------------------------
# Exploratory Analysis
# ---------------------------------------------------------------------------
with tabs[1]:
    st.markdown("#### Descriptive Statistics by Outcome")
    stats = an.descriptive_stats(df).rename(
        index={"count": "Customers", "mean": "Mean", "std": "Std. deviation", "min": "Minimum",
               "25%": "25th percentile", "50%": "Median", "75%": "75th percentile", "max": "Maximum"},
        columns={"tenure": "Tenure (months)", "MonthlyCharges": "Monthly charges ($)",
                 "TotalCharges": "Total charges ($)"},
    )
    stats.index.name = None
    st.dataframe(
        green(stats.style.format("{:,.1f}").format("{:,.0f}", subset=pd.IndexSlice[["Customers"], :])),
        width="stretch",
    )

    left, right = st.columns(2, gap="medium")
    with left:
        show(charts.distribution_chart(df, "tenure", "Tenure (months)", 3, "Tenure Distribution by Outcome"))
    with right:
        show(charts.distribution_chart(df, "MonthlyCharges", "Monthly charge", 5,
                                       "Monthly Charge Distribution by Outcome", money=True))

    st.markdown("#### Churn Rate by Customer Attribute")
    options = ["SeniorCitizen", "Partner", "Dependents", "gender", "AddOnCount", "AutoPay", "TechSupport",
               "OnlineSecurity", "MultipleLines", "StreamingTV", "Contract", "PaymentMethod", "InternetService",
               "PaperlessBilling", "tenure_band", "price_band"]
    choice = st.selectbox("Compare churn rate across", options, format_func=lambda c: charts.FEATURE_LABELS.get(c, c))
    label = " ".join(w[:1].upper() + w[1:] for w in charts.FEATURE_LABELS.get(choice, choice).split())
    show(charts.rate_bar_chart(df, choice, title=f"Churn Rate by {label}"))

    left, right = st.columns([1.15, 1], gap="medium")
    with left:
        show(charts.correlation_chart(df))
    with right:
        show(charts.numeric_correlation_heatmap(df))

# ---------------------------------------------------------------------------
# Churn Drivers
# ---------------------------------------------------------------------------
with tabs[2]:
    st.caption("Chart subtitles summarise the result for the current filter selection.")
    show(charts.tenure_trend_chart(df))
    show(charts.drivers_panel(df))
    left, right = st.columns([1.5, 1], gap="medium")
    with left:
        show(charts.addon_dumbbell_chart(df))
    with right:
        show(charts.price_band_chart(df))
    show(charts.top_segments_chart(df))

# ---------------------------------------------------------------------------
# Churn Prediction
# ---------------------------------------------------------------------------
with tabs[3]:
    st.caption(
        f"Stratified {1 - results.test_size:.0%}/{results.test_size:.0%} train/holdout split (random_state="
        f"{results.random_state}). Encoding and scaling are fitted on training rows only. Sidebar filters do not apply."
    )
    show(charts.gains_chart(results))
    left, right = st.columns(2, gap="medium")
    with left:
        show(charts.model_metrics_chart(results))
    with right:
        show(charts.roc_chart(results))
    left, right = st.columns(2, gap="medium")
    with left:
        show(charts.confusion_chart(results))
    with right:
        show(charts.tree_depth_chart(results))
    show(charts.odds_ratio_chart(results))
    st.markdown("#### Model Metrics (Holdout Set)")
    metrics_table = results.metrics.set_index("Model")
    st.dataframe(
        green(metrics_table.style.format("{:.1%}").format("{:.3f}", subset=["ROC AUC"])),
        width="stretch",
    )
    st.caption(
        "Accuracy alone is misleading with 26% churn: the majority baseline is 73% accurate but finds no churners. "
        "Choose a decision threshold from the cost of an offer versus the value of a retained customer."
    )

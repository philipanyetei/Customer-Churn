"""Customer Churn Intelligence: Streamlit dashboard.

Run with:  python -m streamlit run app.py

The tabs follow the analytics workflow: business problem -> data -> cleaning
-> exploration -> findings (one chart per business question) -> targeting model.
All numbers and charts come from the `churn_analysis` package.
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
from churn_analysis.config import BUSINESS_PROBLEM, BUSINESS_QUESTIONS, COLORS  # noqa: E402
from churn_analysis.data import KNOWN_LIMITATIONS, data_dictionary_table, dataset_overview, load_raw_data  # noqa: E402
from churn_analysis.modeling import cumulative_gains, train_and_evaluate  # noqa: E402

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
def get_data():
    raw = load_raw_data()
    clean, report = clean_data(raw)
    return raw, clean, report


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


def card(col, heading: str, body: str) -> None:
    col.markdown(f"<div class='card'><h4>{heading}</h4><p>{body}</p></div>", unsafe_allow_html=True)


try:
    raw, df_all, cleaning_report = get_data()
    results = get_models(df_all)
except (FileNotFoundError, ValueError, OSError) as exc:
    st.error(f"Could not prepare the dashboard data: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar filters (apply to descriptive tabs; the model uses all customers)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Filter customers")
    st.caption("Filters update the overview, exploration and findings tabs. The model always uses all customers.")

    def multiselect(label: str, column: str):
        options = [str(v) for v in df_all[column].cat.categories] if hasattr(df_all[column], "cat") else sorted(df_all[column].unique())
        return st.multiselect(label, options, default=options)

    f_contract = multiselect("Contract", "Contract")
    f_internet = multiselect("Internet service", "InternetService")
    f_payment = multiselect("Payment method", "PaymentMethod")
    f_senior = multiselect("Senior citizen", "SeniorCitizen")
    f_tenure = st.slider("Tenure (months)", 0, int(df_all["tenure"].max()), (0, int(df_all["tenure"].max())))
    st.divider()
    st.caption("Source: IBM sample Telco Customer Churn dataset (Kaggle).")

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

# ---------------------------------------------------------------------------
# Header + KPI strip
# ---------------------------------------------------------------------------
st.markdown("<div class='eyebrow'>Retention analytics · decision support</div>", unsafe_allow_html=True)
st.markdown("<div class='hero'>Customer Churn Intelligence</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='lede'>Who leaves, when, why it matters in revenue, and where the retention team should act first.</div>",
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
kpi(c5, "Avg. bill: churned vs kept", f"${k['avg_charge_churned']:.0f} / ${k['avg_charge_retained']:.0f}", "Per month")
st.write("")

tabs = st.tabs(["① Overview", "② Data", "③ Cleaning", "④ Exploration", "⑤ Findings", "⑥ Targeting model"])

# ---------------------------------------------------------------------------
# ① Overview: business problem, headline answer, recommendations
# ---------------------------------------------------------------------------
with tabs[0]:
    st.markdown("<div class='step'>Step 1 · Business problem</div>", unsafe_allow_html=True)
    cols = st.columns(4)
    for col, (key, heading) in zip(cols, [("stakeholder", "Stakeholder"), ("decision", "Decision"),
                                         ("importance", "Why it matters"), ("success", "What success means")]):
        card(col, heading, BUSINESS_PROBLEM[key])
    st.write("")
    show(charts.outcome_mix_chart(df))

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("#### Business questions")
        st.markdown("\n".join(f"- **{q}.** {text}" for q, text in BUSINESS_QUESTIONS.items()))
    with right:
        seg = an.top_revenue_segments(df_all).iloc[0]
        gains = cumulative_gains(results)
        at20 = gains.loc[gains["contacted_share"].round(2).eq(0.2), "churners_captured"].iloc[0]
        st.markdown("#### Recommendations")
        st.markdown(
            f"1. **Target {seg['segment']}** first: {seg['share_of_lost']:.0%} of lost revenue and a "
            f"{seg['churn_rate']:.0%} churn rate. Test a 12-month contract-upgrade offer.\n"
            "2. **Strengthen the first year.** Churn is highest in months 0–12, so build an onboarding journey.\n"
            "3. **Bundle online security and tech support** for fiber customers, run as an A/B test.\n"
            "4. **Move electronic-check payers to auto-pay** with a small incentive.\n"
            f"5. **Score customers monthly** and contact the riskiest 20% first; that reaches ≈{at20:.0%} of churners."
        )
        st.caption("All findings are associations from a static sample dataset. Validate with controlled experiments.")

# ---------------------------------------------------------------------------
# ② Data understanding
# ---------------------------------------------------------------------------
with tabs[1]:
    st.markdown("<div class='step'>Step 2 · Obtain and understand the dataset</div>", unsafe_allow_html=True)
    ov = dataset_overview(raw)
    a, b, c = st.columns(3)
    kpi(a, "Rows", f"{ov['Rows']:,}", "One per customer")
    kpi(b, "Columns", f"{ov['Columns']}", "19 predictors · 1 ID · 1 target")
    kpi(c, "Churn label", "Yes / No", "Left within the last month")
    st.write("")
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown(f"**Source.** {ov['Source']}")
        st.markdown(f"**Unit of observation.** {ov['Unit of observation']}")
        st.markdown(f"**Time period.** {ov['Time period']}")
    with right:
        st.markdown("**Known limitations**")
        st.markdown("\n".join(f"- {item}" for item in KNOWN_LIMITATIONS))
    st.markdown("#### Data dictionary")
    st.dataframe(green(data_dictionary_table(raw)), hide_index=True, width="stretch")
    with st.expander("Preview the raw source rows"):
        st.dataframe(green(raw.head(20)), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# ③ Cleaning
# ---------------------------------------------------------------------------
with tabs[2]:
    st.markdown("<div class='step'>Step 3 · Clean the data</div>", unsafe_allow_html=True)
    checks = cleaning_report.table()
    a, b, c, d = st.columns(4)
    kpi(a, "Rows in", f"{cleaning_report.raw_rows:,}", "Raw source file")
    kpi(b, "Rows out", f"{cleaning_report.clean_rows:,}", "No customers dropped")
    kpi(c, "Missing values fixed", f"{cleaning_report.missing_by_column.get('TotalCharges', 0)}",
        "TotalCharges → 0 for tenure-0 customers")
    kpi(d, "Duplicates", f"{int(checks.loc[checks['Step'].eq('Duplicates'), 'Issues found'].sum())}", "Rows or customer IDs")
    st.write("")
    st.markdown("#### Audit trail: every check and the action taken")
    st.dataframe(green(checks), hide_index=True, width="stretch")
    st.caption(
        "Outliers use the 1.5×IQR rule as a screening flag only. The TotalCharges consistency check allows "
        "10% for price changes; flagged rows are kept and listed for review rather than silently removed."
    )
    st.download_button("Download the cleaned dataset (CSV)", df_all.to_csv(index=False).encode("utf-8"),
                       file_name="telco_churn_clean.csv", mime="text/csv")

# ---------------------------------------------------------------------------
# ④ Exploration
# ---------------------------------------------------------------------------
with tabs[3]:
    st.markdown("<div class='step'>Step 4 · Explore the data</div>", unsafe_allow_html=True)
    st.markdown("#### Descriptive statistics by outcome")
    st.dataframe(green(an.descriptive_stats(df).style.format("{:,.1f}")), width="stretch")

    left, right = st.columns(2, gap="medium")
    with left:
        show(charts.distribution_chart(df, "tenure", "Tenure (months)", 3, "Tenure distribution by outcome"))
    with right:
        show(charts.distribution_chart(df, "MonthlyCharges", "Monthly charge", 5,
                                       "Monthly-charge distribution by outcome", money=True))

    st.markdown("#### Group comparison: pick any attribute")
    options = ["Contract", "PaymentMethod", "InternetService", "PaperlessBilling", "TechSupport", "OnlineSecurity",
               "SeniorCitizen", "Partner", "Dependents", "gender", "MultipleLines", "StreamingTV", "tenure_band",
               "price_band", "AddOnCount", "AutoPay"]
    choice = st.selectbox("Compare churn rate across", options, format_func=lambda c: charts.FEATURE_LABELS.get(c, c))
    show(charts.rate_bar_chart(df, choice, title=f"Churn rate by {charts.FEATURE_LABELS.get(choice, choice).lower()}"))

    left, right = st.columns([1.15, 1], gap="medium")
    with left:
        show(charts.correlation_chart(df))
    with right:
        show(charts.numeric_correlation_heatmap(df))

# ---------------------------------------------------------------------------
# ⑤ Findings: one chart per business question
# ---------------------------------------------------------------------------
with tabs[4]:
    st.markdown("<div class='step'>Step 5 · Visualise the findings</div>", unsafe_allow_html=True)
    st.caption("Each chart title is a business question; the subtitle is the answer for the current filter.")
    show(charts.tenure_trend_chart(df))
    show(charts.drivers_panel(df))
    show(charts.addon_dumbbell_chart(df))
    left, right = st.columns([1.5, 1], gap="medium")
    with left:
        show(charts.price_chart(df))
    with right:
        show(charts.price_band_chart(df))
    show(charts.segment_heatmap(df))
    show(charts.top_segments_chart(df))

# ---------------------------------------------------------------------------
# ⑥ Targeting model
# ---------------------------------------------------------------------------
with tabs[5]:
    st.markdown("<div class='step'>Q8 · Predictive targeting</div>", unsafe_allow_html=True)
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
    st.markdown("#### Scorecard")
    st.dataframe(green(results.metrics.set_index("Model").style.format("{:.3f}")), width="stretch")
    st.caption(
        "Accuracy alone is misleading with 26% churn: the majority baseline is 73% accurate but finds no churners. "
        "Choose a decision threshold from the cost of an offer versus the value of a retained customer."
    )

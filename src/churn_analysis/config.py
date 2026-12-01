"""Project-wide paths, business framing, and the visual design tokens."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn_clean.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Step 1 - Business problem (shown in the dashboard and the generated report)
# ---------------------------------------------------------------------------
BUSINESS_PROBLEM = {
    "stakeholder": (
        "Head of Customer Retention (primary), with Finance and Marketing as "
        "secondary consumers of the findings."
    ),
    "decision": (
        "Which customer segments should the retention team prioritise next "
        "quarter, and which levers (contract upgrades, onboarding, add-on "
        "bundles, payment migration) should the offers use?"
    ),
    "importance": (
        "Roughly one in four customers has churned. Every churned customer "
        "removes recurring monthly revenue, and winning a new customer usually "
        "costs more than keeping an existing one."
    ),
    "success": (
        "(1) The segments carrying most of the churned revenue are identified "
        "and quantified; (2) each recommendation is backed by a chart and a "
        "customer count; (3) a targeting model ranks customers so that the top "
        "20% contains materially more than 20% of churners."
    ),
}

BUSINESS_QUESTIONS = {
    "Q1": "How big is the churn problem in customers and monthly revenue?",
    "Q2": "When in the customer lifecycle does churn happen?",
    "Q3": "Which contract, billing and service terms carry the highest churn?",
    "Q4": "Which add-on services are associated with lower churn?",
    "Q5": "Do churners pay more per month than retained customers?",
    "Q6": "Which segments hold the most churned revenue?",
    "Q7": "Which customer attributes are most correlated with churn?",
    "Q8": "Can a model rank customers so outreach reaches churners first?",
}

# ---------------------------------------------------------------------------
# Design tokens (validated reference palette: categorical slots 1-2,
# blue sequential ramp, blue<->red diverging with a grey midpoint)
# ---------------------------------------------------------------------------
COLORS = {
    "retained": "#257de0",   # categorical slot 1
    "churned": "#f47230",    # categorical slot 2
    "muted": "#c5ccd6",      # de-emphasised marks
    "ink": "#191919",
    "ink_secondary": "#666666",
    "grid": "#e7e7e7",
    "axis": "#c2c2c2",
    "surface": "#ffffff",
    "page": "#f6f7f9",
    "reference": "#8a8f98",
}
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0.0, "#0f4a96"], [0.25, "#6aabf1"], [0.5, "#efefef"], [0.75, "#f08a8a"], [1.0, "#c62d2e"]]
FONT_FAMILY = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

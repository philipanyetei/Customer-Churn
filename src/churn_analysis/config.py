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
# Design tokens - taken from the reference dashboard (NuroCall template)
# ---------------------------------------------------------------------------
COLORS = {
    "retained": "#2C3A57",      # navy (calendar day circles / map)
    "churned": "#F4511E",       # orange-red (highlighted calendar days)
    "bar": "#E9C97B",           # gold/sand bars
    "muted": "#E9C97B",         # non-highlighted bars use the template's gold
    "pink": "#F2B8C0",          # map / response-time ring
    "grey": "#7F7F7F",          # map / response-time ring
    "green": "#2E9E3E",         # success pill / highlighted day
    "label_green": "#5A9F68",   # small secondary labels ("Total Calls", sentiment levels)
    "kpi_gold": "#D9B86C",      # KPI figures
    "teal": "#2A9D9F",          # sparkline marker
    "coral": "#F05A5A",         # sparkline end marker
    "plum": "#3D0A49",          # brand + page titles
    "ink": "#252423",           # card titles and values
    "ink_secondary": "#5A9F68", # subtitles follow the template's green secondary text
    "tick": "#333333",          # category labels
    "grid": "#EFE4D6",
    "axis": "#D9CBB8",
    "surface": "#FCF2E7",       # card background
    "page": "#FBF9F6",          # page background
    "reference": "#7F7F7F",
}
SEQUENTIAL_BLUE = ["#FBF0DC", "#F5E1B5", "#EFD496", "#E9C97B", "#D9B25C", "#BF9440", "#8F6C26"]  # gold ramp
DIVERGING = [[0.0, "#2C3A57"], [0.25, "#8A93A8"], [0.5, "#F3EDE4"], [0.75, "#F8A27F"], [1.0, "#F4511E"]]
FONT_FAMILY = '"Segoe UI", "Segoe UI Web", Tahoma, sans-serif'
